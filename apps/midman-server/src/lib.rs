// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-server.md, section "lib.rs"
// ============================================================================
//! midman-server: a trained MidMan model behind a small HTTP API, on this device.
//!
//! - `GET /` is a one-page chat to try the model from a browser;
//! - `GET /health` and `GET /v1/info` say that it is up and what it is;
//! - `POST /v1/generate` writes text, as one JSON document or (with `"stream": true`) as a
//!   stream of server-sent events.
//!
//! Standard library only. The server listens on this device unless told otherwise, has no
//! passwords, and limits what one request can cost (see [`Config`]).

mod api;
mod http;
mod settings;

pub use api::{handle, log_line, Config};
pub use http::{read_request, HttpError, HttpRequest, MAX_HEAD};
pub use settings::{parse_args, Parsed, Settings, USAGE};

use midman_runtime::LoadedModel;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

fn connection(mut stream: TcpStream, model: &LoadedModel, config: &Config, active: &AtomicUsize) {
    let _ = stream.set_read_timeout(Some(config.read_timeout));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let started = Instant::now();
    match read_request(&mut stream, config.max_body) {
        Ok(request) => {
            let status = handle(model, config, active, &request, &mut stream);
            if config.log {
                eprintln!("{}", log_line(&request, status, started.elapsed().as_secs_f64()));
            }
        }
        // A probe that connected and left: nothing to answer.
        Err(e) if e.status == 0 => {}
        Err(e) => {
            let status = api::http_error(config, &mut stream, e.status, &e.message);
            if config.log {
                eprintln!("(bad request) {status}: {}", e.message);
            }
        }
    }
}

/// Counts an open connection and gives the place back when dropped.
struct Open(Arc<AtomicUsize>);

impl Drop for Open {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Serves connections from `listener` until `stop` is set and a connection arrives (see
/// [`Running::stop`]). Each connection is answered on its own thread.
pub fn serve(listener: &TcpListener, model: &Arc<LoadedModel>, config: &Config, stop: &AtomicBool) {
    let config = Arc::new(config.clone());
    let active = Arc::new(AtomicUsize::new(0));
    let open = Arc::new(AtomicUsize::new(0));
    for incoming in listener.incoming() {
        if stop.load(Ordering::SeqCst) {
            break;
        }
        let Ok(stream) = incoming else { continue };
        if open.fetch_add(1, Ordering::SeqCst) >= config.max_connections {
            open.fetch_sub(1, Ordering::SeqCst);
            continue;
        }
        let guard = Open(Arc::clone(&open));
        let (model, config, active) = (Arc::clone(model), Arc::clone(&config), Arc::clone(&active));
        std::thread::spawn(move || {
            let _guard = guard;
            connection(stream, &model, &config, &active);
        });
    }
}

/// A server running on its own thread, for tests and for programs that embed it.
#[derive(Debug)]
pub struct Running {
    /// Where it listens.
    pub addr: SocketAddr,
    stop: Arc<AtomicBool>,
    thread: JoinHandle<()>,
}

impl Running {
    /// Stops accepting connections and waits for the accepting thread to end (connections
    /// being answered finish on their own).
    pub fn stop(self) {
        self.stop.store(true, Ordering::SeqCst);
        // The accept call is waiting for a connection: give it one.
        let _ = TcpStream::connect(self.addr);
        let _ = self.thread.join();
    }
}

/// Serves `model` from `listener` on a new thread.
///
/// # Errors
///
/// An I/O error if the address of the listener cannot be read.
pub fn start(
    listener: TcpListener,
    model: Arc<LoadedModel>,
    config: Config,
) -> std::io::Result<Running> {
    let addr = listener.local_addr()?;
    let stop = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&stop);
    let thread = std::thread::spawn(move || serve(&listener, &model, &config, &flag));
    Ok(Running { addr, stop, thread })
}
