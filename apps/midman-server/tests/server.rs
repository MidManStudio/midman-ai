// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-server.md, section "tests/server.rs"
// ============================================================================
//! The server on a real socket with a small random model (the Smoke shape) and a bytes-only
//! vocabulary, and once as the real binary.

use midman_checkpoint::parameters_to_file;
use midman_foundation::Rng;
use midman_model::MidManModel;
use midman_model_config::Preset;
use midman_nn::Module;
use midman_runtime::{LoadedModel, Request};
use midman_server::{start, Config, Running};
use midman_tokenizer::{default_special_tokens, PreTokenizerConfig, Tokenizer};
use midman_tools::json::{parse, Value};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

fn files() -> &'static (PathBuf, PathBuf) {
    static FILES: OnceLock<(PathBuf, PathBuf)> = OnceLock::new();
    FILES.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("midman-server-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let tokenizer =
            Tokenizer::new(PreTokenizerConfig::default(), Vec::new(), default_special_tokens())
                .unwrap();
        let config = Preset::Smoke.config(tokenizer.vocab_size());
        let model = MidManModel::new(&config, &mut Rng::seed_from_u64(1)).unwrap();
        let file = parameters_to_file(&model.parameters(), &BTreeMap::new()).unwrap();
        let (weights, tokens) = (dir.join("weights.safetensors"), dir.join("tokenizer.txt"));
        file.save(&weights).unwrap();
        tokenizer.save(&tokens).unwrap();
        (weights, tokens)
    })
}

fn model() -> Arc<LoadedModel> {
    let (weights, tokenizer) = files();
    let bytes = std::fs::read(weights).unwrap();
    let text = std::fs::read_to_string(tokenizer).unwrap();
    Arc::new(LoadedModel::from_bytes(&bytes, &text, None).unwrap())
}

fn quiet() -> Config {
    Config { log: false, ..Config::default() }
}

fn running(config: Config) -> Running {
    start(TcpListener::bind("127.0.0.1:0").unwrap(), model(), config).unwrap()
}

/// A response: status, headers (as written) and body.
struct Reply {
    status: u16,
    head: String,
    body: String,
}

impl Reply {
    fn header(&self, name: &str) -> Option<&str> {
        self.head
            .lines()
            .find_map(|l| l.split_once(": ").filter(|(k, _)| k.eq_ignore_ascii_case(name)))
            .map(|(_, v)| v)
    }

    fn json(&self) -> Value {
        parse(&self.body).unwrap_or_else(|e| panic!("not JSON: {e:?}: {}", self.body))
    }
}

fn read_reply(stream: &mut TcpStream) -> Reply {
    stream.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).unwrap();
    let raw = String::from_utf8(raw).unwrap();
    let (head, body) = raw.split_once("\r\n\r\n").unwrap_or((raw.as_str(), ""));
    let status = head.split(' ').nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
    Reply { status, head: head.to_string(), body: body.to_string() }
}

fn send(server: &Running, raw: &str) -> Reply {
    let mut stream = TcpStream::connect(server.addr).unwrap();
    stream.write_all(raw.as_bytes()).unwrap();
    read_reply(&mut stream)
}

fn get(server: &Running, path: &str) -> Reply {
    send(server, &format!("GET {path} HTTP/1.1\r\nHost: test\r\n\r\n"))
}

fn post(server: &Running, path: &str, body: &str) -> Reply {
    send(
        server,
        &format!(
            "POST {path} HTTP/1.1\r\nHost: test\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        ),
    )
}

/// The `data:` events of a stream, parsed.
fn events(reply: &Reply) -> Vec<Value> {
    reply
        .body
        .split("\n\n")
        .filter(|e| !e.is_empty())
        .map(|e| {
            parse(e.strip_prefix("data: ").unwrap_or_else(|| panic!("not an event: {e:?}")))
                .unwrap()
        })
        .collect()
}

#[test]
fn health_info_and_the_page_are_served() {
    let server = running(quiet());
    let health = get(&server, "/health");
    assert_eq!(health.status, 200);
    assert_eq!(health.json().get("ok").and_then(Value::as_bool), Some(true));
    assert_eq!(health.header("connection"), Some("close"));
    let info = get(&server, "/v1/info");
    assert_eq!(info.status, 200);
    let doc = info.json();
    assert_eq!(doc.get("schema").and_then(Value::as_i64), Some(1));
    assert_eq!(doc.get("preset").and_then(Value::as_str), Some("smoke"));
    assert_eq!(doc.get("vocab_size").and_then(Value::as_i64), Some(264));
    assert_eq!(doc.get("window").and_then(Value::as_i64), Some(128));
    assert_eq!(doc.get("fim").and_then(Value::as_bool), Some(true));
    assert_eq!(doc.get("max_new_cap").and_then(Value::as_i64), Some(512));
    for path in ["/", "/index.html", "/?x=1"] {
        let page = get(&server, path);
        assert_eq!(page.status, 200, "{path}");
        assert!(page.header("content-type").unwrap().starts_with("text/html"));
        assert!(page.body.contains("/v1/generate"), "{path}");
        assert_eq!(
            page.header("content-length").unwrap().parse::<usize>().unwrap(),
            page.body.len()
        );
    }
    server.stop();
}

#[test]
fn generate_writes_what_the_runtime_writes() {
    let server = running(quiet());
    let reply = post(&server, "/v1/generate", r#"{"prompt":"fn main","max_new":16,"seed":3}"#);
    assert_eq!(reply.status, 200, "{}", reply.body);
    let doc = reply.json();
    assert_eq!(doc.get("ok").and_then(Value::as_bool), Some(true));
    let want = model()
        .generate(
            &Request { prompt: "fn main".to_string(), max_new: 16, seed: 3, ..Request::default() },
            |_| true,
        )
        .unwrap();
    assert_eq!(doc.get("text").and_then(Value::as_str), Some(want.text.as_str()));
    assert_eq!(doc.get("new_tokens").and_then(Value::as_i64), Some(want.new_tokens as i64));
    assert_eq!(doc.get("prompt_tokens").and_then(Value::as_i64), Some(7));
    assert_eq!(doc.get("dropped_tokens").and_then(Value::as_i64), Some(0));
    assert_eq!(doc.get("finish").and_then(Value::as_str), Some(want.finish.as_str()));
    assert!(doc.get("seconds").and_then(Value::as_f64).unwrap() >= 0.0);
    // A fill goes through the same way.
    let fill = post(&server, "/v1/generate", r#"{"prompt":"fn f() {","suffix":"}","max_new":8}"#);
    assert_eq!(fill.status, 200, "{}", fill.body);
    server.stop();
}

#[test]
fn a_stream_is_the_same_text_in_pieces_and_then_a_done_event() {
    let server = running(quiet());
    let body = r#"{"prompt":"fn main","max_new":20,"seed":5,"temperature":1.2}"#;
    let whole = post(&server, "/v1/generate", body).json();
    let streamed = post(&server, "/v1/generate", &body.replace('}', r#","stream":true}"#));
    assert_eq!(streamed.status, 200);
    assert_eq!(streamed.header("content-type"), Some("text/event-stream"));
    assert_eq!(streamed.header("cache-control"), Some("no-cache"));
    assert_eq!(streamed.header("x-accel-buffering"), Some("no"));
    let events = events(&streamed);
    let (done, pieces) = events.split_last().unwrap();
    let text: String =
        pieces.iter().map(|e| e.get("text").and_then(Value::as_str).unwrap()).collect();
    assert_eq!(Some(text.as_str()), whole.get("text").and_then(Value::as_str));
    assert_eq!(done.get("done").and_then(Value::as_bool), Some(true));
    assert_eq!(done.get("new_tokens"), whole.get("new_tokens"));
    assert_eq!(done.get("finish"), whole.get("finish"));
    server.stop();
}

#[test]
fn bad_requests_are_refused_with_json_and_the_right_status() {
    let server = running(Config { max_body: 200, max_new_cap: 50, ..quiet() });
    let cases = [
        ("not json", 400, "not JSON"),
        (r#"{"promt":"x"}"#, 400, "unknown field `promt`"),
        (r#"{"max_new":51}"#, 400, "at most 50"),
        (r#"{"max_new":0}"#, 400, "at least 1"),
        (r#"{"temperature":-1}"#, 400, "temperature"),
    ];
    for (body, status, wanted) in cases {
        let reply = post(&server, "/v1/generate", body);
        assert_eq!(reply.status, status, "{body}: {}", reply.body);
        let error = reply.json();
        assert_eq!(error.get("ok").and_then(Value::as_bool), Some(false));
        let message =
            error.get("error").and_then(|e| e.get("message")).and_then(Value::as_str).unwrap();
        assert!(message.contains(wanted), "{body}: {message}");
    }
    // A body over the limit is refused before it is read.
    let big = post(&server, "/v1/generate", &format!(r#"{{"prompt":"{}"}}"#, "x".repeat(300)));
    assert_eq!(big.status, 413);
    assert_eq!(get(&server, "/nope").status, 404);
    let wrong = post(&server, "/health", "{}");
    assert_eq!((wrong.status, wrong.header("allow")), (405, Some("GET")));
    let wrong = get(&server, "/v1/generate");
    assert_eq!((wrong.status, wrong.header("allow")), (405, Some("POST")));
    let chunked = send(
        &server,
        "POST /v1/generate HTTP/1.1\r\nHost: t\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
    );
    assert_eq!(chunked.status, 501);
    assert_eq!(send(&server, "nonsense\r\n\r\n").status, 400);
    // After all that, still serving.
    assert_eq!(get(&server, "/health").status, 200);
    server.stop();
}

#[test]
fn another_request_while_all_places_are_taken_is_503() {
    let server = running(Config { max_active: 0, ..quiet() });
    let busy = post(&server, "/v1/generate", "{}");
    assert_eq!(busy.status, 503);
    assert_eq!(busy.header("retry-after"), Some("1"));
    assert_eq!(get(&server, "/health").status, 200, "only writing is limited");
    server.stop();
}

#[test]
fn a_client_that_leaves_mid_stream_frees_its_place() {
    let server = running(Config { max_active: 1, ..quiet() });
    let body =
        r#"{"prompt":"x","max_new":500,"stream":true,"temperature":1.5,"top_k":0,"top_p":1}"#;
    let mut stream = TcpStream::connect(server.addr).unwrap();
    write!(
        stream,
        "POST /v1/generate HTTP/1.1\r\nHost: t\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut first = BufReader::new(stream.try_clone().unwrap());
    let mut line = String::new();
    first.read_line(&mut line).unwrap();
    assert!(line.starts_with("HTTP/1.1 200"), "{line}");
    drop(first);
    drop(stream);
    // The place comes back once the server finds the connection closed.
    let mut freed = false;
    for _ in 0..100 {
        if post(&server, "/v1/generate", r#"{"prompt":"x","max_new":2}"#).status == 200 {
            freed = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    assert!(freed, "the place was never given back");
    server.stop();
}

#[test]
fn a_silent_client_is_timed_out_and_too_many_connections_are_dropped() {
    let server = running(Config { read_timeout: Duration::from_millis(200), ..quiet() });
    let mut stream = TcpStream::connect(server.addr).unwrap();
    stream.write_all(b"GET / HTT").unwrap();
    assert_eq!(read_reply(&mut stream).status, 408);
    assert_eq!(get(&server, "/health").status, 200);
    server.stop();
    let none = running(Config { max_connections: 0, ..quiet() });
    let mut stream = TcpStream::connect(none.addr).unwrap();
    let _ = stream.write_all(b"GET /health HTTP/1.1\r\n\r\n");
    let mut raw = Vec::new();
    let _ = stream.read_to_end(&mut raw);
    assert!(raw.is_empty(), "{raw:?}");
    none.stop();
}

#[test]
fn a_probe_that_connects_and_says_nothing_is_not_answered() {
    let server = running(quiet());
    let mut stream = TcpStream::connect(server.addr).unwrap();
    stream.shutdown(std::net::Shutdown::Write).unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).unwrap();
    assert!(raw.is_empty(), "{raw:?}");
    server.stop();
}

#[test]
fn cors_is_off_unless_asked_for() {
    let server = running(quiet());
    assert!(get(&server, "/health").header("access-control-allow-origin").is_none());
    assert_eq!(send(&server, "OPTIONS /v1/generate HTTP/1.1\r\n\r\n").status, 405);
    server.stop();
    let server = running(Config { cors: Some("https://example.org".to_string()), ..quiet() });
    let reply = get(&server, "/health");
    assert_eq!(reply.header("access-control-allow-origin"), Some("https://example.org"));
    let pre = send(&server, "OPTIONS /v1/generate HTTP/1.1\r\nOrigin: https://example.org\r\n\r\n");
    assert_eq!(pre.status, 204);
    assert_eq!(pre.header("access-control-allow-methods"), Some("GET, POST, OPTIONS"));
    assert_eq!(pre.header("access-control-allow-headers"), Some("content-type"));
    let refused = post(&server, "/v1/generate", "nope");
    assert_eq!(refused.header("access-control-allow-origin"), Some("https://example.org"));
    server.stop();
}

fn spawn_binary(extra: &[&str]) -> (std::process::Child, BufReader<std::process::ChildStdout>) {
    let (weights, tokenizer) = files();
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_midman-server"))
        .args(["--weights", weights.to_str().unwrap(), "--tokenizer", tokenizer.to_str().unwrap()])
        .args(["--port", "0", "--quiet"])
        .args(extra)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let stdout = BufReader::new(child.stdout.take().unwrap());
    (child, stdout)
}

#[test]
fn the_real_binary_listens_and_answers() {
    let (mut child, mut stdout) = spawn_binary(&[]);
    let mut line = String::new();
    stdout.read_line(&mut line).unwrap();
    let addr = line
        .trim()
        .strip_prefix("listening on http://")
        .and_then(|s| s.strip_suffix('/'))
        .unwrap_or_else(|| panic!("{line:?}"))
        .to_string();
    let mut stream = TcpStream::connect(addr).unwrap();
    stream.write_all(b"GET /v1/info HTTP/1.1\r\nHost: t\r\n\r\n").unwrap();
    let reply = read_reply(&mut stream);
    child.kill().unwrap();
    child.wait().unwrap();
    assert_eq!(reply.status, 200);
    assert_eq!(reply.json().get("preset").and_then(Value::as_str), Some("smoke"));
}

#[test]
fn the_real_binary_exits_with_the_documented_codes() {
    let bin = env!("CARGO_BIN_EXE_midman-server");
    let code = |args: &[&str]| {
        std::process::Command::new(bin)
            .args(args)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .unwrap()
            .code()
    };
    assert_eq!(code(&[]), Some(2));
    assert_eq!(code(&["--bogus"]), Some(2));
    assert_eq!(code(&["--help"]), Some(0));
    assert_eq!(code(&["--version"]), Some(0));
    assert_eq!(code(&["--weights", "/no/such", "--tokenizer", "/no/such"]), Some(3));
    let (weights, tokenizer) = files();
    let (w, t) = (weights.to_str().unwrap(), tokenizer.to_str().unwrap());
    assert_eq!(code(&["--weights", w, "--tokenizer", t, "--host", "0.0.0.0"]), Some(2));
    // A port that is taken is an environment problem.
    let taken = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = taken.local_addr().unwrap().port().to_string();
    assert_eq!(code(&["--weights", w, "--tokenizer", t, "--port", &port]), Some(3));
    // A file that is not a model fails the load.
    let junk = weights.with_file_name("junk.safetensors");
    std::fs::write(&junk, b"junk").unwrap();
    assert_eq!(code(&["--weights", junk.to_str().unwrap(), "--tokenizer", t]), Some(1));
}
