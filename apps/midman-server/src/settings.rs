// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-server.md, section "settings.rs"
// ============================================================================
//! The command line of the server.

use crate::api::Config;
use midman_model_config::Preset;
use std::net::IpAddr;
use std::path::PathBuf;

/// The text printed for `--help` and after a usage error.
pub const USAGE: &str = "usage: midman-server --weights FILE --tokenizer FILE [--preset NAME] [--host ADDR] [--port N] [--allow-remote] [--max-new-cap N] [--max-active N] [--max-connections N] [--cors ORIGIN] [--quiet]

  --host ADDR        where to listen (default 127.0.0.1: this device only)
  --port N           the port (default 8080; 0 lets the system choose)
  --allow-remote     listen on an address other than this device. The server has no
                     passwords: anyone who can reach it can use the model's CPU time
  --max-new-cap N    the most new tokens one request may ask for (default 512)
  --max-active N     the most texts written at once (default 2); more are answered 503
  --cors ORIGIN      let a web page from ORIGIN (or * for any) call the API
  --quiet            do not log one line a request

Open http://127.0.0.1:8080/ for a page to try the model from. API: GET /health, GET /v1/info,
POST /v1/generate with a JSON body (prompt, suffix, max_new, temperature, top_k, top_p,
repetition_penalty, repetition_window, seed, special, keep_special, stream).";

/// What the command line asked for.
#[derive(Debug, Clone)]
pub enum Parsed {
    /// `--help`.
    Help,
    /// `--version`.
    Version,
    /// Serve a model.
    Run(Box<Settings>),
}

/// How to serve.
#[derive(Debug, Clone)]
pub struct Settings {
    /// The `weights.safetensors` of a run.
    pub weights: PathBuf,
    /// The `tokenizer.txt` of the same run.
    pub tokenizer: PathBuf,
    /// The shape of the model (worked out from the weights if none).
    pub preset: Option<Preset>,
    /// The address to listen on.
    pub host: String,
    /// The port to listen on.
    pub port: u16,
    /// How the server behaves.
    pub config: Config,
}

fn is_this_device(host: &str) -> bool {
    host == "localhost" || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

fn value<'a>(args: &'a [String], at: &mut usize, flag: &str) -> Result<&'a str, String> {
    *at += 1;
    args.get(*at).map(String::as_str).ok_or_else(|| format!("{flag} needs a value"))
}

fn number<T: std::str::FromStr>(text: &str, flag: &str) -> Result<T, String> {
    text.parse().map_err(|_| format!("`{text}` is not a number for {flag}"))
}

/// Reads the arguments (without the program name).
///
/// # Errors
///
/// A message for an unknown flag, a flag with no value, a value that is not a number, a
/// missing `--weights` or `--tokenizer`, or an address other than this device without
/// `--allow-remote`.
pub fn parse_args(args: &[String]) -> Result<Parsed, String> {
    let mut weights = None;
    let mut tokenizer = None;
    let mut preset = None;
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut allow_remote = false;
    let mut config = Config::default();
    let mut at = 0;
    while at < args.len() {
        let flag = args[at].as_str();
        match flag {
            "--help" | "-h" => return Ok(Parsed::Help),
            "--version" | "-V" => return Ok(Parsed::Version),
            "--allow-remote" => allow_remote = true,
            "--quiet" => config.log = false,
            "--weights" => weights = Some(PathBuf::from(value(args, &mut at, flag)?)),
            "--tokenizer" => tokenizer = Some(PathBuf::from(value(args, &mut at, flag)?)),
            "--preset" => {
                preset =
                    Some(value(args, &mut at, flag)?.parse::<Preset>().map_err(|e| e.to_string())?);
            }
            "--host" => host = value(args, &mut at, flag)?.to_string(),
            "--port" => port = number(value(args, &mut at, flag)?, flag)?,
            "--max-new-cap" => config.max_new_cap = number(value(args, &mut at, flag)?, flag)?,
            "--max-active" => config.max_active = number(value(args, &mut at, flag)?, flag)?,
            "--max-connections" => {
                config.max_connections = number(value(args, &mut at, flag)?, flag)?
            }
            "--cors" => config.cors = Some(value(args, &mut at, flag)?.to_string()),
            other => return Err(format!("unknown argument `{other}`")),
        }
        at += 1;
    }
    let weights = weights.ok_or("--weights is required")?;
    let tokenizer = tokenizer.ok_or("--tokenizer is required")?;
    if config.max_new_cap == 0 {
        return Err("--max-new-cap must be at least 1".to_string());
    }
    if !allow_remote && !is_this_device(&host) {
        return Err(format!(
            "listening on {host} would let other devices use the model, and the server has no passwords; add --allow-remote if you mean it"
        ));
    }
    Ok(Parsed::Run(Box::new(Settings { weights, tokenizer, preset, host, port, config })))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Parsed, String> {
        parse_args(&args.iter().map(|a| (*a).to_string()).collect::<Vec<_>>())
    }

    fn settings(args: &[&str]) -> Settings {
        match parse(args).unwrap() {
            Parsed::Run(settings) => *settings,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn the_defaults_listen_on_this_device() {
        let s = settings(&["--weights", "w", "--tokenizer", "t"]);
        assert_eq!((s.host.as_str(), s.port), ("127.0.0.1", 8080));
        assert_eq!(s.config.max_new_cap, 512);
        assert!(s.config.log && s.config.cors.is_none() && s.preset.is_none());
    }

    #[test]
    fn every_flag_is_read() {
        let s = settings(&[
            "--weights",
            "w",
            "--tokenizer",
            "t",
            "--preset",
            "tiny",
            "--host",
            "::1",
            "--port",
            "0",
            "--max-new-cap",
            "9",
            "--max-active",
            "3",
            "--max-connections",
            "4",
            "--cors",
            "*",
            "--quiet",
        ]);
        assert_eq!((s.host.as_str(), s.port, s.preset), ("::1", 0, Some(Preset::Tiny)));
        assert_eq!(
            (s.config.max_new_cap, s.config.max_active, s.config.max_connections),
            (9, 3, 4)
        );
        assert_eq!(s.config.cors.as_deref(), Some("*"));
        assert!(!s.config.log);
    }

    #[test]
    fn other_devices_need_allow_remote() {
        for host in ["0.0.0.0", "192.168.1.5", "example.com"] {
            let message =
                parse(&["--weights", "w", "--tokenizer", "t", "--host", host]).unwrap_err();
            assert!(message.contains("--allow-remote"), "{host}: {message}");
            assert!(parse(&[
                "--weights",
                "w",
                "--tokenizer",
                "t",
                "--host",
                host,
                "--allow-remote"
            ])
            .is_ok());
        }
        assert!(parse(&["--weights", "w", "--tokenizer", "t", "--host", "localhost"]).is_ok());
    }

    #[test]
    fn mistakes_say_what_is_wrong() {
        assert!(parse(&["--tokenizer", "t"]).unwrap_err().contains("--weights is required"));
        assert!(parse(&["--weights", "w"]).unwrap_err().contains("--tokenizer is required"));
        assert!(parse(&["--weights"]).unwrap_err().contains("needs a value"));
        assert!(parse(&["--weights", "w", "--tokenizer", "t", "--port", "x"])
            .unwrap_err()
            .contains("not a number"));
        assert!(parse(&["--weights", "w", "--tokenizer", "t", "--port", "70000"])
            .unwrap_err()
            .contains("not a number"));
        assert!(parse(&["--weights", "w", "--tokenizer", "t", "--max-new-cap", "0"])
            .unwrap_err()
            .contains("at least 1"));
        assert!(parse(&["--bogus"]).unwrap_err().contains("unknown argument `--bogus`"));
        assert!(matches!(parse(&["--help"]), Ok(Parsed::Help)));
        assert!(matches!(parse(&["-V"]), Ok(Parsed::Version)));
    }
}
