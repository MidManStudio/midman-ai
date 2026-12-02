// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-server.md, section "api.rs"
// ============================================================================
//! The routes: what each path does, and how a JSON body becomes a request to the model.

use crate::http::{reason, write_head, write_response, HttpRequest};
use midman_runtime::{LoadedModel, Request};
use midman_tools::json::{parse, to_json, Value};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// The one page the server serves at `/`.
const PAGE: &str = include_str!("page.html");

/// The version of the JSON documents. Fields are added, never repurposed.
const SCHEMA: i64 = 1;

/// How the server behaves.
#[derive(Debug, Clone)]
pub struct Config {
    /// The most new tokens one request may ask for (a request above it is refused).
    pub max_new_cap: usize,
    /// The most bytes of a request body.
    pub max_body: usize,
    /// The most texts written at once; another request is answered 503.
    pub max_active: usize,
    /// The most connections open at once; another is closed at once.
    pub max_connections: usize,
    /// How long to wait for the bytes of a request.
    pub read_timeout: Duration,
    /// An origin allowed to call the API from a web page (`*` for any), or none.
    pub cors: Option<String>,
    /// Whether to write one line to standard error for each request.
    pub log: bool,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            max_new_cap: 512,
            max_body: 64 * 1024,
            max_active: 2,
            max_connections: 32,
            read_timeout: Duration::from_secs(10),
            cors: None,
            log: true,
        }
    }
}

/// A request that is refused, with the status and the kind of error to say.
#[derive(Debug)]
struct Refusal {
    status: u16,
    kind: &'static str,
    message: String,
}

fn usage(message: impl Into<String>) -> Refusal {
    Refusal { status: 400, kind: "usage", message: message.into() }
}

fn text(s: &str) -> Value {
    Value::String(s.to_string())
}

fn int(n: usize) -> Value {
    Value::Int(i64::try_from(n).unwrap_or(i64::MAX))
}

fn document(ok: bool, fields: Vec<(&str, Value)>) -> Value {
    let mut members =
        vec![("schema".to_string(), Value::Int(SCHEMA)), ("ok".to_string(), Value::Bool(ok))];
    members.extend(fields.into_iter().map(|(k, v)| (k.to_string(), v)));
    Value::Object(members)
}

fn error_document(kind: &str, message: &str) -> Value {
    document(
        false,
        vec![(
            "error",
            Value::Object(vec![
                ("kind".to_string(), text(kind)),
                ("message".to_string(), text(message)),
            ]),
        )],
    )
}

/// Counts the texts being written, and gives the place back when dropped.
struct Slot<'a>(&'a AtomicUsize);

impl<'a> Slot<'a> {
    fn take(active: &'a AtomicUsize, max: usize) -> Option<Slot<'a>> {
        if active.fetch_add(1, Ordering::SeqCst) >= max {
            active.fetch_sub(1, Ordering::SeqCst);
            return None;
        }
        Some(Slot(active))
    }
}

impl Drop for Slot<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// The fields a generate request may have.
const FIELDS: [&str; 12] = [
    "prompt",
    "suffix",
    "max_new",
    "temperature",
    "top_k",
    "top_p",
    "repetition_penalty",
    "repetition_window",
    "seed",
    "special",
    "keep_special",
    "stream",
];

fn whole(body: &Value, name: &str) -> Result<Option<u64>, Refusal> {
    match body.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Int(n)) if *n >= 0 => Ok(Some(*n as u64)),
        Some(_) => Err(usage(format!("{name} must be a whole number, 0 or more"))),
    }
}

fn number(body: &Value, name: &str) -> Result<Option<f32>, Refusal> {
    match body.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => match v.as_f64() {
            Some(x) => Ok(Some(x as f32)),
            None => Err(usage(format!("{name} must be a number"))),
        },
    }
}

fn flag(body: &Value, name: &str) -> Result<bool, Refusal> {
    match body.get(name) {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(usage(format!("{name} must be true or false"))),
    }
}

fn string(body: &Value, name: &str) -> Result<Option<String>, Refusal> {
    match body.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(usage(format!("{name} must be a string"))),
    }
}

/// Turns a body into a request for the model, and whether the answer is to be streamed.
fn read_generate(body: &[u8], cap: usize) -> Result<(Request, bool), Refusal> {
    let body = std::str::from_utf8(body).map_err(|_| usage("the body is not UTF-8 text"))?;
    let body = parse(body).map_err(|e| {
        usage(format!("the body is not JSON: {} (at byte {})", e.message, e.offset))
    })?;
    let Value::Object(members) = &body else {
        return Err(usage(format!("the body must be a JSON object, not {}", body.type_name())));
    };
    if let Some((name, _)) = members.iter().find(|(k, _)| !FIELDS.contains(&k.as_str())) {
        return Err(usage(format!("unknown field `{name}`; the fields are {}", FIELDS.join(", "))));
    }
    let d = Request::default();
    // Left out, max_new is the default, or the cap if that is lower.
    let max_new = whole(&body, "max_new")?
        .map_or(d.max_new.min(cap), |n| usize::try_from(n).unwrap_or(usize::MAX));
    if max_new == 0 {
        return Err(usage("max_new must be at least 1"));
    }
    if max_new > cap {
        return Err(usage(format!(
            "max_new is {max_new}; this server writes at most {cap} tokens a request"
        )));
    }
    let request = Request {
        prompt: string(&body, "prompt")?.unwrap_or_default(),
        suffix: string(&body, "suffix")?,
        max_new,
        temperature: number(&body, "temperature")?.unwrap_or(d.temperature),
        top_k: whole(&body, "top_k")?.map_or(d.top_k, |n| usize::try_from(n).unwrap_or(usize::MAX)),
        top_p: number(&body, "top_p")?.unwrap_or(d.top_p),
        repetition_penalty: number(&body, "repetition_penalty")?.unwrap_or(d.repetition_penalty),
        repetition_window: whole(&body, "repetition_window")?
            .map_or(d.repetition_window, |n| usize::try_from(n).unwrap_or(usize::MAX)),
        seed: whole(&body, "seed")?.unwrap_or(d.seed),
        special: flag(&body, "special")?,
        keep_special: flag(&body, "keep_special")?,
        no_end: false,
    };
    Ok((request, flag(&body, "stream")?))
}

fn cors_headers(config: &Config) -> Vec<(String, String)> {
    match &config.cors {
        Some(origin) => vec![
            ("Access-Control-Allow-Origin".to_string(), origin.clone()),
            ("Access-Control-Allow-Headers".to_string(), "content-type".to_string()),
            ("Access-Control-Allow-Methods".to_string(), "GET, POST, OPTIONS".to_string()),
        ],
        None => Vec::new(),
    }
}

fn send_json<W: Write>(w: &mut W, status: u16, extra: &[(String, String)], value: &Value) -> u16 {
    let _ = write_response(w, status, "application/json", extra, to_json(value).as_bytes());
    status
}

fn refuse<W: Write>(w: &mut W, extra: &[(String, String)], refusal: &Refusal) -> u16 {
    send_json(w, refusal.status, extra, &error_document(refusal.kind, &refusal.message))
}

/// Answers one request on `w` and returns the status sent (for the log).
pub fn handle<W: Write>(
    model: &LoadedModel,
    config: &Config,
    active: &AtomicUsize,
    request: &HttpRequest,
    w: &mut W,
) -> u16 {
    let mut extra = cors_headers(config);
    let method = request.method.as_str();
    match (method, request.path.as_str()) {
        ("OPTIONS", _) if config.cors.is_some() => {
            let _ = write_response(w, 204, "text/plain", &extra, b"");
            204
        }
        ("GET", "/" | "/index.html") => {
            extra.push(("Cache-Control".to_string(), "no-cache".to_string()));
            let _ = write_response(w, 200, "text/html; charset=utf-8", &extra, PAGE.as_bytes());
            200
        }
        ("GET", "/health") => send_json(w, 200, &extra, &document(true, Vec::new())),
        ("GET", "/v1/info") => {
            let info = model.info();
            let fields = vec![
                ("preset", text(&info.preset.to_string())),
                ("parameters", int(info.parameters)),
                ("vocab_size", int(info.vocab_size)),
                ("window", int(info.window)),
                ("fim", Value::Bool(info.fim)),
                ("max_new_cap", int(config.max_new_cap)),
            ];
            send_json(w, 200, &extra, &document(true, fields))
        }
        ("POST", "/v1/generate") => generate(model, config, active, request, w, &extra),
        (_, "/" | "/index.html" | "/health" | "/v1/info" | "/v1/generate") => {
            let allow = if request.path == "/v1/generate" { "POST" } else { "GET" };
            extra.push(("Allow".to_string(), allow.to_string()));
            refuse(
                w,
                &extra,
                &Refusal {
                    status: 405,
                    kind: "usage",
                    message: format!("{} takes {allow}", request.path),
                },
            )
        }
        _ => refuse(
            w,
            &extra,
            &Refusal {
                status: 404,
                kind: "usage",
                message: format!("no such path `{}`", request.path),
            },
        ),
    }
}

fn generate<W: Write>(
    model: &LoadedModel,
    config: &Config,
    active: &AtomicUsize,
    request: &HttpRequest,
    w: &mut W,
    extra: &[(String, String)],
) -> u16 {
    let (asked, stream) = match read_generate(&request.body, config.max_new_cap) {
        Ok(read) => read,
        Err(refusal) => return refuse(w, extra, &refusal),
    };
    let Some(_slot) = Slot::take(active, config.max_active) else {
        let mut busy = extra.to_vec();
        busy.push(("Retry-After".to_string(), "1".to_string()));
        return refuse(
            w,
            &busy,
            &Refusal {
                status: 503,
                kind: "busy",
                message: "the model is writing other texts; try again".to_string(),
            },
        );
    };
    let started = Instant::now();
    if !stream {
        return match model.generate(&asked, |_| true) {
            Ok(output) => {
                let fields = vec![
                    ("text", text(&output.text)),
                    ("prompt_tokens", int(output.prompt_tokens)),
                    ("dropped_tokens", int(output.dropped_tokens)),
                    ("new_tokens", int(output.new_tokens)),
                    ("finish", text(output.finish.as_str())),
                    ("seconds", Value::Float(started.elapsed().as_secs_f64())),
                ];
                send_json(w, 200, extra, &document(true, fields))
            }
            Err(e) => {
                refuse(w, extra, &Refusal { status: 400, kind: "failed", message: e.to_string() })
            }
        };
    }
    // A prompt that cannot be made is a refusal before any bytes of the stream are sent.
    if let Err(e) = model.prompt_tokens(&asked) {
        return refuse(w, extra, &Refusal { status: 400, kind: "failed", message: e.to_string() });
    }
    let mut head = extra.to_vec();
    head.push(("Cache-Control".to_string(), "no-cache".to_string()));
    head.push(("X-Accel-Buffering".to_string(), "no".to_string()));
    if write_head(w, 200, "text/event-stream", None, &head).and_then(|()| w.flush()).is_err() {
        return 200;
    }
    let event = |w: &mut W, value: &Value| -> bool {
        write!(w, "data: {}\n\n", to_json(value)).and_then(|()| w.flush()).is_ok()
    };
    let result = model.generate(&asked, |piece| {
        event(w, &Value::Object(vec![("text".to_string(), text(piece))]))
    });
    match result {
        Ok(output) => {
            let done = Value::Object(vec![
                ("done".to_string(), Value::Bool(true)),
                ("prompt_tokens".to_string(), int(output.prompt_tokens)),
                ("dropped_tokens".to_string(), int(output.dropped_tokens)),
                ("new_tokens".to_string(), int(output.new_tokens)),
                ("finish".to_string(), text(output.finish.as_str())),
                ("seconds".to_string(), Value::Float(started.elapsed().as_secs_f64())),
            ]);
            let _ = event(w, &done);
        }
        Err(e) => {
            let _ = event(w, &error_document("failed", &e.to_string()));
        }
    }
    200
}

/// Answers a request that could not be read (a bad request line, a body that is too big, a
/// timeout) and returns the status sent.
pub fn http_error<W: Write>(config: &Config, w: &mut W, status: u16, message: &str) -> u16 {
    refuse(
        w,
        &cors_headers(config),
        &Refusal { status, kind: "usage", message: message.to_string() },
    )
}

/// The line written to standard error for a request.
pub fn log_line(request: &HttpRequest, status: u16, seconds: f64) -> String {
    format!("{} {} {status} {} {seconds:.3}s", request.method, request.path, reason(status))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(body: &str) -> Result<(Request, bool), Refusal> {
        read_generate(body.as_bytes(), 100)
    }

    fn message(body: &str) -> String {
        read(body).expect_err("should be refused").message
    }

    #[test]
    fn an_empty_object_is_all_defaults_and_fields_are_read() {
        let (request, stream) = read_generate(b"{}", 500).unwrap();
        assert_eq!(request, Request::default());
        assert!(!stream);
        // A low cap lowers the default instead of refusing a request that asked for nothing.
        let (request, _) = read("{}").unwrap();
        assert_eq!(request, Request { max_new: 100, ..Request::default() });
        let (request, stream) = read(
            r#"{"prompt":"a","suffix":"b","max_new":7,"temperature":1,"top_k":3,"top_p":0.5,
                "repetition_penalty":1.1,"repetition_window":9,"seed":42,"special":true,
                "keep_special":true,"stream":true}"#,
        )
        .unwrap();
        assert!(stream);
        assert_eq!(request.prompt, "a");
        assert_eq!(request.suffix.as_deref(), Some("b"));
        assert_eq!(
            (request.max_new, request.top_k, request.repetition_window, request.seed),
            (7, 3, 9, 42)
        );
        assert_eq!((request.temperature, request.top_p), (1.0, 0.5));
        assert!(request.special && request.keep_special);
        // null is the same as leaving a field out.
        let (request, _) = read_generate(br#"{"suffix":null,"max_new":null}"#, 500).unwrap();
        assert_eq!(request, Request::default());
    }

    #[test]
    fn bad_bodies_are_refused_with_a_reason() {
        assert!(message("nope").contains("not JSON"));
        assert!(message("[1]").contains("must be a JSON object, not array"));
        assert!(message(r#"{"promt":"x"}"#).contains("unknown field `promt`"));
        assert!(message(r#"{"max_new":0}"#).contains("at least 1"));
        assert!(message(r#"{"max_new":101}"#).contains("at most 100"));
        assert_eq!(read(r#"{"max_new":100}"#).unwrap().0.max_new, 100);
        assert!(message(r#"{"max_new":-1}"#).contains("whole number"));
        assert!(message(r#"{"max_new":1.5}"#).contains("whole number"));
        assert!(message(r#"{"temperature":"hot"}"#).contains("must be a number"));
        assert!(message(r#"{"prompt":5}"#).contains("must be a string"));
        assert!(message(r#"{"stream":"yes"}"#).contains("true or false"));
        assert!(read_generate(&[0xff, 0xfe], 100).unwrap_err().message.contains("UTF-8"));
    }

    #[test]
    fn slots_are_counted_and_given_back() {
        let active = AtomicUsize::new(0);
        let first = Slot::take(&active, 2).unwrap();
        let second = Slot::take(&active, 2).unwrap();
        assert!(Slot::take(&active, 2).is_none());
        assert_eq!(active.load(Ordering::SeqCst), 2);
        drop(first);
        let third = Slot::take(&active, 2).unwrap();
        drop((second, third));
        assert_eq!(active.load(Ordering::SeqCst), 0);
        assert!(Slot::take(&active, 0).is_none());
        assert_eq!(active.load(Ordering::SeqCst), 0);
    }
}
