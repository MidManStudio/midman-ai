// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-server.md, section "http.rs"
// ============================================================================
//! Just enough HTTP/1.1: read one request, write one response, close the connection.

use std::io::{self, Read, Write};

/// The most bytes the request line and headers may take.
pub const MAX_HEAD: usize = 16 * 1024;
/// The most headers a request may have.
const MAX_HEADERS: usize = 100;

/// One request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpRequest {
    /// `GET`, `POST`, ...
    pub method: String,
    /// The path, without the query.
    pub path: String,
    /// Header names (lower case) and values.
    pub headers: Vec<(String, String)>,
    /// The body (`Content-Length` bytes).
    pub body: Vec<u8>,
}

impl HttpRequest {
    /// The value of a header (the name in lower case).
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }
}

/// A request that cannot be served, with the status to answer it with. A `status` of 0 means
/// nothing was sent (a probe that connected and left): answer nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpError {
    /// The HTTP status.
    pub status: u16,
    /// What is wrong.
    pub message: String,
}

impl HttpError {
    pub(crate) fn new(status: u16, message: impl Into<String>) -> HttpError {
        HttpError { status, message: message.into() }
    }
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn read_error(e: &io::Error) -> HttpError {
    match e.kind() {
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut => {
            HttpError::new(408, "timed out waiting for the request")
        }
        _ => HttpError::new(400, format!("cannot read the request: {e}")),
    }
}

/// Reads one request from `reader`.
///
/// # Errors
///
/// An [`HttpError`] with the status to answer with: 400 for a request that is not valid HTTP,
/// 408 for a timeout, 413 for a body over `max_body`, 431 for a head over [`MAX_HEAD`] or with
/// too many headers, 501 for a `Transfer-Encoding` (send a `Content-Length`).
pub fn read_request<R: Read>(reader: &mut R, max_body: usize) -> Result<HttpRequest, HttpError> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 2048];
    let head_end = loop {
        if let Some(at) = find(&buf, b"\r\n\r\n") {
            break at;
        }
        if buf.len() > MAX_HEAD {
            return Err(HttpError::new(431, "the request head is too long"));
        }
        let n = reader.read(&mut chunk).map_err(|e| read_error(&e))?;
        if n == 0 {
            return Err(if buf.is_empty() {
                HttpError::new(0, "")
            } else {
                HttpError::new(400, "the connection closed before the request was complete")
            });
        }
        buf.extend_from_slice(&chunk[..n]);
    };
    if head_end > MAX_HEAD {
        return Err(HttpError::new(431, "the request head is too long"));
    }
    let head = std::str::from_utf8(&buf[..head_end])
        .map_err(|_| HttpError::new(400, "the request head is not UTF-8"))?;
    let mut lines = head.split("\r\n");
    let first = lines.next().unwrap_or_default();
    let mut parts = first.split(' ');
    let (Some(method), Some(target), Some(version), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(HttpError::new(400, "the request line is not `METHOD PATH HTTP/1.1`"));
    };
    if !version.starts_with("HTTP/1.") || method.is_empty() || !target.starts_with('/') {
        return Err(HttpError::new(400, "the request line is not `METHOD PATH HTTP/1.1`"));
    }
    let path = target.split(['?', '#']).next().unwrap_or("/").to_string();
    let mut headers = Vec::new();
    for line in lines {
        let (name, value) = line
            .split_once(':')
            .ok_or_else(|| HttpError::new(400, format!("`{line}` is not a header")))?;
        headers.push((name.trim().to_ascii_lowercase(), value.trim().to_string()));
        if headers.len() > MAX_HEADERS {
            return Err(HttpError::new(431, "too many headers"));
        }
    }
    let mut request = HttpRequest { method: method.to_string(), path, headers, body: Vec::new() };
    if request.header("transfer-encoding").is_some() {
        return Err(HttpError::new(
            501,
            "chunked and other transfer encodings are not supported; send a Content-Length",
        ));
    }
    let length = match request.header("content-length") {
        None => 0,
        Some(value) => value
            .parse::<usize>()
            .map_err(|_| HttpError::new(400, format!("`{value}` is not a Content-Length")))?,
    };
    if length > max_body {
        return Err(HttpError::new(
            413,
            format!("the body is {length} bytes; the limit is {max_body}"),
        ));
    }
    let mut body = buf[head_end + 4..].to_vec();
    body.truncate(length);
    while body.len() < length {
        let want = (length - body.len()).min(chunk.len());
        let n = reader.read(&mut chunk[..want]).map_err(|e| read_error(&e))?;
        if n == 0 {
            return Err(HttpError::new(400, "the connection closed before the body was complete"));
        }
        body.extend_from_slice(&chunk[..n]);
    }
    request.body = body;
    Ok(request)
}

/// The reason phrase of a status.
pub fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        _ => "Status",
    }
}

/// Writes the status line and headers (every response closes the connection).
///
/// # Errors
///
/// An I/O error from `w`.
pub fn write_head<W: Write>(
    w: &mut W,
    status: u16,
    content_type: &str,
    content_length: Option<usize>,
    extra: &[(String, String)],
) -> io::Result<()> {
    write!(w, "HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\n", reason(status))?;
    if let Some(length) = content_length {
        write!(w, "Content-Length: {length}\r\n")?;
    }
    for (name, value) in extra {
        write!(w, "{name}: {value}\r\n")?;
    }
    write!(w, "Connection: close\r\n\r\n")
}

/// Writes a whole response.
///
/// # Errors
///
/// An I/O error from `w`.
pub fn write_response<W: Write>(
    w: &mut W,
    status: u16,
    content_type: &str,
    extra: &[(String, String)],
    body: &[u8],
) -> io::Result<()> {
    write_head(w, status, content_type, Some(body.len()), extra)?;
    w.write_all(body)?;
    w.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str, max_body: usize) -> Result<HttpRequest, HttpError> {
        read_request(&mut text.as_bytes(), max_body)
    }

    #[test]
    fn a_get_and_a_post_are_read() {
        let get = read("GET /v1/info?x=1 HTTP/1.1\r\nHost: a\r\nX-Thing:  b \r\n\r\n", 10).unwrap();
        assert_eq!((get.method.as_str(), get.path.as_str()), ("GET", "/v1/info"));
        assert_eq!(get.header("x-thing"), Some("b"));
        assert!(get.body.is_empty());
        let post =
            read("POST /v1/generate HTTP/1.0\r\nContent-Length: 5\r\n\r\nhello-and-more", 10)
                .unwrap();
        assert_eq!(post.body, b"hello");
    }

    #[test]
    fn a_body_exactly_at_the_limit_is_read_and_one_byte_over_is_not() {
        let at = read("POST / HTTP/1.1\r\nContent-Length: 10\r\n\r\n0123456789", 10).unwrap();
        assert_eq!(at.body.len(), 10);
        assert_eq!(
            read("POST / HTTP/1.1\r\nContent-Length: 11\r\n\r\n0123456789a", 10)
                .unwrap_err()
                .status,
            413
        );
        // A head of exactly the limit is read, and a longer one is not.
        let name = "a".repeat(MAX_HEAD - "GET / HTTP/1.1\r\nX: ".len());
        let at = format!("GET / HTTP/1.1\r\nX: {name}\r\n\r\n");
        assert_eq!(at.len() - 4, MAX_HEAD);
        assert!(read(&at, 10).is_ok());
        let over = format!("GET / HTTP/1.1\r\nX: {name}a\r\n\r\n");
        assert_eq!(read(&over, 10).unwrap_err().status, 431);
    }

    #[test]
    fn a_body_that_arrives_in_pieces_is_read_whole() {
        struct Slow(Vec<Vec<u8>>);
        impl Read for Slow {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                if self.0.is_empty() {
                    return Ok(0);
                }
                let piece = self.0.remove(0);
                buf[..piece.len()].copy_from_slice(&piece);
                Ok(piece.len())
            }
        }
        let mut slow = Slow(vec![
            b"POST /x HTTP/1.1\r\nContent-Le".to_vec(),
            b"ngth: 6\r\n\r\nab".to_vec(),
            b"c".to_vec(),
            b"def".to_vec(),
        ]);
        assert_eq!(read_request(&mut slow, 100).unwrap().body, b"abcdef");
    }

    #[test]
    fn bad_requests_get_the_right_status() {
        let status = |text: &str| read(text, 10).unwrap_err().status;
        assert_eq!(status(""), 0);
        assert_eq!(status("GET / HTTP/1.1\r\n"), 400);
        assert_eq!(status("GET /\r\n\r\n"), 400);
        assert_eq!(status("GET / FTP/1.1\r\n\r\n"), 400);
        assert_eq!(status("GET x HTTP/1.1\r\n\r\n"), 400);
        assert_eq!(status("GET / HTTP/1.1 extra\r\n\r\n"), 400);
        assert_eq!(status("GET / HTTP/1.1\r\nnot a header\r\n\r\n"), 400);
        assert_eq!(status("POST / HTTP/1.1\r\nContent-Length: abc\r\n\r\n"), 400);
        assert_eq!(status("POST / HTTP/1.1\r\nContent-Length: 11\r\n\r\n"), 413);
        assert_eq!(status("POST / HTTP/1.1\r\nContent-Length: 5\r\n\r\nab"), 400);
        assert_eq!(status("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"), 501);
        let long = format!("GET / HTTP/1.1\r\nX: {}\r\n\r\n", "a".repeat(MAX_HEAD));
        assert_eq!(status(&long), 431);
        let many = format!("GET / HTTP/1.1\r\n{}\r\n", "X: 1\r\n".repeat(101));
        assert_eq!(status(&many), 431);
    }

    #[test]
    fn a_head_that_never_ends_is_refused_as_soon_as_it_is_too_long() {
        // No blank line ever comes: the reader must stop at the limit, not read on to the end.
        let endless = "a".repeat(MAX_HEAD + 100);
        assert_eq!(read(&endless, 10).unwrap_err().status, 431);
    }

    #[test]
    fn a_timeout_is_408() {
        struct Never;
        impl Read for Never {
            fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
                Err(io::ErrorKind::WouldBlock.into())
            }
        }
        assert_eq!(read_request(&mut Never, 10).unwrap_err().status, 408);
    }

    #[test]
    fn a_response_has_its_length_and_closes() {
        let mut out = Vec::new();
        write_response(
            &mut out,
            404,
            "text/plain",
            &[("X-A".to_string(), "b".to_string())],
            b"nope",
        )
        .unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with("HTTP/1.1 404 Not Found\r\nContent-Type: text/plain\r\nContent-Length: 4\r\nX-A: b\r\nConnection: close\r\n\r\nnope"), "{text}");
    }
}
