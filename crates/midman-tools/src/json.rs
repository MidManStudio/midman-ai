// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tools.md, section "json.rs"
// ============================================================================
//! JSON: a strict parser and a writer, for the calls a model makes and the schemas it is shown.

use std::fmt;

/// How deep arrays and objects may nest. Deeper input is an error, not a stack overflow.
pub const MAX_DEPTH: usize = 64;

/// A JSON value. Objects keep the order of their keys.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// `null`.
    Null,
    /// `true` or `false`.
    Bool(bool),
    /// A number written without a fraction or exponent that fits in an `i64`.
    Int(i64),
    /// Any other number (it is finite: JSON has no infinity or NaN).
    Float(f64),
    /// A string.
    String(String),
    /// An array.
    Array(Vec<Value>),
    /// An object: keys in the order written, each once.
    Object(Vec<(String, Value)>),
}

impl Value {
    /// The value of `key` if this is an object that has it.
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Object(members) => members.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// The text of a string.
    pub fn as_str(&self) -> Option<&str> {
        if let Value::String(s) = self {
            Some(s)
        } else {
            None
        }
    }

    /// The number of an integer.
    pub fn as_i64(&self) -> Option<i64> {
        if let Value::Int(n) = self {
            Some(*n)
        } else {
            None
        }
    }

    /// The number of an integer or a float, as a float.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Int(n) => Some(*n as f64),
            Value::Float(x) => Some(*x),
            _ => None,
        }
    }

    /// The truth of a boolean.
    pub fn as_bool(&self) -> Option<bool> {
        if let Value::Bool(b) = self {
            Some(*b)
        } else {
            None
        }
    }

    /// The items of an array.
    pub fn as_array(&self) -> Option<&[Value]> {
        if let Value::Array(items) = self {
            Some(items)
        } else {
            None
        }
    }

    /// The name of the kind of value, as JSON calls it (`integer` and `number` for the two
    /// kinds of number): for messages.
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Null => "null",
            Value::Bool(_) => "boolean",
            Value::Int(_) => "integer",
            Value::Float(_) => "number",
            Value::String(_) => "string",
            Value::Array(_) => "array",
            Value::Object(_) => "object",
        }
    }
}

/// Why a text is not JSON, and where (a byte offset into it).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonError {
    /// The byte offset of the problem.
    pub offset: usize,
    /// What is wrong.
    pub message: String,
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (at byte {})", self.message, self.offset)
    }
}

impl std::error::Error for JsonError {}

struct Parser<'a> {
    text: &'a str,
    bytes: &'a [u8],
    at: usize,
}

type Parsed<T> = std::result::Result<T, JsonError>;

/// Parses one JSON value that fills the whole text (whitespace around it allowed).
///
/// The parser is strict, as RFC 8259 is: no comments, no trailing commas, no single quotes, no
/// leading zeros, no raw control characters in strings, no lone surrogates in `\u` escapes, no
/// byte order mark, and no key twice in an object (the answer would depend on which one a
/// reader takes). Nesting deeper than [`MAX_DEPTH`] is refused.
///
/// # Errors
///
/// Returns a [`JsonError`] with the offset of the first problem.
pub fn parse(text: &str) -> Parsed<Value> {
    let mut parser = Parser { text, bytes: text.as_bytes(), at: 0 };
    parser.skip_space();
    if parser.at == parser.bytes.len() {
        return Err(parser.error("the text is empty, a value was expected"));
    }
    let value = parser.value(0)?;
    parser.skip_space();
    if parser.at != parser.bytes.len() {
        return Err(parser.error("unexpected characters after the value"));
    }
    Ok(value)
}

impl Parser<'_> {
    fn error(&self, message: &str) -> JsonError {
        JsonError { offset: self.at, message: message.to_string() }
    }

    fn skip_space(&mut self) {
        while matches!(self.bytes.get(self.at), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.at).copied()
    }

    fn expect(&mut self, byte: u8, what: &str) -> Parsed<()> {
        if self.peek() == Some(byte) {
            self.at += 1;
            Ok(())
        } else {
            Err(self.error(what))
        }
    }

    fn literal(&mut self, word: &str, value: Value) -> Parsed<Value> {
        if self.text[self.at..].starts_with(word) {
            self.at += word.len();
            Ok(value)
        } else {
            Err(self.error(&format!("expected `{word}`")))
        }
    }

    fn value(&mut self, depth: usize) -> Parsed<Value> {
        match self.peek() {
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => Ok(Value::String(self.string()?)),
            Some(b't') => self.literal("true", Value::Bool(true)),
            Some(b'f') => self.literal("false", Value::Bool(false)),
            Some(b'n') => self.literal("null", Value::Null),
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(_) => Err(self.error("a value was expected")),
            None => Err(self.error("the text ends where a value was expected")),
        }
    }

    fn array(&mut self, depth: usize) -> Parsed<Value> {
        if depth >= MAX_DEPTH {
            return Err(self.error(&format!("nesting is deeper than {MAX_DEPTH}")));
        }
        self.at += 1; // [
        let mut items = Vec::new();
        self.skip_space();
        if self.peek() == Some(b']') {
            self.at += 1;
            return Ok(Value::Array(items));
        }
        loop {
            self.skip_space();
            items.push(self.value(depth + 1)?);
            self.skip_space();
            match self.peek() {
                Some(b',') => self.at += 1,
                Some(b']') => {
                    self.at += 1;
                    return Ok(Value::Array(items));
                }
                _ => return Err(self.error("expected `,` or `]` in an array")),
            }
        }
    }

    fn object(&mut self, depth: usize) -> Parsed<Value> {
        if depth >= MAX_DEPTH {
            return Err(self.error(&format!("nesting is deeper than {MAX_DEPTH}")));
        }
        self.at += 1; // {
        let mut members: Vec<(String, Value)> = Vec::new();
        self.skip_space();
        if self.peek() == Some(b'}') {
            self.at += 1;
            return Ok(Value::Object(members));
        }
        loop {
            self.skip_space();
            if self.peek() != Some(b'"') {
                return Err(self.error("expected a string as the name of a member"));
            }
            let key_at = self.at;
            let key = self.string()?;
            if members.iter().any(|(k, _)| k == &key) {
                return Err(JsonError {
                    offset: key_at,
                    message: format!("the key `{key}` is there twice"),
                });
            }
            self.skip_space();
            self.expect(b':', "expected `:` after the name of a member")?;
            self.skip_space();
            let value = self.value(depth + 1)?;
            members.push((key, value));
            self.skip_space();
            match self.peek() {
                Some(b',') => self.at += 1,
                Some(b'}') => {
                    self.at += 1;
                    return Ok(Value::Object(members));
                }
                _ => return Err(self.error("expected `,` or `}` in an object")),
            }
        }
    }

    fn hex4(&mut self) -> Parsed<u32> {
        let end = self.at + 4;
        let digits = self
            .bytes
            .get(self.at..end)
            .ok_or_else(|| self.error("a `\\u` escape needs four hex digits"))?;
        let mut code = 0u32;
        for &d in digits {
            let value = match d {
                b'0'..=b'9' => d - b'0',
                b'a'..=b'f' => d - b'a' + 10,
                b'A'..=b'F' => d - b'A' + 10,
                _ => return Err(self.error("a `\\u` escape needs four hex digits")),
            };
            code = code * 16 + u32::from(value);
        }
        self.at = end;
        Ok(code)
    }

    fn string(&mut self) -> Parsed<String> {
        self.at += 1; // the opening quote
        let mut out = String::new();
        loop {
            let start = self.at;
            // A run of ordinary characters: copy it whole (the ends are ASCII, so it is valid).
            while let Some(b) = self.peek() {
                if b == b'"' || b == b'\\' || b < 0x20 {
                    break;
                }
                self.at += 1;
            }
            out.push_str(&self.text[start..self.at]);
            match self.peek() {
                None => return Err(self.error("the string is not closed")),
                Some(b'"') => {
                    self.at += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.at += 1;
                    let escape =
                        self.peek().ok_or_else(|| self.error("the text ends inside an escape"))?;
                    self.at += 1;
                    match escape {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => out.push(self.unicode_escape()?),
                        _ => {
                            self.at -= 1;
                            return Err(self.error("not a valid escape"));
                        }
                    }
                }
                Some(_) => {
                    return Err(self.error("a raw control character in a string must be escaped"))
                }
            }
        }
    }

    /// After `\u`: one code unit, or a pair of surrogates, as a character.
    fn unicode_escape(&mut self) -> Parsed<char> {
        let first_at = self.at;
        let first = self.hex4()?;
        match first {
            0xD800..=0xDBFF => {
                if !self.text[self.at..].starts_with("\\u") {
                    return Err(JsonError {
                        offset: first_at,
                        message: "a high surrogate has no low surrogate after it".to_string(),
                    });
                }
                self.at += 2;
                let second_at = self.at;
                let second = self.hex4()?;
                if !(0xDC00..=0xDFFF).contains(&second) {
                    return Err(JsonError {
                        offset: second_at,
                        message:
                            "a high surrogate is followed by something that is not a low surrogate"
                                .to_string(),
                    });
                }
                char::from_u32(0x10000 + ((first - 0xD800) << 10) + (second - 0xDC00))
                    .ok_or_else(|| self.error("not a character"))
            }
            0xDC00..=0xDFFF => Err(JsonError {
                offset: first_at,
                message: "a low surrogate with no high surrogate before it".to_string(),
            }),
            other => char::from_u32(other).ok_or_else(|| self.error("not a character")),
        }
    }

    fn digits(&mut self) -> usize {
        let start = self.at;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.at += 1;
        }
        self.at - start
    }

    fn number(&mut self) -> Parsed<Value> {
        let start = self.at;
        if self.peek() == Some(b'-') {
            self.at += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.at += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self.error("a number must not have a leading zero"));
                }
            }
            Some(b'1'..=b'9') => {
                self.digits();
            }
            _ => return Err(self.error("a digit was expected in a number")),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.at += 1;
            if self.digits() == 0 {
                return Err(self.error("a digit was expected after the decimal point"));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.at += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.at += 1;
            }
            if self.digits() == 0 {
                return Err(self.error("a digit was expected in the exponent"));
            }
        }
        let text = &self.text[start..self.at];
        if !is_float {
            if let Ok(n) = text.parse::<i64>() {
                return Ok(Value::Int(n));
            }
        }
        match text.parse::<f64>() {
            Ok(x) if x.is_finite() => Ok(Value::Float(x)),
            _ => {
                Err(JsonError { offset: start, message: "the number is out of range".to_string() })
            }
        }
    }
}

/// Writes a value as compact JSON (no spaces). A float that is not finite, which JSON cannot
/// say, is written as `null`; a float that is whole is written with `.0` so that it reads back
/// as a float.
pub fn to_json(value: &Value) -> String {
    let mut out = String::new();
    write_value(value, &mut out);
    out
}

fn write_value(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Int(n) => out.push_str(&n.to_string()),
        Value::Float(x) => {
            if x.is_finite() {
                let text = x.to_string();
                out.push_str(&text);
                if !text.contains('.') {
                    out.push_str(".0");
                }
            } else {
                out.push_str("null");
            }
        }
        Value::String(s) => write_string(s, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_value(item, out);
            }
            out.push(']');
        }
        Value::Object(members) => {
            out.push('{');
            for (i, (key, item)) in members.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_string(key, out);
                out.push(':');
                write_value(item, out);
            }
            out.push('}');
        }
    }
}

fn write_string(text: &str, out: &mut String) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;
    use midman_foundation::Rng;

    fn ok(text: &str) -> Value {
        parse(text).unwrap_or_else(|e| panic!("{text:?} should parse: {e}"))
    }

    fn err(text: &str) -> JsonError {
        match parse(text) {
            Ok(v) => panic!("{text:?} should not parse, got {v:?}"),
            Err(e) => e,
        }
    }

    fn s(text: &str) -> Value {
        Value::String(text.to_string())
    }

    #[test]
    fn the_literals() {
        assert_eq!(ok("null"), Value::Null);
        assert_eq!(ok("true"), Value::Bool(true));
        assert_eq!(ok("false"), Value::Bool(false));
        assert_eq!(ok("  \t\r\n null \n"), Value::Null);
    }

    #[test]
    fn integers_and_floats_are_told_apart() {
        for (text, want) in [
            ("0", Value::Int(0)),
            ("-0", Value::Int(0)),
            ("7", Value::Int(7)),
            ("-12", Value::Int(-12)),
            ("123456789012", Value::Int(123_456_789_012)),
            ("9223372036854775807", Value::Int(i64::MAX)),
            ("-9223372036854775808", Value::Int(i64::MIN)),
            ("9223372036854775808", Value::Float(9_223_372_036_854_775_808.0)),
            ("1.0", Value::Float(1.0)),
            ("1.5", Value::Float(1.5)),
            ("-0.0", Value::Float(-0.0)),
            ("1e3", Value::Float(1000.0)),
            ("1E+2", Value::Float(100.0)),
            ("1.5e-3", Value::Float(0.0015)),
            ("2e0", Value::Float(2.0)),
        ] {
            assert_eq!(ok(text), want, "{text}");
        }
    }

    #[test]
    fn strings_with_every_escape() {
        assert_eq!(ok(r#""""#), s(""));
        assert_eq!(ok(r#""abc""#), s("abc"));
        assert_eq!(ok(r#""a\"b\\c\/d\b\f\n\r\t""#), s("a\"b\\c/d\u{8}\u{c}\n\r\t"));
        assert_eq!(ok(r#""\u00e9\u0041\u0000""#), s("éA\u{0}"));
        assert_eq!(ok(r#""\ud83e\udd80""#), s("\u{1F980}"));
        assert_eq!(ok("\"raw é € \u{1F980} text\""), s("raw é € \u{1F980} text"));
        assert_eq!(ok(r#""\uD83E\uDD80""#), s("\u{1F980}"), "hex digits of either case");
    }

    #[test]
    fn arrays_and_objects_nest_and_keep_their_order() {
        assert_eq!(ok("[]"), Value::Array(vec![]));
        assert_eq!(ok("{}"), Value::Object(vec![]));
        assert_eq!(
            ok(" [ 1 , [ 2 , [ ] ] , { } ] "),
            Value::Array(vec![
                Value::Int(1),
                Value::Array(vec![Value::Int(2), Value::Array(vec![])]),
                Value::Object(vec![])
            ])
        );
        let v = ok(r#"{"b":1,"a":{"x":[true,null]},"c":"s"}"#);
        let Value::Object(members) = &v else { panic!("not an object") };
        let keys: Vec<&str> = members.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(keys, vec!["b", "a", "c"]);
        assert_eq!(
            v.get("a").unwrap().get("x"),
            Some(&Value::Array(vec![Value::Bool(true), Value::Null]))
        );
        assert_eq!(v.get("nope"), None);
        assert_eq!(Value::Int(1).get("a"), None);
    }

    #[test]
    fn what_is_not_json_is_refused_with_a_position() {
        for text in [
            "",
            "   ",
            "nul",
            "tru",
            "falsy",
            "nulll",
            "01",
            "00",
            "-01",
            "1.",
            ".5",
            "-.5",
            "+1",
            "1e",
            "1e+",
            "-",
            "--1",
            "0x10",
            "NaN",
            "Infinity",
            "-Infinity",
            "[1,]",
            "[,1]",
            "[1 2]",
            "[1",
            "[",
            "]",
            "{\"a\":1,}",
            "{,\"a\":1}",
            "{a:1}",
            "{'a':1}",
            "{\"a\" 1}",
            "{\"a\":}",
            "{\"a\"}",
            "{1:2}",
            "\"abc",
            "\"a\nb\"",
            "\"a\tb\"",
            "\"\\x\"",
            "\"\\u12\"",
            "\"\\u12G4\"",
            "\"\\",
            "\"\\ud800\"",
            "\"\\udc00\"",
            "\"\\ud800\\u0041\"",
            "\"\\ud800x\"",
            "[] []",
            "1 2",
            "{} x",
            "\u{FEFF}1",
            "// c\n1",
            "[1] // c",
        ] {
            let e = err(text);
            assert!(e.offset <= text.len(), "{text:?}: offset {} past the end", e.offset);
            assert!(!e.message.is_empty());
        }
    }

    #[test]
    fn every_control_character_in_a_string_is_refused_and_a_space_is_not() {
        for byte in 0u8..0x20 {
            let text = format!("\"a{}b\"", char::from(byte));
            assert!(parse(&text).is_err(), "byte {byte:#04x} was accepted raw in a string");
        }
        assert_eq!(parse("\"a b\"").unwrap(), Value::String("a b".to_string()));
        assert_eq!(
            parse("\"\u{7f}\"").unwrap(),
            Value::String("\u{7f}".to_string()),
            "DEL is not a control character of JSON"
        );
    }

    #[test]
    fn errors_point_at_the_problem() {
        assert_eq!(err("[1,]").offset, 3);
        assert_eq!(err("[1 2]").offset, 3);
        assert_eq!(err("{\"a\":1,}").offset, 7);
        assert_eq!(err("[01]").offset, 2);
        assert_eq!(err("1 2").offset, 2);
        assert_eq!(err("\"ab").offset, 3);
        assert_eq!(err("tru").offset, 0);
        assert_eq!(err("[true, nul]").offset, 7);
        assert!(err("[01]").message.contains("leading zero"));
        assert!(err("1.").message.contains("decimal point"));
        assert!(err("1e").message.contains("exponent"));
        assert!(err("\"\\ud800\"").message.contains("high surrogate"));
        assert!(err("\"\\udc00\"").message.contains("low surrogate"));
        assert!(err("\"a\nb\"").message.contains("control character"));
        assert_eq!(err("").message, "the text is empty, a value was expected");
        assert!(err("1e999").message.contains("out of range"));
        assert!(err("-1e999").message.contains("out of range"));
    }

    #[test]
    fn a_key_twice_is_refused_and_says_which() {
        let e = err(r#"{"a":1,"b":2,"a":3}"#);
        assert!(e.message.contains("`a`") && e.message.contains("twice"), "{e}");
        assert_eq!(e.offset, 13);
        // The same key in different objects is fine.
        ok(r#"{"a":{"a":1},"b":{"a":2}}"#);
    }

    #[test]
    fn nesting_is_limited_not_overflowed() {
        let nest = |n: usize| format!("{}{}", "[".repeat(n), "]".repeat(n));
        ok(&nest(MAX_DEPTH));
        let e = err(&nest(MAX_DEPTH + 1));
        assert!(e.message.contains("deeper than 64"), "{e}");
        // Far deeper than any stack would take, and objects count the same way.
        assert!(parse(&nest(100_000)).is_err());
        let objects = format!("{}1{}", "{\"a\":".repeat(MAX_DEPTH + 1), "}".repeat(MAX_DEPTH + 1));
        assert!(parse(&objects).is_err());
        let fits = format!("{}1{}", "{\"a\":".repeat(MAX_DEPTH), "}".repeat(MAX_DEPTH));
        ok(&fits);
    }

    #[test]
    fn writing_is_compact_and_exact() {
        assert_eq!(to_json(&Value::Null), "null");
        assert_eq!(to_json(&Value::Bool(true)), "true");
        assert_eq!(to_json(&Value::Int(-5)), "-5");
        assert_eq!(to_json(&Value::Float(1.0)), "1.0");
        assert_eq!(to_json(&Value::Float(1.5)), "1.5");
        assert_eq!(to_json(&Value::Float(0.0000001)), "0.0000001");
        assert_eq!(to_json(&Value::Float(f64::NAN)), "null");
        assert_eq!(to_json(&Value::Float(f64::INFINITY)), "null");
        assert_eq!(
            to_json(&s("a\"b\\c\n\r\t\u{8}\u{c}\u{1}\u{1f}é")),
            r#""a\"b\\c\n\r\t\b\f\u0001\u001fé""#
        );
        assert_eq!(
            to_json(&Value::Object(vec![
                ("k".into(), Value::Array(vec![Value::Int(1), Value::Null])),
                ("e".into(), Value::Object(vec![]))
            ])),
            r#"{"k":[1,null],"e":{}}"#
        );
        assert_eq!(to_json(&Value::Array(vec![])), "[]");
    }

    #[test]
    fn what_is_written_reads_back_as_the_same_value() {
        for v in [
            Value::Null,
            Value::Int(i64::MIN),
            Value::Int(i64::MAX),
            Value::Float(1.0),
            Value::Float(-2.5e-7),
            Value::Float(1.0e21),
            Value::String((0u8..0x80).map(char::from).collect()),
            Value::String("\u{2028}\u{2029}\u{FFFD}\u{1F980}".to_string()),
            Value::Array(vec![Value::Array(vec![]), Value::Object(vec![])]),
        ] {
            assert_eq!(ok(&to_json(&v)), v, "{v:?}");
        }
    }

    fn random_value(rng: &mut Rng, depth: usize) -> Value {
        let kinds = if depth >= 4 { 6 } else { 8 };
        match rng.below(kinds) {
            0 => Value::Null,
            1 => Value::Bool(rng.below(2) == 0),
            2 => Value::Int(rng.below(2_000_000) as i64 - 1_000_000),
            3 => Value::Float(f64::from(rng.uniform(-1000.0, 1000.0)) + 0.5),
            4 | 5 => {
                let len = rng.below(8);
                Value::String(
                    (0..len)
                        .map(|_| {
                            char::from_u32(
                                [0x41, 0x7a, 0x22, 0x5c, 0x0a, 0x1, 0xe9, 0x20ac, 0x1F980]
                                    [rng.below(9)],
                            )
                            .unwrap()
                        })
                        .collect(),
                )
            }
            6 => Value::Array((0..rng.below(4)).map(|_| random_value(rng, depth + 1)).collect()),
            _ => {
                let mut members: Vec<(String, Value)> = Vec::new();
                for i in 0..rng.below(4) {
                    members.push((format!("k{i}\"\\"), random_value(rng, depth + 1)));
                }
                Value::Object(members)
            }
        }
    }

    #[test]
    fn five_hundred_random_values_round_trip() {
        let mut rng = Rng::seed_from_u64(21);
        for round in 0..500 {
            let v = random_value(&mut rng, 0);
            let text = to_json(&v);
            assert_eq!(ok(&text), v, "round {round}: {text}");
        }
    }

    #[test]
    fn the_accessors_and_type_names() {
        assert_eq!(s("x").as_str(), Some("x"));
        assert_eq!(Value::Int(3).as_str(), None);
        assert_eq!(Value::Int(3).as_i64(), Some(3));
        assert_eq!(Value::Float(3.0).as_i64(), None);
        assert_eq!(Value::Int(3).as_f64(), Some(3.0));
        assert_eq!(Value::Float(2.5).as_f64(), Some(2.5));
        assert_eq!(s("2").as_f64(), None);
        assert_eq!(Value::Bool(true).as_bool(), Some(true));
        assert_eq!(Value::Null.as_bool(), None);
        assert_eq!(Value::Array(vec![Value::Null]).as_array().unwrap().len(), 1);
        assert_eq!(s("x").as_array(), None);
        let names: Vec<&str> = [
            Value::Null,
            Value::Bool(true),
            Value::Int(1),
            Value::Float(1.5),
            s(""),
            Value::Array(vec![]),
            Value::Object(vec![]),
        ]
        .iter()
        .map(Value::type_name)
        .collect();
        assert_eq!(
            names,
            vec!["null", "boolean", "integer", "number", "string", "array", "object"]
        );
    }

    #[test]
    fn an_error_prints_its_message_and_position() {
        assert_eq!(err("[1,]").to_string(), "a value was expected (at byte 3)");
    }
}
