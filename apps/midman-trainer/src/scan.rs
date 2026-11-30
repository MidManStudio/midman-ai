// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-trainer.md, section "scan.rs"
// ============================================================================
//! Follows the braces of Rust text as it is written, to find where a function ends.
//!
//! Braces inside strings, character literals and comments do not count. The scanner is fed the
//! pieces the model writes, in any split, and says at which byte of a piece the outermost
//! brace closes. It is a scanner and not a parser: raw strings with quotes inside (`r#"a"b"#`)
//! and other rare forms are not followed, and `rustc` has the last word on whether the text
//! is Rust.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Code,
    /// A `/` was seen: a second `/` or a `*` starts a comment.
    Slash,
    Line,
    /// Inside a block comment, nested this deep.
    Block(u32),
    /// A `*` was seen inside a block comment: a `/` closes one level.
    BlockStar(u32),
    /// A `/` was seen inside a block comment: a `*` opens one more level.
    BlockSlash(u32),
    Str,
    StrEscape,
    /// A `'` was seen: a character literal or a lifetime follows.
    Quote,
    /// A `'` and one character: a closing `'` makes it a character literal, anything else
    /// makes it a lifetime and the character is read again as code.
    QuoteOne,
    /// A `'\` was seen: the next character is the escaped one, whatever it is.
    QuoteEscape,
    /// Inside an escape such as `'\u{7D}'`, up to the closing `'`.
    QuoteEscapeBody,
}

/// The braces of a text, counted as it comes.
#[derive(Debug, Clone)]
pub struct Scanner {
    depth: i64,
    state: State,
    closed: bool,
}

impl Scanner {
    /// A scanner with `depth` braces already open (1 after a signature that ends in `{`).
    pub fn new(depth: i64) -> Scanner {
        Scanner { depth, state: State::Code, closed: depth <= 0 }
    }

    /// Whether the outermost brace has closed.
    pub fn closed(&self) -> bool {
        self.closed
    }

    /// The number of braces open now.
    pub fn depth(&self) -> i64 {
        self.depth
    }

    /// Reads a piece of text. Returns the offset in `piece` just after the brace that closed the
    /// outermost one, the first time that happens, and `None` otherwise (also for every piece
    /// after it).
    pub fn feed(&mut self, piece: &str) -> Option<usize> {
        for (at, c) in piece.char_indices() {
            if self.closed {
                return None;
            }
            if self.step(c) {
                return Some(at + c.len_utf8());
            }
        }
        None
    }

    /// Reads one character; true if it closed the outermost brace.
    fn step(&mut self, c: char) -> bool {
        loop {
            match self.state {
                State::Code => {
                    match c {
                        '/' => self.state = State::Slash,
                        '"' => self.state = State::Str,
                        '\'' => self.state = State::Quote,
                        '{' => self.depth += 1,
                        '}' => {
                            self.depth -= 1;
                            if self.depth <= 0 {
                                self.closed = true;
                                return true;
                            }
                        }
                        _ => {}
                    }
                    return false;
                }
                State::Slash => match c {
                    '/' => self.state = State::Line,
                    '*' => self.state = State::Block(1),
                    _ => {
                        self.state = State::Code;
                        continue;
                    }
                },
                State::Line => {
                    if c == '\n' {
                        self.state = State::Code;
                    }
                }
                State::Block(d) => match c {
                    '*' => self.state = State::BlockStar(d),
                    '/' => self.state = State::BlockSlash(d),
                    _ => {}
                },
                State::BlockStar(d) => {
                    self.state = match c {
                        '/' if d == 1 => State::Code,
                        '/' => State::Block(d - 1),
                        '*' => State::BlockStar(d),
                        _ => State::Block(d),
                    }
                }
                State::BlockSlash(d) => {
                    self.state = match c {
                        '*' => State::Block(d + 1),
                        '/' => State::BlockSlash(d),
                        _ => State::Block(d),
                    }
                }
                State::Str => match c {
                    '\\' => self.state = State::StrEscape,
                    '"' => self.state = State::Code,
                    _ => {}
                },
                State::StrEscape => self.state = State::Str,
                State::Quote => {
                    self.state = match c {
                        '\\' => State::QuoteEscape,
                        '\'' => State::Code,
                        _ => State::QuoteOne,
                    }
                }
                State::QuoteOne => {
                    self.state = State::Code;
                    if c != '\'' {
                        continue;
                    }
                }
                State::QuoteEscape => self.state = State::QuoteEscapeBody,
                State::QuoteEscapeBody => {
                    if c == '\'' {
                        self.state = State::Code;
                    }
                }
            }
            return false;
        }
    }
}

/// The text up to and including the brace that closes the outermost one, if it closes, for a
/// text that starts with `depth` braces open.
pub fn close_of(text: &str, depth: i64) -> Option<usize> {
    Scanner::new(depth).feed(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn end(text: &str) -> Option<usize> {
        close_of(text, 1)
    }

    #[test]
    fn a_simple_body_ends_at_its_closing_brace() {
        let text = "a + b\n}\nfn other() {}";
        assert_eq!(end(text), Some(7));
        assert_eq!(&text[..7], "a + b\n}");
    }

    #[test]
    fn nested_braces_have_to_close_first() {
        let text = "if x { y } else { z }\n}\nrest";
        assert_eq!(end(text), Some(text.find("\n}").unwrap() + 2));
        assert_eq!(end("{ { } }"), None);
        assert_eq!(end("{ { } } }"), Some(9));
    }

    #[test]
    fn braces_in_strings_do_not_count() {
        assert_eq!(end("let s = \"}\";\n}"), Some(14));
        assert_eq!(end("let s = \"\\\"}\";\n}"), Some(16));
        assert_eq!(end("let s = \"{\";\n}"), Some(14));
        assert_eq!(end("println!(\"{}\", x);\n}"), Some(20));
    }

    #[test]
    fn braces_in_characters_do_not_count_and_lifetimes_are_not_characters() {
        assert_eq!(end("let c = '}';\n}"), Some(14));
        assert_eq!(end("let c = '{';\n}"), Some(14));
        assert_eq!(end("let c = '\\'';\n}"), Some(15));
        assert_eq!(end("let c = '\\u{7D}';\n}"), Some(19));
        assert_eq!(end("let c = '\"';\n}"), Some(14));
        // A lifetime opens no literal: the brace after it counts.
        assert_eq!(end("let r: &'a str = x; }"), Some(21));
        assert_eq!(end("fn f<'a>(x: &'a str) { x } }"), Some(28));
        assert_eq!(end("let r: &'static str = \"}\"; }"), Some(28));
        // An escaped quote ends where the second quote is: the brace after it counts.
        assert_eq!(end("let c = '\\''{ x } }"), Some(19));
        // The character after a lifetime is read as code: here it opens a brace.
        assert_eq!(end("let g = 'a{ x } }"), Some(17));
        assert_eq!(end("let g = 'a} "), Some(11));
    }

    #[test]
    fn braces_in_comments_do_not_count() {
        assert_eq!(end("// }\n}"), Some(6));
        assert_eq!(end("/* } */ }"), Some(9));
        assert_eq!(end("/* /* } */ } */ }"), Some(17));
        assert_eq!(end("/** } **/ }"), Some(11));
        assert_eq!(end("let x = 4 / 2; }"), Some(16));
        assert_eq!(end("/* a */ /* b */ }"), Some(17));
    }

    #[test]
    fn a_text_that_never_closes_gives_none_and_keeps_its_depth() {
        let mut scanner = Scanner::new(1);
        assert_eq!(scanner.feed("if a {"), None);
        assert_eq!(scanner.depth(), 2);
        assert!(!scanner.closed());
        assert_eq!(scanner.feed("} }"), Some(3));
        assert!(scanner.closed());
        assert_eq!(scanner.depth(), 0);
    }

    #[test]
    fn nothing_is_reported_after_the_close() {
        let mut scanner = Scanner::new(1);
        assert_eq!(scanner.feed("}"), Some(1));
        assert_eq!(scanner.feed("}"), None);
        assert_eq!(scanner.feed("{ }"), None);
        assert_eq!(scanner.depth(), 0);
    }

    #[test]
    fn a_scanner_that_starts_closed_stays_closed() {
        let mut scanner = Scanner::new(0);
        assert!(scanner.closed());
        assert_eq!(scanner.feed("}"), None);
    }

    #[test]
    fn the_split_of_the_pieces_does_not_change_where_it_closes() {
        let text = "let s = \"a}b\\\"}\"; // }\nlet c = '\\u{7D}'; let q = '\\''; let l: &'a str = x;\n/* /* } */ } */ if z { ä } }\nafter";
        let whole = end(text).unwrap();
        assert_eq!(&text[whole - 1..whole], "}");
        let cuts: Vec<usize> = text.char_indices().map(|(i, _)| i).chain([text.len()]).collect();
        for &first in &cuts {
            for &second in &cuts {
                if second < first {
                    continue;
                }
                let mut scanner = Scanner::new(1);
                let mut found = None;
                let mut offset = 0;
                for piece in [&text[..first], &text[first..second], &text[second..]] {
                    if let Some(at) = scanner.feed(piece) {
                        found = Some(offset + at);
                    }
                    offset += piece.len();
                }
                assert_eq!(found, Some(whole), "cuts {first} and {second}");
            }
        }
    }
}
