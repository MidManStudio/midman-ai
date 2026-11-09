// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-inference.md, section "utf8.rs"
// ============================================================================
//! Turning a stream of bytes into text as complete characters arrive.

/// Collects the bytes of generated tokens and hands out text as soon as it is whole.
///
/// A byte-level vocabulary can split one character over several tokens, so decoding a token
/// at a time would print broken characters. [`Utf8Stream::push`] holds back an incomplete
/// tail until the next bytes finish it.
#[derive(Debug, Default, Clone)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    /// An empty stream.
    pub fn new() -> Utf8Stream {
        Utf8Stream::default()
    }

    /// Adds bytes and returns the text that is now complete (possibly empty). Bytes that can
    /// never be part of a character become U+FFFD, one for each bad sequence.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        let mut start = 0;
        loop {
            match std::str::from_utf8(&self.pending[start..]) {
                Ok(text) => {
                    out.push_str(text);
                    start = self.pending.len();
                    break;
                }
                Err(error) => {
                    let valid = start + error.valid_up_to();
                    // The prefix was just checked by `from_utf8`.
                    out.push_str(&String::from_utf8_lossy(&self.pending[start..valid]));
                    match error.error_len() {
                        // The bytes end in the middle of a character: wait for the rest.
                        None => {
                            start = valid;
                            break;
                        }
                        Some(bad) => {
                            out.push('\u{FFFD}');
                            start = valid + bad;
                        }
                    }
                }
            }
        }
        self.pending.drain(..start);
        out
    }

    /// Ends the stream: an incomplete character left over becomes one U+FFFD. The stream is
    /// empty afterwards.
    pub fn finish(&mut self) -> String {
        let rest = std::mem::take(&mut self.pending);
        if rest.is_empty() {
            String::new()
        } else {
            "\u{FFFD}".to_string()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_characters_pass_straight_through() {
        let mut s = Utf8Stream::new();
        assert_eq!(s.push("héllo".as_bytes()), "héllo");
        assert_eq!(s.push(b""), "");
        assert_eq!(s.finish(), "");
    }

    #[test]
    fn a_character_split_over_pushes_is_held_back_until_it_is_whole() {
        let bytes = "a€b".as_bytes(); // the euro sign is three bytes
        assert_eq!(bytes.len(), 5);
        let mut s = Utf8Stream::new();
        assert_eq!(s.push(&bytes[..1]), "a");
        assert_eq!(s.push(&bytes[1..2]), "");
        assert_eq!(s.push(&bytes[2..3]), "");
        assert_eq!(s.push(&bytes[3..5]), "€b");
        assert_eq!(s.finish(), "");
    }

    #[test]
    fn four_byte_characters_and_every_split_point() {
        let text = "x\u{1F980}y"; // a crab, four bytes
        let bytes = text.as_bytes();
        for cut in 0..=bytes.len() {
            let mut s = Utf8Stream::new();
            let mut got = s.push(&bytes[..cut]);
            got.push_str(&s.push(&bytes[cut..]));
            got.push_str(&s.finish());
            assert_eq!(got, text, "cut at {cut}");
        }
    }

    #[test]
    fn a_bad_byte_becomes_one_replacement_and_the_rest_goes_on() {
        let mut s = Utf8Stream::new();
        assert_eq!(s.push(&[b'a', 0xFF, b'b']), "a\u{FFFD}b");
        // A continuation byte with no start byte is bad too.
        assert_eq!(s.push(&[0x80, b'c']), "\u{FFFD}c");
        // A start byte followed by a non-continuation: the start byte is the bad sequence.
        assert_eq!(s.push(&[0xE2, b'd']), "\u{FFFD}d");
        assert_eq!(s.finish(), "");
    }

    #[test]
    fn a_bad_sequence_of_several_bytes_is_one_replacement() {
        // Two bytes of a three-byte character, then a letter: one bad sequence of two bytes.
        let mut s = Utf8Stream::new();
        assert_eq!(s.push(&[0xE2, 0x82, b'x']), "\u{FFFD}x");
        // Three bytes of a four-byte character, then a letter: one bad sequence of three.
        assert_eq!(s.push(&[0xF0, 0x9F, 0xA6, b'y']), "\u{FFFD}y");
        assert_eq!(s.finish(), "");
    }

    #[test]
    fn an_incomplete_character_at_the_end_is_one_replacement() {
        let mut s = Utf8Stream::new();
        assert_eq!(s.push(&"€".as_bytes()[..2]), "");
        assert_eq!(s.finish(), "\u{FFFD}");
        assert_eq!(s.finish(), ""); // and the stream is empty afterwards
        assert_eq!(s.push(b"ok"), "ok");
    }
}
