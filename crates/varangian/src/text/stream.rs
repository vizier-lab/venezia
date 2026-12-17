//! Joining the bytes of tokens into complete characters.

/// Holds back an incomplete character until the rest arrives.
#[derive(Debug, Default)]
pub struct CharacterStream {
    pending: Vec<u8>,
}

impl CharacterStream {
    /// Adds bytes and moves every complete character to `out`. Bytes that can
    /// never become a character turn into the replacement character.
    pub fn push(&mut self, bytes: &[u8], out: &mut String) {
        self.pending.extend_from_slice(bytes);
        let mut rest = &self.pending[..];
        loop {
            match std::str::from_utf8(rest) {
                Ok(text) => {
                    out.push_str(text);
                    rest = &[];
                    break;
                }
                Err(e) => {
                    let (valid, after) = rest.split_at(e.valid_up_to());
                    out.push_str(&String::from_utf8_lossy(valid));
                    match e.error_len() {
                        Some(n) => {
                            out.push(char::REPLACEMENT_CHARACTER);
                            rest = &after[n..];
                        }
                        None => {
                            rest = after;
                            break;
                        }
                    }
                }
            }
        }
        let held = self.pending.len() - rest.len();
        self.pending.drain(..held);
    }

    /// Gives up on an incomplete character at the end of the text.
    pub fn finish(&mut self, out: &mut String) {
        if !self.pending.is_empty() {
            self.pending.clear();
            out.push(char::REPLACEMENT_CHARACTER);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(parts: &[&[u8]]) -> Vec<String> {
        let mut stream = CharacterStream::default();
        let mut out: Vec<String> = parts
            .iter()
            .map(|p| {
                let mut s = String::new();
                stream.push(p, &mut s);
                s
            })
            .collect();
        let mut last = String::new();
        stream.finish(&mut last);
        out.push(last);
        out
    }

    #[test]
    fn characters_are_never_split() {
        let rocket = "a🚀b".as_bytes();
        assert_eq!(pieces(&[&rocket[..3], &rocket[3..4], &rocket[4..]]), ["a", "", "🚀b", ""]);
        for cut in 0..rocket.len() {
            assert_eq!(pieces(&[&rocket[..cut], &rocket[cut..]]).concat(), "a🚀b");
        }
    }

    #[test]
    fn broken_bytes_are_replaced() {
        assert_eq!(pieces(&[b"a\xff\xc3(", b"\x80"]), ["a\u{fffd}\u{fffd}(", "\u{fffd}", ""]);
        assert_eq!(pieces(&[b"ok\xf0\x9f"]), ["ok", "\u{fffd}"]);
    }
}
