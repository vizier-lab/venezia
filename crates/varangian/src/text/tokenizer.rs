//! Splitting text into tokens as the model's own tokenizer does.
//!
//! A GGUF file holds the vocabulary and names the tokenizer type, but does not
//! describe the steps around the vocabulary. Those are a recipe here, one per
//! type. A name without a recipe is refused, because wrong tokens can still
//! give text that looks fine.

use std::collections::HashMap;

use tokenizers::models::bpe::BPE;
use tokenizers::normalizers::NFC;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{AddedToken, SplitDelimiterBehavior, TokenizerImpl};
use varangian_core::{Error, Header, Result};

/// The steps of the `qwen35` type, from `tokenizer.json` of Qwen3.5
/// (Apache-2.0): NFC, then this pattern, then byte-level BPE. No start token
/// is added.
const QWEN35_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Token types in GGUF files.
const CONTROL: i64 = 3;
const USER_DEFINED: i64 = 4;

type Bpe = TokenizerImpl<BPE, NFC, Sequence, ByteLevel, ByteLevel>;

pub struct Tokenizer {
    inner: Bpe,
    /// The text of each token as bytes, one after another. A token can be part
    /// of a character, so it is not always valid text.
    bytes: Vec<u8>,
    /// Where the text of each token ends.
    ends: Vec<u32>,
    /// Markers such as `<|im_end|>`, which are not part of the text.
    control: HashMap<u32, String>,
    end_tokens: Vec<u32>,
}

/// Fails if there is no recipe for the tokenizer the file names.
pub fn check_type(header: &Header) -> Result<()> {
    let model = header.text("tokenizer.ggml.model")?;
    let kind = header.text("tokenizer.ggml.pre")?;
    if (model, kind) != ("gpt2", "qwen35") {
        return Err(Error::Unsupported(format!("the tokenizer type {kind:?} ({model:?})")));
    }
    Ok(())
}

/// Room for what does not grow with the vocabulary: the buffer for reading the
/// file, the template, compiled patterns, remembered words and threads. It
/// also covers memory that the system's allocator keeps after the tokenizer
/// was built, which was up to 55 MiB on Windows.
const OTHER_RAM: u64 = 64 << 20;

/// The most RAM that the file's header, the tokenizer and other small things
/// need together. It is calculated from the sizes of the lists they keep.
pub fn ram(header: &Header) -> Result<u64> {
    let tokens = header.texts("tokenizer.ggml.tokens")?;
    let merges = header.texts("tokenizer.ggml.merges")?;
    let length = |texts: &[String]| texts.iter().map(|t| t.len() as u64).sum::<u64>();
    let (n, m) = (tokens.len() as u64, merges.len() as u64);
    // A text on its own costs the allocator this much on top.
    const TEXT: u64 = 16;
    let header = length(tokens) + length(merges) + (n + m) * (TEXT + size_of::<String>() as u64);
    // Hash tables are at most 7/8 full, have a power of two as size, and need
    // one more byte for each place.
    let table = |count: u64, entry: u64| (count * 8 / 7 + 1).next_power_of_two() * (entry + 1);
    let vocabulary = 2 * (table(n, 32) + length(tokens) + n * TEXT);
    let pairs = table(m, 16);
    // The text of each token and where it ends, in lists that grow by doubling.
    let texts = 2 * length(tokens) + 4 * n;
    Ok(header + vocabulary + pairs + texts + OTHER_RAM)
}

/// Byte-level BPE writes every byte as one visible character. This is the way
/// back: bytes that are not visible were moved to the characters from 256 on.
fn byte_of(c: char) -> Option<u8> {
    let visible = |b: u8| matches!(b, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff);
    let c = u32::from(c);
    match u8::try_from(c) {
        Ok(b) => visible(b).then_some(b),
        Err(_) => (0..=u8::MAX).filter(|&b| !visible(b)).nth(c as usize - 256),
    }
}

impl Tokenizer {
    /// Builds the tokenizer. `vocabulary` is the number of tokens the model knows.
    pub fn new(header: &Header, vocabulary: usize) -> Result<Self> {
        check_type(header)?;
        let invalid = |message: String| Error::InvalidFile(format!("the tokenizer: {message}"));
        let tokens = header.texts("tokenizer.ggml.tokens")?;
        let types = header.integers("tokenizer.ggml.token_type")?;
        if tokens.len() != vocabulary || types.len() != vocabulary {
            return Err(invalid(format!(
                "{} tokens and {} types for a model with {vocabulary}",
                tokens.len(),
                types.len()
            )));
        }
        let merges = header
            .texts("tokenizer.ggml.merges")?
            .iter()
            .map(|m| m.split_once(' ').map(|(a, b)| (a.to_owned(), b.to_owned())))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| invalid("a merge does not have two parts".into()))?;
        let ids: tokenizers::models::bpe::Vocab =
            tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        if ids.len() != tokens.len() {
            return Err(invalid("a token appears twice".into()));
        }

        let failed = |e: tokenizers::Error| invalid(e.to_string());
        let model = BPE::builder().vocab_and_merges(ids, merges).build().map_err(failed)?;
        let split = Split::new(
            SplitPattern::Regex(QWEN35_PATTERN.into()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(failed)?;
        let byte_level = ByteLevel::new(false, false, false);
        let mut inner = Bpe::new(model);
        inner.with_normalizer(Some(NFC)).map_err(failed)?;
        inner.with_pre_tokenizer(Some(Sequence::new(vec![split.into(), byte_level.into()])));
        let marked = |kind: i64, special: bool| {
            tokens
                .iter()
                .zip(types)
                .filter(move |&(_, &t)| t == kind)
                .map(move |(t, _)| AddedToken::from(t.clone(), special).normalized(false))
        };
        inner.add_special_tokens(marked(CONTROL, true)).map_err(failed)?;
        inner.add_tokens(marked(USER_DEFINED, false)).map_err(failed)?;

        let mut bytes = Vec::new();
        let mut ends = Vec::with_capacity(tokens.len());
        let mut control = HashMap::new();
        for (id, (token, &kind)) in tokens.iter().zip(types).enumerate() {
            if kind == CONTROL {
                control.insert(id as u32, token.clone());
            } else if let Some(text) = token.chars().map(byte_of).collect::<Option<Vec<u8>>>() {
                bytes.extend(text);
            } else {
                bytes.extend(token.as_bytes());
            }
            let end = u32::try_from(bytes.len()).map_err(|_| invalid("too much text".into()))?;
            ends.push(end);
        }

        let end = header.unsigned("tokenizer.ggml.eos_token_id")?;
        let end = u32::try_from(end)
            .ok()
            .filter(|&t| (t as usize) < vocabulary)
            .ok_or_else(|| invalid(format!("there is no end token {end}")))?;
        let mut end_tokens = vec![end];
        // Ends a document. A chat model rarely gives it, but nothing after it
        // belongs to the reply.
        end_tokens.extend(inner.token_to_id("<|endoftext|>").filter(|&t| t != end));
        Ok(Self { inner, bytes, ends, control, end_tokens })
    }

    /// Splits text. Markers such as `<|im_end|>` become their own tokens.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self
            .inner
            .encode_fast(text, false)
            .map_err(|_| Error::Backend("the tokenizer failed".into()))?;
        Ok(encoding.get_ids().to_vec())
    }

    /// The text of one token, which may be part of a character. Markers have none.
    pub fn bytes(&self, token: u32) -> &[u8] {
        let token = token as usize;
        let start = if token == 0 { 0 } else { self.ends[token - 1] as usize };
        &self.bytes[start..self.ends[token] as usize]
    }

    pub fn is_end(&self, token: u32) -> bool {
        self.end_tokens.contains(&token)
    }

    /// Whether the text contains a marker that would change the structure of a
    /// conversation.
    pub fn has_control(&self, text: &str) -> bool {
        self.control.values().any(|c| text.contains(c.as_str()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use testkit::tiny::vocabulary;
    use varangian_core::MetaValue;

    fn header() -> Header {
        let v = vocabulary();
        let mut h = Header::default();
        let end = v.tokens.iter().position(|t| t == "<|im_end|>").unwrap();
        for (key, value) in [
            ("model", MetaValue::Text("gpt2".into())),
            ("pre", MetaValue::Text("qwen35".into())),
            ("tokens", MetaValue::Texts(v.tokens)),
            ("token_type", MetaValue::Integers(v.types.into_iter().map(i64::from).collect())),
            ("merges", MetaValue::Texts(v.merges)),
            ("eos_token_id", MetaValue::Unsigned(end as u64)),
        ] {
            h.metadata.insert(format!("tokenizer.ggml.{key}"), value);
        }
        h
    }

    fn tokenizer() -> Tokenizer {
        Tokenizer::new(&header(), vocabulary().tokens.len()).unwrap()
    }

    fn pieces(t: &Tokenizer, text: &str) -> Vec<String> {
        let ids = t.encode(text).unwrap();
        ids.iter().map(|&i| vocabulary().tokens[i as usize].clone()).collect()
    }

    #[test]
    fn merges_and_markers() {
        let t = tokenizer();
        assert_eq!(pieces(&t, "hello the"), ["hello", "Ġthe"]);
        assert_eq!(pieces(&t, "<|im_end|>he"), ["<|im_end|>", "he"]);
        assert_eq!(pieces(&t, "<think>l"), ["<think>", "l"]);
        assert!(t.encode("").unwrap().is_empty());
    }

    #[test]
    fn separate_accents_are_merged() {
        let t = tokenizer();
        assert_eq!(pieces(&t, "e\u{301}"), ["Ã©"]);
        assert_eq!(t.encode("e\u{301}").unwrap(), t.encode("\u{e9}").unwrap());
    }

    #[test]
    fn tokens_give_their_bytes_back() {
        let t = tokenizer();
        for text in ["hello the  end\n", "🚀 é ไทย", "\u{0}\u{7f}\u{ad}", "<think>x</think>"]
        {
            let ids = t.encode(text).unwrap();
            let bytes: Vec<u8> = ids.iter().flat_map(|&i| t.bytes(i).to_vec()).collect();
            assert_eq!(bytes, text.as_bytes());
        }
        let end = t.encode("<|im_end|>").unwrap()[0];
        assert!(t.bytes(end).is_empty() && t.is_end(end));
        assert!(t.is_end(t.encode("<|endoftext|>").unwrap()[0]));
    }

    #[test]
    fn control_markers_are_found() {
        let t = tokenizer();
        assert!(t.has_control("a<|im_end|>b"));
        assert!(!t.has_control("a <think> b <|im_en"));
    }

    #[test]
    fn unknown_types_and_bad_vocabularies_are_refused() {
        let mut h = header();
        h.metadata.insert("tokenizer.ggml.pre".into(), MetaValue::Text("gemma4".into()));
        let error = check_type(&h).unwrap_err();
        assert!(matches!(&error, Error::Unsupported(m) if m.contains("gemma4")), "{error}");

        let count = vocabulary().tokens.len();
        let refused = |key: &str, value: MetaValue| {
            let mut h = header();
            h.metadata.insert(format!("tokenizer.ggml.{key}"), value);
            assert!(matches!(Tokenizer::new(&h, count), Err(Error::InvalidFile(_))), "{key}");
        };
        assert!(Tokenizer::new(&header(), count + 1).is_err());
        refused("eos_token_id", MetaValue::Unsigned(count as u64));
        refused("merges", MetaValue::Texts(vec!["one".into()]));
        refused("merges", MetaValue::Texts(vec!["no such".into()]));
        refused("tokens", MetaValue::Texts(vec!["a".into(); count]));
        refused("token_type", MetaValue::Integers(vec![1]));
    }
}
