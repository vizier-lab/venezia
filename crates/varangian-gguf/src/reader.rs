//! Reading and checking the header.
//!
//! The format is described in `docs/gguf.md` of ggml.

use std::collections::{BTreeMap, HashSet};
use std::io::Read;

use varangian_core::{DType, Error, Header, MetaValue, Result, TensorInfo, align_up};

const MAGIC: &[u8; 4] = b"GGUF";
const VERSION: u32 = 3;
const DEFAULT_ALIGNMENT: u64 = 32;
/// Real headers take about 11 MB. The limit keeps a hostile file from filling
/// the memory with settings.
const MAX_HEADER: u64 = 256 << 20;
const MAX_DIMENSIONS: u32 = 4;
/// Lists inside lists. Real files have none.
const MAX_DEPTH: u32 = 4;

fn invalid<T>(message: impl Into<String>) -> Result<T> {
    Err(Error::InvalidFile(message.into()))
}

/// Reads numbers and text, and never past `left`.
struct Reader<R> {
    inner: R,
    position: u64,
    left: u64,
}

impl<R: Read> Reader<R> {
    fn fill(&mut self, out: &mut [u8]) -> Result<()> {
        self.take(out.len() as u64, 1)?;
        self.inner.read_exact(out)?;
        Ok(())
    }

    /// Counts `count` items of at least `size` bytes as read.
    fn take(&mut self, count: u64, size: u64) -> Result<u64> {
        let bytes = self.fits(count, size)?;
        self.left -= bytes;
        self.position += bytes;
        Ok(bytes)
    }

    /// Fails if `count` items of at least `size` bytes cannot follow. Called
    /// before allocating for a count from the file.
    fn fits(&self, count: u64, size: u64) -> Result<u64> {
        match count.checked_mul(size) {
            Some(bytes) if bytes <= self.left => Ok(bytes),
            _ => invalid(format!(
                "at byte {}: {count} items do not fit in the rest of the header",
                self.position
            )),
        }
    }

    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut b = [0; N];
        self.fill(&mut b)?;
        Ok(b)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }

    fn text(&mut self) -> Result<String> {
        let at = self.position;
        let len = self.u64()?;
        self.fits(len, 1)?;
        let mut b = vec![0; len as usize];
        self.fill(&mut b)?;
        String::from_utf8(b).or_else(|_| invalid(format!("at byte {at}: text is not valid UTF-8")))
    }

    fn value(&mut self, kind: u32, depth: u32) -> Result<MetaValue> {
        Ok(match kind {
            0 => MetaValue::Unsigned(self.bytes::<1>()?[0].into()),
            1 => MetaValue::Signed((self.bytes::<1>()?[0] as i8).into()),
            2 => MetaValue::Unsigned(u16::from_le_bytes(self.bytes()?).into()),
            3 => MetaValue::Signed(i16::from_le_bytes(self.bytes()?).into()),
            4 => MetaValue::Unsigned(self.u32()?.into()),
            5 => MetaValue::Signed(i32::from_le_bytes(self.bytes()?).into()),
            6 => MetaValue::Float(f32::from_le_bytes(self.bytes()?).into()),
            7 => match self.bytes::<1>()?[0] {
                0 => MetaValue::Bool(false),
                1 => MetaValue::Bool(true),
                b => {
                    return invalid(format!("at byte {}: {b} is not a truth value", self.position));
                }
            },
            8 => MetaValue::Text(self.text()?),
            9 => self.list(depth)?,
            10 => MetaValue::Unsigned(self.u64()?),
            11 => MetaValue::Signed(i64::from_le_bytes(self.bytes()?)),
            12 => MetaValue::Float(f64::from_le_bytes(self.bytes()?)),
            _ => return invalid(format!("at byte {}: unknown value type {kind}", self.position)),
        })
    }

    fn list(&mut self, depth: u32) -> Result<MetaValue> {
        if depth == MAX_DEPTH {
            return invalid(format!("at byte {}: lists are nested too deeply", self.position));
        }
        let kind = self.u32()?;
        let count = self.u64()?;
        let smallest = match kind {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            8 | 10..=12 => 8,
            9 => 12,
            _ => return invalid(format!("at byte {}: unknown value type {kind}", self.position)),
        };
        self.fits(count, smallest)?;
        // Lists grow as items arrive, so the count alone never allocates.
        Ok(match kind {
            0..=5 | 10 | 11 => {
                let mut list = Vec::new();
                for _ in 0..count {
                    list.push(match self.value(kind, depth + 1)? {
                        MetaValue::Signed(n) => n,
                        MetaValue::Unsigned(n) => i64::try_from(n).or_else(|_| {
                            invalid(format!("at byte {}: {n} is too large", self.position))
                        })?,
                        _ => return invalid("a list mixes types"),
                    });
                }
                MetaValue::Integers(list)
            }
            8 => {
                let mut list = Vec::new();
                for _ in 0..count {
                    list.push(self.text()?);
                }
                MetaValue::Texts(list)
            }
            _ => {
                let mut list = Vec::new();
                for _ in 0..count {
                    list.push(self.value(kind, depth + 1)?);
                }
                MetaValue::List(list)
            }
        })
    }

    fn tensor(&mut self) -> Result<TensorInfo> {
        let name = self.text()?;
        let dimensions = self.u32()?;
        if dimensions > MAX_DIMENSIONS {
            return invalid(format!("tensor {name:?} has {dimensions} dimensions"));
        }
        let mut shape = Vec::new();
        for _ in 0..dimensions {
            match self.u64()? {
                0 => return invalid(format!("tensor {name:?} has an empty dimension")),
                n => shape.push(n),
            }
        }
        let dtype = match self.u32()? {
            0 => DType::F32,
            8 => DType::Q8_0,
            12 => DType::Q4K,
            13 => DType::Q5K,
            14 => DType::Q6K,
            n => {
                return Err(Error::Unsupported(format!(
                    "tensor {name:?} has type {}",
                    type_name(n)
                )));
            }
        };
        let offset = self.u64()?;
        let bytes =
            dtype.tensor_bytes(&shape).or_else(|e| invalid(format!("tensor {name:?}: {e}")))?;
        Ok(TensorInfo { name, shape, dtype, offset, bytes })
    }
}

/// Names of common types that are not supported, for a helpful error.
fn type_name(n: u32) -> String {
    let known = match n {
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        22 => "IQ3_S",
        23 => "IQ4_NL",
        24 => "IQ4_XS",
        30 => "BF16",
        _ => return format!("number {n}"),
    };
    known.into()
}

/// Reads the header of a file that is `file_len` bytes long.
pub fn read_header(inner: impl Read, file_len: u64) -> Result<Header> {
    let mut r = Reader { inner, position: 0, left: file_len.min(MAX_HEADER) };
    if file_len < 24 || &r.bytes::<4>()? != MAGIC {
        return invalid("this is not a GGUF file");
    }
    match r.u32()? {
        VERSION => {}
        v if v.swap_bytes() == VERSION => {
            return Err(Error::Unsupported("GGUF files with big-endian numbers".into()));
        }
        v => return Err(Error::Unsupported(format!("GGUF version {v}"))),
    }
    let tensor_count = r.u64()?;
    let setting_count = r.u64()?;
    // The smallest setting: an empty name, a type and one byte.
    r.fits(setting_count, 13)?;
    r.fits(tensor_count, 24)?;

    let mut metadata = BTreeMap::new();
    for _ in 0..setting_count {
        let key = r.text()?;
        let kind = r.u32()?;
        let value = r.value(kind, 0)?;
        if metadata.contains_key(&key) {
            return invalid(format!("the setting {key:?} appears twice"));
        }
        metadata.insert(key, value);
    }
    let mut header = Header { metadata, tensors: Vec::new() };
    let mut names = HashSet::new();
    for _ in 0..tensor_count {
        let tensor = r.tensor()?;
        if !names.insert(tensor.name.clone()) {
            return invalid(format!("tensor {:?} appears twice", tensor.name));
        }
        header.tensors.push(tensor);
    }

    let alignment = if header.has("general.alignment") {
        header.unsigned("general.alignment")?
    } else {
        DEFAULT_ALIGNMENT
    };
    if !alignment.is_power_of_two() || alignment > MAX_HEADER {
        return invalid(format!("{alignment} is not a valid alignment"));
    }
    place_tensors(&mut header.tensors, align_up(r.position, alignment), alignment, file_len)?;
    Ok(header)
}

/// Turns offsets into positions in the file, and checks that every tensor lies
/// inside the file and that none overlap.
fn place_tensors(
    tensors: &mut [TensorInfo],
    start: u64,
    alignment: u64,
    file_len: u64,
) -> Result<()> {
    for t in tensors.iter_mut() {
        if !t.offset.is_multiple_of(alignment) {
            return invalid(format!("tensor {:?} is not aligned", t.name));
        }
        let end = start.checked_add(t.offset).and_then(|at| at.checked_add(t.bytes));
        if end.is_none_or(|end| end > file_len) {
            return invalid(format!("tensor {:?} reaches past the end of the file", t.name));
        }
        t.offset += start;
    }
    let mut order: Vec<&TensorInfo> = tensors.iter().collect();
    order.sort_by_key(|t| t.offset);
    for pair in order.windows(2) {
        if pair[0].offset + pair[0].bytes > pair[1].offset {
            return invalid(format!("tensors {:?} and {:?} overlap", pair[0].name, pair[1].name));
        }
    }
    Ok(())
}
