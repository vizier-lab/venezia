//! Tensor types found in the supported model files.

use std::fmt;

use crate::{Error, Result};

/// How the numbers of a weight are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DType {
    /// 32-bit floats.
    F32,
    /// 4-bit values in blocks of 256, with a scale and offset per 32.
    Q4K,
    /// 5-bit values in blocks of 256, with a scale and offset per 32.
    Q5K,
    /// 6-bit values in blocks of 256, with a scale per 16.
    Q6K,
    /// 8-bit values in blocks of 32, with one scale.
    Q8_0,
}

impl DType {
    /// Every supported type.
    pub const ALL: [DType; 5] = [DType::F32, DType::Q4K, DType::Q5K, DType::Q6K, DType::Q8_0];

    /// Numbers in one block.
    pub const fn block_len(self) -> usize {
        match self {
            DType::F32 => 1,
            DType::Q8_0 => 32,
            DType::Q4K | DType::Q5K | DType::Q6K => 256,
        }
    }

    /// Bytes in one block.
    pub const fn block_bytes(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::Q8_0 => 34,
            DType::Q4K => 144,
            DType::Q5K => 176,
            DType::Q6K => 210,
        }
    }

    /// Bytes for `len` numbers. Fails for a partial block or on overflow.
    pub fn bytes(self, len: u64) -> Result<u64> {
        let block = self.block_len() as u64;
        if !len.is_multiple_of(block) {
            return Err(Error::InvalidFile(format!(
                "{len} numbers do not fill whole {self} blocks of {block}"
            )));
        }
        (len / block)
            .checked_mul(self.block_bytes() as u64)
            .ok_or_else(|| Error::InvalidFile(format!("{len} numbers of type {self} are too many")))
    }

    /// Bytes for a tensor whose rows are `shape[0]` numbers long. Each row
    /// consists of whole blocks.
    pub fn tensor_bytes(self, shape: &[u64]) -> Result<u64> {
        let row = self.bytes(shape.first().copied().unwrap_or(1))?;
        shape.iter().skip(1).try_fold(row, |bytes, &n| {
            bytes.checked_mul(n).ok_or_else(|| {
                Error::InvalidFile(format!("a tensor of shape {shape:?} is too large"))
            })
        })
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            DType::F32 => "F32",
            DType::Q4K => "Q4_K",
            DType::Q5K => "Q5_K",
            DType::Q6K => "Q6_K",
            DType::Q8_0 => "Q8_0",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes() {
        assert_eq!(DType::F32.bytes(3).unwrap(), 12);
        assert_eq!(DType::Q8_0.bytes(64).unwrap(), 68);
        assert_eq!(DType::Q4K.bytes(512).unwrap(), 288);
        assert_eq!(DType::Q4K.tensor_bytes(&[4096, 12288]).unwrap(), 28_311_552);
        assert_eq!(DType::F32.tensor_bytes(&[]).unwrap(), 4);
    }

    #[test]
    fn partial_blocks_are_refused() {
        assert!(DType::Q4K.bytes(255).is_err());
        // The total is a whole number of blocks, but a row is not.
        assert!(DType::Q6K.tensor_bytes(&[128, 2]).is_err());
    }

    #[test]
    fn overflow_is_refused() {
        assert!(DType::F32.bytes(u64::MAX / 2).is_err());
        assert!(DType::F32.tensor_bytes(&[1 << 40, 1 << 40]).is_err());
        assert!(DType::Q8_0.tensor_bytes(&[1 << 40, 1 << 40]).is_err());
    }
}
