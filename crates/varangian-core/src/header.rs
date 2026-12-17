//! The checked header of a model file, independent of the file format.

use std::collections::BTreeMap;

use crate::{DType, Error, Result};

/// One typed value from the header.
#[derive(Clone, Debug, PartialEq)]
pub enum MetaValue {
    /// Any unsigned integer.
    Unsigned(u64),
    /// Any signed integer.
    Signed(i64),
    /// Any float.
    Float(f64),
    /// A truth value.
    Bool(bool),
    /// Text.
    Text(String),
    /// A list of text.
    Texts(Vec<String>),
    /// A list of integers.
    Integers(Vec<i64>),
    /// Any other list.
    List(Vec<MetaValue>),
}

/// One tensor in the file.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorInfo {
    /// Its name in the file.
    pub name: String,
    /// Sizes, with the length of a row first.
    pub shape: Vec<u64>,
    /// How its numbers are stored.
    pub dtype: DType,
    /// Where it starts, from the beginning of the file.
    pub offset: u64,
    /// Its size.
    pub bytes: u64,
}

/// Settings and tensor list of a model file.
#[derive(Clone, Debug, Default)]
pub struct Header {
    /// Settings by name.
    pub metadata: BTreeMap<String, MetaValue>,
    /// Every tensor, in file order.
    pub tensors: Vec<TensorInfo>,
}

impl Header {
    fn get<'a, T>(
        &'a self,
        key: &str,
        expected: &str,
        convert: impl FnOnce(&'a MetaValue) -> Option<T>,
    ) -> Result<T> {
        let value = self
            .metadata
            .get(key)
            .ok_or_else(|| Error::InvalidFile(format!("the setting {key} is missing")))?;
        convert(value)
            .ok_or_else(|| Error::InvalidFile(format!("the setting {key} is not {expected}")))
    }

    /// Whether the setting exists.
    pub fn has(&self, key: &str) -> bool {
        self.metadata.contains_key(key)
    }

    /// A required whole number of at least 0.
    pub fn unsigned(&self, key: &str) -> Result<u64> {
        self.get(key, "a whole number", |v| match v {
            MetaValue::Unsigned(n) => Some(*n),
            MetaValue::Signed(n) => u64::try_from(*n).ok(),
            _ => None,
        })
    }

    /// A required number.
    pub fn float(&self, key: &str) -> Result<f64> {
        self.get(key, "a number", |v| match v {
            MetaValue::Float(n) => Some(*n),
            _ => None,
        })
    }

    /// Required text.
    pub fn text(&self, key: &str) -> Result<&str> {
        self.get(key, "text", |v| match v {
            MetaValue::Text(s) => Some(s.as_str()),
            _ => None,
        })
    }

    /// A required list of text.
    pub fn texts(&self, key: &str) -> Result<&[String]> {
        self.get(key, "a list of text", |v| match v {
            MetaValue::Texts(s) => Some(s.as_slice()),
            _ => None,
        })
    }

    /// A required list of integers.
    pub fn integers(&self, key: &str) -> Result<&[i64]> {
        self.get(key, "a list of whole numbers", |v| match v {
            MetaValue::Integers(n) => Some(n.as_slice()),
            _ => None,
        })
    }
}
