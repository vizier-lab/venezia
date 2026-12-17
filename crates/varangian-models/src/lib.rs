//! Model families supported by Varangian.
//!
//! A family turns the header of a model file into a calculation that any
//! backend can run. To add one, implement [`ModelFamily`] and list it in
//! [`FAMILIES`].
#![forbid(unsafe_code)]

mod qwen35;

use varangian_core::{Error, Graph, Header, Result};

/// What a family makes of a model file.
#[derive(Debug)]
pub struct Description {
    /// The calculation. Its weights are named as in the file.
    pub graph: Graph,
    /// The longest context the model was made for.
    pub context_length: usize,
}

/// One model family.
pub trait ModelFamily: Sync {
    /// Its name in `general.architecture`.
    fn name(&self) -> &'static str;

    /// Checks the settings and tensors, and builds the calculation.
    fn describe(&self, header: &Header) -> Result<Description>;
}

/// Every supported family.
pub static FAMILIES: &[&dyn ModelFamily] = &[&qwen35::Qwen35];

/// Finds the family that a file names, and describes the model.
pub fn describe(header: &Header) -> Result<Description> {
    let name = header.text("general.architecture")?;
    let family = FAMILIES
        .iter()
        .find(|f| f.name() == name)
        .ok_or_else(|| Error::Unsupported(format!("the model family {name:?}")))?;
    family.describe(header)
}

#[cfg(test)]
mod tests {
    use super::*;
    use varangian_core::MetaValue;

    #[test]
    fn unknown_families_are_named() {
        let mut header = Header::default();
        assert!(matches!(describe(&header), Err(Error::InvalidFile(_))));
        header.metadata.insert("general.architecture".into(), MetaValue::Text("other".into()));
        let error = describe(&header).unwrap_err();
        assert!(matches!(&error, Error::Unsupported(m) if m.contains("other")), "{error}");
    }
}
