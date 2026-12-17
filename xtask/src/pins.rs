//! The pinned files and their checksums.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::Result;

#[derive(Deserialize)]
struct Pins {
    file: Vec<Pin>,
}

#[derive(Deserialize)]
pub struct Pin {
    pub name: String,
    pub url: String,
    pub size: u64,
    pub sha256: String,
}

pub fn all() -> Result<Vec<Pin>> {
    Ok(toml::from_str::<Pins>(include_str!("../pins.toml"))?.file)
}

pub fn sha256(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; 1 << 20];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
    }
    Ok(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

impl Pin {
    pub fn path(&self, data: &Path) -> PathBuf {
        data.join(&self.name)
    }

    /// Size first, because hashing gigabytes takes a while.
    pub fn check(&self, path: &Path) -> Result {
        let size = path.metadata()?.len();
        if size != self.size {
            return Err(format!("{}: {size} bytes, expected {}", path.display(), self.size).into());
        }
        let found = sha256(path)?;
        if found != self.sha256 {
            return Err(
                format!("{}: SHA-256 {found}, expected {}", path.display(), self.sha256).into()
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pins_are_complete() {
        let pins = all().unwrap();
        assert_eq!(pins.len(), 3);
        for pin in pins {
            assert_eq!(pin.sha256.len(), 64, "{}", pin.name);
            assert!(pin.url.starts_with("https://huggingface.co/"));
        }
    }

    #[test]
    fn a_changed_file_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f");
        std::fs::write(&path, b"abc").unwrap();
        let mut pin = Pin {
            name: "f".into(),
            url: String::new(),
            size: 3,
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad".into(),
        };
        pin.check(&path).unwrap();
        std::fs::write(&path, b"abd").unwrap();
        assert!(pin.check(&path).unwrap_err().to_string().contains("SHA-256"));
        pin.size = 4;
        assert!(pin.check(&path).unwrap_err().to_string().contains("3 bytes"));
    }
}
