//! Writes the tiny models to a folder, for `testkit/reference/operations.py`.

use testkit::tiny::{self, Tiny};

fn main() -> std::io::Result<()> {
    let folder = std::env::args().nth(1).expect("give a folder");
    for kind in Tiny::ALL {
        std::fs::write(format!("{folder}/{kind:?}.gguf").to_lowercase(), tiny::file(kind))?;
    }
    Ok(())
}
