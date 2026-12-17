//! Lists or downloads the pinned files.

use std::path::Path;
use std::process::Command;

use crate::{Result, pins};

pub fn run(data: &Path, accept: bool) -> Result {
    let mut missing = 0;
    for pin in pins::all()? {
        let path = pin.path(data);
        if path.exists() {
            pin.check(&path)?;
            println!("ok       {}", pin.name);
            continue;
        }
        if !accept {
            missing += 1;
            println!("missing  {} ({} MB)\n         {}", pin.name, pin.size / 1_000_000, pin.url);
            continue;
        }
        std::fs::create_dir_all(data)?;
        // Only a checked file gets the final name, so a broken download is
        // never mistaken for a complete one. curl continues a partial one.
        let part = path.with_extension("part");
        println!("download {}", pin.name);
        let status = Command::new("curl")
            .args(["--fail", "--location", "--continue-at", "-", "--output"])
            .arg(&part)
            .arg(&pin.url)
            .status()
            .map_err(|e| format!("could not start curl: {e}"))?;
        if !status.success() {
            return Err(format!("curl failed for {}", pin.url).into());
        }
        if let Err(e) = pin.check(&part) {
            std::fs::remove_file(&part)?;
            return Err(e);
        }
        std::fs::rename(&part, &path)?;
        println!("ok       {}", pin.name);
    }
    if missing > 0 {
        println!("\nNothing was downloaded. Add --accept to download to {}", data.display());
    }
    Ok(())
}
