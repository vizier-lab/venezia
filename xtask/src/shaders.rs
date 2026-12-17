//! Compiling the shaders ahead of time, so that users of the library need no
//! shader compiler.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::{Result, pins::sha256, root};

#[derive(Deserialize)]
struct Variants {
    shader: Vec<Shader>,
}

#[derive(Deserialize)]
struct Shader {
    source: String,
    #[serde(default)]
    variants: Vec<String>,
}

/// What the committed files were built from.
#[derive(Default, Deserialize, Serialize, PartialEq)]
struct Record {
    compiler: String,
    /// SHA-256 of every file. Line endings do not count in sources.
    sources: BTreeMap<String, String>,
    compiled: BTreeMap<String, String>,
}

fn folder() -> PathBuf {
    root().join("crates/varangian-vulkan/shaders")
}

/// Name of the compiled file, source, and the variant to define.
fn outputs() -> Result<Vec<(String, String, Option<String>)>> {
    let list: Variants = toml::from_str(&std::fs::read_to_string(folder().join("variants.toml"))?)?;
    let mut all = Vec::new();
    for s in list.shader {
        let stem = s.source.trim_end_matches(".comp");
        if s.variants.is_empty() {
            all.push((format!("{stem}.spv"), s.source.clone(), None));
        }
        for v in &s.variants {
            let name = format!("{stem}_{}.spv", v.to_lowercase());
            all.push((name, s.source.clone(), Some(v.clone())));
        }
    }
    Ok(all)
}

fn source_hashes() -> Result<BTreeMap<String, String>> {
    use sha2::{Digest, Sha256};
    let mut all = BTreeMap::new();
    for entry in std::fs::read_dir(folder())? {
        let path = entry?.path();
        if path.is_file() {
            let text = std::fs::read_to_string(&path)?.replace("\r\n", "\n");
            let hash = Sha256::digest(text.as_bytes());
            let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
            all.insert(name, hash.iter().map(|b| format!("{b:02x}")).collect());
        }
    }
    Ok(all)
}

fn compiled_hashes(folder: &Path) -> Result<BTreeMap<String, String>> {
    outputs()?
        .into_iter()
        .map(|(name, ..)| Ok((name.clone(), sha256(&folder.join(name))?)))
        .collect()
}

/// The compiler from the Vulkan SDK, or the one on the path.
fn glslc() -> PathBuf {
    let name = if cfg!(windows) { "Bin/glslc.exe" } else { "bin/glslc" };
    std::env::var_os("VULKAN_SDK")
        .map(|sdk| PathBuf::from(sdk).join(name))
        .filter(|p| p.exists())
        .unwrap_or_else(|| "glslc".into())
}

pub fn run(check: bool) -> Result {
    let compiled = folder().join("compiled");
    let record = folder().join("compiled/record.toml");
    if check {
        let saved: Record = toml::from_str(&std::fs::read_to_string(&record)?)?;
        if saved.sources != source_hashes()? || saved.compiled != compiled_hashes(&compiled)? {
            return Err("the compiled shaders are out of date: run `cargo xtask shaders`".into());
        }
        println!("The compiled shaders match their sources ({}).", saved.compiler);
        return Ok(());
    }
    let version = Command::new(glslc())
        .arg("--version")
        .output()
        .map_err(|e| format!("glslc: {e}. It is part of the Vulkan SDK"))?;
    let version = String::from_utf8(version.stdout)?;
    // The old ones are only replaced if everything compiles, because this tool
    // cannot be built without them.
    let fresh = folder().join("compiled.new");
    if fresh.exists() {
        std::fs::remove_dir_all(&fresh)?;
    }
    std::fs::create_dir_all(&fresh)?;
    for (name, source, variant) in outputs()? {
        let mut command = Command::new(glslc());
        command.args(["--target-env=vulkan1.3", "-O", "-Werror"]);
        if let Some(v) = variant {
            command.arg(format!("-D{v}"));
        }
        let status =
            command.arg(folder().join(source)).arg("-o").arg(fresh.join(&name)).status()?;
        if !status.success() {
            return Err(format!("{name} did not compile").into());
        }
    }
    if compiled.exists() {
        std::fs::remove_dir_all(&compiled)?;
    }
    std::fs::rename(&fresh, &compiled)?;
    let saved = Record {
        compiler: version.lines().next().unwrap_or_default().to_owned(),
        sources: source_hashes()?,
        compiled: compiled_hashes(&compiled)?,
    };
    std::fs::write(&record, toml::to_string(&saved)?)?;
    println!("Compiled {} shaders with {}.", saved.compiled.len(), saved.compiler);
    Ok(())
}
