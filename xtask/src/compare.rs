//! Comparing results with a trusted answer.

use std::path::{Path, PathBuf};

use serde::Deserialize;
use tokenizers::Tokenizer;
use varangian::{Backend, CpuOptions, LoadOptions, Message, Model, ModelFile, RenderOptions, Role};

use crate::{Result, pins, root};

/// The model files, smallest first. `only` picks one by a part of its name.
fn models(data: &Path, only: Option<&str>) -> Result<Vec<PathBuf>> {
    let all = pins::all()?.into_iter().filter(|p| p.name.ends_with(".gguf"));
    let found: Vec<PathBuf> =
        all.filter(|p| only.is_none_or(|o| p.name.contains(o))).map(|p| p.path(data)).collect();
    if found.is_empty() {
        return Err(format!("no model file is called {:?}", only.unwrap_or_default()).into());
    }
    match found.iter().find(|p| !p.exists()) {
        Some(p) => Err(format!("{} is missing: run `cargo xtask fetch`", p.display()).into()),
        None => Ok(found),
    }
}

/// Every file in a prompt folder, by name.
fn prompts(folder: &str) -> Result<Vec<PathBuf>> {
    let folder = root().join("xtask/prompts").join(folder);
    let mut paths =
        std::fs::read_dir(folder)?.map(|e| Ok(e?.path())).collect::<Result<Vec<PathBuf>>>()?;
    paths.sort();
    Ok(paths)
}

pub fn conversation(path: &Path) -> Result<Vec<Message>> {
    #[derive(Deserialize)]
    struct Line {
        role: String,
        content: String,
    }
    let lines: Vec<Line> = serde_json::from_slice(&std::fs::read(path)?)?;
    lines
        .into_iter()
        .map(|l| {
            let role = match l.role.as_str() {
                "system" => Role::System,
                "user" => Role::User,
                "assistant" => Role::Assistant,
                other => return Err(format!("{}: unknown role {other:?}", path.display()).into()),
            };
            Ok(Message::new(role, l.content))
        })
        .collect()
}

/// Compares tokens with Qwen's own tokenizer file, for plain texts and for the
/// committed conversations.
pub fn tokens(data: &Path, only: Option<&str>) -> Result {
    let tokenizer = data.join("qwen3.5-tokenizer.json");
    let trusted = Tokenizer::from_file(&tokenizer)
        .map_err(|e| format!("{}: {e} (run `cargo xtask fetch`)", tokenizer.display()))?;
    let expected = |text: &str| -> Result<Vec<u32>> {
        let encoding = trusted.encode_fast(text, false).map_err(|e| e.to_string())?;
        Ok(encoding.get_ids().to_vec())
    };
    let mut wrong = 0;
    let mut check = |name: &str, ours: &[u32], expected: &[u32]| {
        let same = ours == expected;
        println!("  {} {name}: {} tokens", if same { "ok   " } else { "WRONG" }, expected.len());
        if !same {
            wrong += 1;
            let at = ours.iter().zip(expected).take_while(|(a, b)| a == b).count();
            println!("        first difference at token {at}");
        }
    };
    for path in models(data, only)? {
        println!("{}", path.display());
        let backend = Backend::cpu(CpuOptions::default())?;
        let model = Model::load(ModelFile::open(&path)?, &backend, LoadOptions::new(1))?;
        for text in prompts("texts")? {
            let name = text.file_stem().unwrap_or_default().to_string_lossy().into_owned();
            let text = std::fs::read_to_string(&text)?;
            check(&name, &model.tokenize(&text)?, &expected(&text)?);
        }
        for path in prompts("conversations")? {
            let messages = conversation(&path)?;
            for (thinking, kind) in [(false, "plain"), (true, "thinking")] {
                let stem = path.file_stem().unwrap_or_default().to_string_lossy();
                let name = format!("{stem}.{kind}");
                let text =
                    root().join("testkit/expected/conversations").join(format!("{name}.txt"));
                let prompt = model.render(&messages, RenderOptions { thinking })?;
                check(&name, prompt.tokens(), &expected(&std::fs::read_to_string(text)?)?);
            }
        }
    }
    if wrong > 0 {
        return Err(format!("{wrong} comparisons differ").into());
    }
    println!("All tokens are the same.");
    Ok(())
}
