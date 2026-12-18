//! Comparing results with a trusted answer.

use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::Deserialize;
use tokenizers::Tokenizer;
use venezia::{
    Backend, CancelToken, CpuOptions, LoadOptions, Message, Model, ModelFile, RenderOptions, Role,
    Session, SessionOptions,
};

use venezia_cpu::CpuBackend;
use venezia_vulkan::{MatrixPath, MatrixPrecision, Testing, VulkanBackend, VulkanOptions};

use crate::bench::long_text;
use crate::engine::Engine;
use crate::scores::{self, Scores};
use crate::{Result, pins, root};

/// The model files, smallest first. `only` picks one by a part of its name.
pub fn models(data: &Path, only: Option<&str>) -> Result<Vec<PathBuf>> {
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

/// The last positions that are compared in a long prompt.
const LAST: usize = 64;

/// Positions in the wide check.
const WIDE: usize = 4096;

/// Compares the fast way to read prompts with the plain one, at many more
/// positions than the reference has time for. Positions that magnify small
/// errors are rare, and short prompts can miss them.
fn wide(path: &Path, fast: &VulkanBackend) -> Result<scores::Distance> {
    let model = Model::load(
        ModelFile::open(path)?,
        &Backend::cpu(CpuOptions::default())?,
        LoadOptions::new(1),
    )?;
    let tokens = long_text(&model, WIDE)?;
    drop(model);
    let batch = 512;
    let all = |gpu: &VulkanBackend| -> Result<Vec<Vec<f32>>> {
        let engine = Engine::load(path, gpu)?;
        tokens.chunks(batch).map(|t| engine.scores(t, t.len(), 0)).collect()
    };
    let ours = all(fast)?;
    let testing = Testing { matrix: MatrixPath::Vectors, profile: false };
    let expected = all(&VulkanBackend::for_testing(VulkanOptions::default(), testing)?)?;
    let mut worst = scores::Distance { error: 0.0, position: 0, same_top: 0.0 };
    for (ours, expected) in ours.into_iter().zip(expected) {
        let one = |values| Scores {
            model: String::new(),
            tokens: Vec::new(),
            positions: (0..batch as u32).collect(),
            values,
        };
        let d = scores::compare(&one(ours), &one(expected))?;
        worst.error = worst.error.max(d.error);
        worst.same_top += d.same_top * batch as f64 / WIDE as f64;
    }
    Ok(worst)
}

/// Compares the GPU's scores with those of the CPU reference. The reference is
/// slow, so its scores are kept in the data folder.
pub fn gpu(data: &Path, only: Option<&str>, half: bool) -> Result {
    let limit = scores::tolerances()?.gpu;
    let precision = if half { MatrixPrecision::Half } else { MatrixPrecision::Exact };
    let options = VulkanOptions { precision, ..VulkanOptions::default() };
    let saved = data.join("scores");
    std::fs::create_dir_all(&saved)?;
    let mut wrong = 0;
    for path in models(data, only)? {
        let file = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        let pin = pins::all()?.into_iter().find(|p| p.path(data) == path).ok_or("no pin")?;
        println!("{}", path.display());
        let model = Model::load(
            ModelFile::open(&path)?,
            &Backend::cpu(CpuOptions::default())?,
            LoadOptions::new(1),
        )?;
        let mut all = Vec::new();
        for text in prompts("texts")? {
            let name = text.file_stem().unwrap_or_default().to_string_lossy().into_owned();
            all.push((name, model.tokenize(&std::fs::read_to_string(&text)?)?));
        }
        for text in prompts("conversations")? {
            let name = text.file_stem().unwrap_or_default().to_string_lossy();
            let prompt = model.render(&conversation(&text)?, RenderOptions { thinking: false })?;
            all.push((format!("chat-{name}"), prompt.tokens().to_vec()));
        }
        drop(model);
        // On the reference, long prompts take minutes, so only the smaller
        // model reads one.
        all.retain(|(_, t)| t.len() <= 512 || file.contains("2B"));

        let cpu = CpuBackend::new(CpuOptions::default())?;
        let mut reference = None;
        let mut expected = Vec::new();
        for (name, tokens) in all {
            let outputs = if tokens.len() <= 512 { tokens.len() } else { LAST };
            let keep = saved.join(format!("{file}.{name}.scores"));
            let old = Scores::load(&keep).ok();
            let old = old.filter(|s| s.model == pin.sha256 && s.tokens == tokens);
            let answer = match old {
                Some(s) => s,
                None => {
                    if reference.is_none() {
                        reference = Some(Engine::load(&path, &cpu)?);
                    }
                    let engine = reference.as_ref().ok_or("no reference")?;
                    println!("  reading {name} on the reference ({} tokens)", tokens.len());
                    let positions = (tokens.len() - outputs) as u32..tokens.len() as u32;
                    let s = Scores {
                        model: pin.sha256.clone(),
                        positions: positions.collect(),
                        values: engine.scores(&tokens, outputs, 0)?,
                        tokens,
                    };
                    s.save(&keep)?;
                    s
                }
            };
            expected.push((name, answer));
        }
        drop(reference);

        let vulkan = VulkanBackend::new(options)?;
        let engine = Engine::load(&path, &vulkan)?;
        for (name, answer) in &expected {
            let count = answer.tokens.len();
            // Once as a prompt, and once with the end read token by token.
            for (kind, single) in [("prompt", 0), ("replies", (count / 2).min(LAST))] {
                let values = engine.scores(&answer.tokens, answer.positions.len(), single)?;
                let ours = Scores {
                    model: answer.model.clone(),
                    tokens: answer.tokens.clone(),
                    positions: answer.positions.clone(),
                    values,
                };
                let d = scores::compare(&ours, answer)?;
                let passed = d.error <= limit;
                wrong += usize::from(!passed);
                println!(
                    "  {} {name} ({kind}): error {:.5} at position {} of {count}, same top token {:.1}%",
                    if passed { "ok   " } else { "WRONG" },
                    d.error,
                    d.position,
                    100.0 * d.same_top
                );
            }
        }
        drop(engine);
        let d = wide(&path, &vulkan)?;
        let passed = d.error <= limit;
        wrong += usize::from(!passed);
        println!(
            "  {} {WIDE} positions of a long text, against the GPU's own vector shader: error {:.5}, same top token {:.1}%",
            if passed { "ok   " } else { "WRONG" },
            d.error,
            100.0 * d.same_top
        );
    }
    if half {
        println!(
            "Fast mode: {wrong} comparisons are above {limit}, which only exact mode must meet."
        );
        return Ok(());
    }
    if wrong > 0 {
        return Err(format!("{wrong} comparisons are above the limit of {limit}").into());
    }
    println!("Every position is within the limit of {limit}.");
    Ok(())
}

/// Compares continuing from a checkpoint with reading everything again, and
/// shows how long a reply takes to start both ways.
pub fn checkpoint(data: &Path, only: Option<&str>) -> Result {
    let limit = scores::tolerances()?.checkpoint;
    let path = models(data, Some(only.unwrap_or("9B")))?.remove(0);
    println!("{}", path.display());
    let backend = Backend::vulkan(VulkanOptions::default())?;
    let context = 10_500;
    let model = Model::load(ModelFile::open(&path)?, &backend, LoadOptions::new(context))?;
    let tokens = long_text(&model, context)?;
    let session = || model.session(SessionOptions { context_length: context });
    let cancel = CancelToken::new();
    // Until the first new token is chosen.
    let read = |session: &mut Session, tokens: &[u32]| -> Result<f64> {
        let start = Instant::now();
        session.read(tokens, &cancel)?;
        scores::top(session.scores()?);
        Ok(start.elapsed().as_secs_f64())
    };
    let mut wrong = 0;
    // Before and after the border of a batch, and the case with a time limit.
    for (kept, new) in [(100, 1), (511, 50), (700, 324), (10_000, 100), (10_000, 500)] {
        let all = &tokens[..kept + new];
        let mut full = session()?;
        let full_time = read(&mut full, all)?;
        let expected = full.scores()?.to_vec();
        drop(full);

        let mut used = session()?;
        read(&mut used, &all[..kept])?;
        let start = Instant::now();
        let saved = used.checkpoint()?;
        let save_time = start.elapsed().as_secs_f64();
        // Something else is read in between, so that nothing is left over.
        read(&mut used, &tokens[..new])?;
        let (mut worst, mut slowest) = (0.0f64, 0.0f64);
        for _ in 0..5 {
            let start = Instant::now();
            used.restore(&saved)?;
            let restored = start.elapsed().as_secs_f64();
            slowest = slowest.max(restored + read(&mut used, &all[kept..])?);
            let one = |values: &[f32]| Scores {
                model: String::new(),
                tokens: Vec::new(),
                positions: vec![all.len() as u32 - 1],
                values: values.to_vec(),
            };
            worst = worst.max(scores::compare(&one(used.scores()?), &one(&expected))?.error);
        }
        let passed = worst <= limit;
        wrong += usize::from(!passed);
        println!(
            "  {} {kept} kept, {new} new: error {worst:.5}, slowest of 5 starts {:.0} ms, full reread {:.0} ms, saving {:.0} ms, {} MiB",
            if passed { "ok   " } else { "WRONG" },
            slowest * 1e3,
            full_time * 1e3,
            save_time * 1e3,
            saved.bytes() >> 20
        );
    }
    if wrong > 0 {
        return Err(format!("{wrong} comparisons are above the limit of {limit}").into());
    }
    println!("Every comparison is within the limit of {limit}.");
    Ok(())
}
