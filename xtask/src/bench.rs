//! Measuring speed. The numbers are measurements of one machine, not claims.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use venezia::{
    Backend, CancelToken, LoadOptions, MatrixPrecision, Model, ModelFile, Session, SessionOptions,
    VulkanOptions,
};
use venezia_core::StepInput;
use venezia_vulkan::{Testing, VulkanBackend};

use crate::engine::Engine;
use crate::scores::top;
use crate::{Result, compare, pins, root};

const RUNS: usize = 5;
const SHORT: usize = 512;
const LONG: usize = 10_240;
const WRITTEN: usize = 128;

#[derive(Serialize)]
struct Record {
    /// Seconds since 1970, UTC.
    date: u64,
    command: String,
    machine: Machine,
    model: File,
    venezia: Version,
    cases: Vec<Case>,
}

#[derive(Serialize)]
struct Machine {
    gpu: String,
    driver: String,
    cpu: String,
    ram_bytes: u64,
    system: String,
}

#[derive(Serialize)]
struct File {
    name: String,
    sha256: String,
}

#[derive(Serialize)]
struct Version {
    version: &'static str,
    commit: String,
    uncommitted_changes: bool,
}

#[derive(Serialize)]
struct Case {
    name: &'static str,
    /// Tokens per second of every run.
    runs: Vec<f64>,
    median: f64,
    /// The fastest minus the slowest run, divided by the median.
    spread: f64,
}

impl Case {
    fn new(name: &'static str, runs: Vec<f64>) -> Self {
        let mut sorted = runs.clone();
        sorted.sort_by(f64::total_cmp);
        let median = sorted[sorted.len() / 2];
        let spread = (sorted[sorted.len() - 1] - sorted[0]) / median;
        println!("  {name}: {median:.1} tokens per second, spread {:.1}%", 100.0 * spread);
        Self { name, runs, median, spread }
    }
}

fn git(args: &[&str]) -> String {
    let out = Command::new("git").arg("-C").arg(root()).args(args).output();
    out.map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned()).unwrap_or_default()
}

fn machine() -> Result<Machine> {
    let gpu = VulkanBackend::new(VulkanOptions::default())?;
    let mut system = sysinfo::System::new()?;
    system.refresh_cpu_all();
    system.refresh_memory();
    Ok(Machine {
        gpu: venezia_core::Backend::name(&gpu),
        driver: gpu.driver().to_owned(),
        cpu: system.cpus().first().map(|c| c.brand().trim().to_owned()).unwrap_or_default(),
        ram_bytes: system.total_memory(),
        system: sysinfo::System::long_os_version().unwrap_or_default(),
    })
}

/// Tokens of the long text, repeated if it is too short.
pub fn long_text(model: &Model, count: usize) -> Result<Vec<u32>> {
    let text = std::fs::read_to_string(root().join("xtask/prompts/texts/long.txt"))?;
    Ok(model.tokenize(&text)?.into_iter().cycle().take(count).collect())
}

/// The seconds it takes to write tokens, always the one with the highest
/// score. Unlike a reply, it does not end at an end marker.
fn write(session: &mut Session, count: usize) -> Result<f64> {
    let cancel = CancelToken::new();
    let start = Instant::now();
    for _ in 0..count {
        let token = top(session.scores()?);
        session.read(&[token], &cancel)?;
    }
    Ok(start.elapsed().as_secs_f64())
}

pub fn run(data: &Path, only: Option<&str>, out: Option<PathBuf>, half: bool) -> Result {
    let path = compare::models(data, Some(only.unwrap_or("9B")))?.remove(0);
    let pin = pins::all()?.into_iter().find(|p| p.path(data) == path).ok_or("no pin")?;
    println!("{}{}", pin.name, if half { ", 16-bit fast mode" } else { "" });
    let precision = if half { MatrixPrecision::Half } else { MatrixPrecision::Exact };
    let backend = Backend::vulkan(VulkanOptions { precision, ..VulkanOptions::default() })?;
    let context = LONG + WRITTEN;
    let model = Model::load(ModelFile::open(&path)?, &backend, LoadOptions::new(context))?;
    let tokens = long_text(&model, LONG)?;
    let cancel = CancelToken::new();
    let mut results = [const { Vec::new() }; 4];
    // The first round warms up and is not counted.
    for round in 0..=RUNS {
        let options = SessionOptions { context_length: context };
        let mut times = [0.0; 4];
        let mut session = model.session(options)?;
        let start = Instant::now();
        session.read(&tokens[..SHORT], &cancel)?;
        times[0] = SHORT as f64 / start.elapsed().as_secs_f64();
        drop(session);

        let mut session = model.session(options)?;
        let start = Instant::now();
        session.read(&tokens, &cancel)?;
        times[1] = LONG as f64 / start.elapsed().as_secs_f64();
        times[3] = WRITTEN as f64 / write(&mut session, WRITTEN)?;
        drop(session);

        let mut session = model.session(options)?;
        session.read(&tokens[..1], &cancel)?;
        times[2] = WRITTEN as f64 / write(&mut session, WRITTEN)?;
        if round > 0 {
            for (all, time) in results.iter_mut().zip(times) {
                all.push(time);
            }
        }
    }
    let names = [
        "reading a prompt of 512 tokens",
        "reading a prompt of 10,240 tokens",
        "writing 128 tokens from the start",
        "writing 128 tokens after 10,240",
    ];
    let cases = names.into_iter().zip(results).map(|(n, r)| Case::new(n, r)).collect();
    if let Some(out) = out {
        let record = Record {
            date: SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs(),
            command: std::iter::once("cargo xtask".to_owned())
                .chain(std::env::args().skip(1))
                .collect::<Vec<_>>()
                .join(" "),
            machine: machine()?,
            model: File { name: pin.name, sha256: pin.sha256 },
            venezia: Version {
                version: env!("CARGO_PKG_VERSION"),
                commit: git(&["rev-parse", "HEAD"]),
                uncommitted_changes: !git(&["status", "--porcelain", "--untracked-files=no"])
                    .is_empty(),
            },
            cases,
        };
        if let Some(folder) = out.parent() {
            std::fs::create_dir_all(folder)?;
        }
        std::fs::write(&out, serde_json::to_string_pretty(&record)? + "\n")?;
        println!("Saved {}.", out.display());
    }
    Ok(())
}

/// Shows where the time goes on the GPU. Measuring slows the work down a
/// little.
pub fn profile(data: &Path, only: Option<&str>) -> Result {
    let path = compare::models(data, Some(only.unwrap_or("9B")))?.remove(0);
    let testing = Testing { profile: true, ..Testing::default() };
    let gpu = VulkanBackend::for_testing(VulkanOptions::default(), testing)?;
    let engine = Engine::load(&path, &gpu)?;
    // Any tokens will do, because they do not change the amount of work.
    let tokens: Vec<u32> = (0..LONG as u32).map(|t| 1000 + t % 5000).collect();
    let mut plan = engine.plan(LONG + SHORT, 1)?;
    let mut read = |from: usize, count: usize, batch: usize| -> Result<f64> {
        let start = Instant::now();
        for at in (from..from + count).step_by(batch) {
            let tokens = &tokens[..batch];
            plan.run(&StepInput { tokens, position: at, outputs: 1 })?;
        }
        Ok(start.elapsed().as_secs_f64())
    };
    let show = |what: &str, time: f64, count: usize| {
        println!("{what}: {:.2} ms each", time * 1e3 / count as f64);
        let all = gpu.profile().take();
        let total: f64 = all.iter().map(|t| t.1).sum();
        for (kind, seconds, runs) in all {
            println!(
                "  {kind:<24} {:>8.3} ms {:>5.1}%  {} calls",
                seconds * 1e3 / count as f64,
                100.0 * seconds / total,
                runs as usize / count
            );
        }
        println!("  {:<24} {:>8.3} ms", "all on the GPU", total * 1e3 / count as f64);
    };
    read(0, SHORT, SHORT)?;
    read(0, 1, 1)?;
    gpu.profile().take();
    show("A batch of 512 from the start", read(0, SHORT, SHORT)?, 1);
    show("A single token at the start", read(SHORT, 32, 1)?, 32);
    read(SHORT, LONG - SHORT, SHORT)?;
    gpu.profile().take();
    show("A batch of 512 after 9,728", read(LONG - SHORT, SHORT, SHORT)?, 1);
    show("A single token after 10,240", read(LONG, 32, 1)?, 32);
    Ok(())
}
