//! Chats with a model in the terminal, using only the public interface.
//!
//! ```text
//! cargo run --release --features vulkan --example chat -- <model.gguf>
//!     [--backend cpu|vulkan] [--context 16384] [--memory-limit-mib <n>] [--prompt-file <text>]
//!     [--thinking] [--seed <n>] [--no-checkpoints]
//! ```
//!
//! Ctrl+C stops a reply. Between replies, it ends the program.
#![allow(clippy::print_stdout, clippy::print_stderr, reason = "this is a program")]

use std::error::Error;
use std::io::{BufRead, Write, stdin, stdout};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use venezia::*;

struct Arguments {
    model: String,
    context: usize,
    prompt_file: Option<String>,
    thinking: bool,
    seed: Option<u64>,
    memory_limit: Option<u64>,
    checkpoints: bool,
    backend: String,
}

fn arguments() -> std::result::Result<Arguments, Box<dyn Error>> {
    let mut a = Arguments {
        model: String::new(),
        context: 16_384,
        prompt_file: None,
        thinking: false,
        seed: None,
        memory_limit: None,
        checkpoints: true,
        backend: if cfg!(feature = "vulkan") { "vulkan" } else { "cpu" }.into(),
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--context" => a.context = value()?.parse()?,
            "--backend" => a.backend = value()?,
            "--prompt-file" => a.prompt_file = Some(value()?),
            "--memory-limit-mib" => a.memory_limit = Some(value()?.parse::<u64>()? << 20),
            "--no-checkpoints" => a.checkpoints = false,
            "--thinking" => a.thinking = true,
            "--seed" => a.seed = Some(value()?.parse()?),
            _ if arg.starts_with("--") || !a.model.is_empty() => {
                return Err(format!("unknown argument {arg}").into());
            }
            _ => a.model = arg,
        }
    }
    if a.model.is_empty() {
        return Err("give the path of a model file".into());
    }
    Ok(a)
}

fn open_backend(
    name: &str,
    memory_limit: Option<u64>,
) -> std::result::Result<Backend, Box<dyn Error>> {
    match name {
        "cpu" => Ok(Backend::cpu(CpuOptions { threads: None, memory_limit })?),
        #[cfg(feature = "vulkan")]
        "vulkan" => {
            Ok(Backend::vulkan(VulkanOptions { memory_limit, ..VulkanOptions::default() })?)
        }
        _ => Err(format!("this program was built without the backend {name:?}").into()),
    }
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1 << 20)
}

fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}

fn run() -> std::result::Result<(), Box<dyn Error>> {
    let a = arguments()?;
    let backend = open_backend(&a.backend, a.memory_limit)?;
    let file = ModelFile::open(&a.model)?;
    let need = file.estimate(&backend, a.context)?;
    println!("Running on {}.", backend.name());
    println!(
        "Needs {:.0} MiB: {:.0} for weights, {:.0} for the session, {:.0} to work in, {:.0} for everything else.",
        mib(need.total()),
        mib(need.weights),
        mib(need.session),
        mib(need.working),
        mib(need.overhead)
    );
    let before = backend.memory()?.available;
    let started = Instant::now();
    let model = Model::load(file, &backend, LoadOptions::new(a.context))?;
    println!(
        "Loaded in {:.1} s. {:.0} MiB less is available than before. An empty line ends the chat.",
        started.elapsed().as_secs_f64(),
        mib(before.saturating_sub(backend.memory()?.available))
    );

    // The reply that Ctrl+C stops, if there is one.
    let current: Arc<Mutex<Option<CancelToken>>> = Arc::default();
    let handler = Arc::clone(&current);
    ctrlc::set_handler(move || match handler.lock().ok().and_then(|mut c| c.take()) {
        Some(cancel) => cancel.cancel(),
        None => std::process::exit(0),
    })?;

    // Without a seed, the likeliest token is always taken.
    let sampling = a.seed.map_or(Sampling::Greedy, |seed| Sampling::Random {
        seed,
        temperature: if a.thinking { 1.0 } else { 0.7 },
        top_k: 20,
        top_p: if a.thinking { 0.95 } else { 0.8 },
        presence_penalty: 1.5,
    });
    let mut messages = Vec::new();
    let mut session = model.session(SessionOptions { context_length: a.context })?;
    // The tokens up to the last user message, and the state after them.
    let mut saved: Option<(Vec<u32>, Checkpoint)> = None;
    let mut lines = stdin().lock().lines();
    loop {
        let text = match &a.prompt_file {
            Some(path) => std::fs::read_to_string(path)?,
            None => {
                print!("\n> ");
                stdout().flush()?;
                lines.next().transpose()?.unwrap_or_default()
            }
        };
        if text.trim().is_empty() {
            return Ok(());
        }
        messages.push(Message::new(Role::User, text));
        let started = Instant::now();
        let prompt = model.render(&messages, RenderOptions { thinking: a.thinking })?;
        let cancel = CancelToken::new();
        if let Ok(mut current) = current.lock() {
            *current = Some(cancel.clone());
        }
        // Earlier replies are formatted differently from how they were
        // written, so reading goes on after the last user message before them.
        let mut known = 0;
        match &saved {
            Some((tokens, checkpoint)) if prompt.tokens().starts_with(tokens) => {
                session.restore(checkpoint)?;
                known = checkpoint.position();
            }
            _ if session.position() > 0 => {
                drop(session);
                session = model.session(SessionOptions { context_length: a.context })?;
            }
            _ => {}
        }
        let (stable, rest) = prompt.tokens().split_at(prompt.stable_len().max(known));
        let read = (|| {
            if a.checkpoints && stable.len() > known {
                session.read(&stable[known..], &cancel)?;
                saved = Some((stable.to_vec(), session.checkpoint()?));
            } else if stable.len() > known {
                session.read(&stable[known..], &cancel)?;
            }
            session.read(rest, &cancel)
        })();
        match read {
            Err(venezia::Error::Cancelled) => {
                println!("[stopped while reading]");
                messages.pop();
                continue;
            }
            other => other?,
        }
        let mut reply =
            session.generate(GenerateOptions { max_tokens: a.context, sampling, cancel })?;
        let mut answer = String::new();
        let mut waited = None;
        while let Some(piece) = reply.next_text()? {
            waited.get_or_insert_with(|| started.elapsed().as_secs_f64());
            print!("{piece}");
            stdout().flush()?;
            answer.push_str(piece);
        }
        let count = reply.tokens().len();
        let seconds = started.elapsed().as_secs_f64();
        let waited = waited.unwrap_or(seconds);
        println!(
            "\n\n[{:?}: {} of {} tokens read, {waited:.2} s until the reply started, {count} written at {:.1} per second]",
            reply.finish(),
            prompt.tokens().len() - known,
            prompt.tokens().len(),
            count.saturating_sub(1) as f64 / (seconds - waited).max(1e-9)
        );
        if let Ok(mut current) = current.lock() {
            *current = None;
        }
        if a.prompt_file.is_some() {
            return Ok(());
        }
        messages.push(Message::new(Role::Assistant, answer));
    }
}
