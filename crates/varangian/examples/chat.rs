//! Chats with a model in the terminal, using only the public interface.
//!
//! ```text
//! cargo run --release --example chat -- <model.gguf>
//!     [--context 16384] [--prompt-file <text>] [--thinking] [--seed <n>]
//! ```
#![allow(clippy::print_stdout, clippy::print_stderr, reason = "this is a program")]

use std::error::Error;
use std::io::{BufRead, Write, stdin, stdout};
use std::time::Instant;

use varangian::*;

struct Arguments {
    model: String,
    context: usize,
    prompt_file: Option<String>,
    thinking: bool,
    seed: Option<u64>,
}

fn arguments() -> std::result::Result<Arguments, Box<dyn Error>> {
    let mut a = Arguments {
        model: String::new(),
        context: 16_384,
        prompt_file: None,
        thinking: false,
        seed: None,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--context" => a.context = value()?.parse()?,
            "--prompt-file" => a.prompt_file = Some(value()?),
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

fn mib(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1 << 20)
}

fn main() -> std::result::Result<(), Box<dyn Error>> {
    let a = arguments()?;
    let backend = Backend::cpu(CpuOptions::default())?;
    let file = ModelFile::open(&a.model)?;
    let need = file.estimate(&backend, a.context)?;
    println!("Running on {}.", backend.name());
    println!(
        "Needs {:.0} MiB: {:.0} for weights, {:.0} for the session, {:.0} to work in, {:.0} for the driver.",
        mib(need.total()),
        mib(need.weights),
        mib(need.session),
        mib(need.working),
        mib(need.overhead)
    );
    let started = Instant::now();
    let model = Model::load(file, &backend, LoadOptions::new(a.context))?;
    println!("Loaded in {:.1} s. An empty line ends the chat.", started.elapsed().as_secs_f64());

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
        if session.position() > 0 {
            // Earlier replies are formatted differently from how they were
            // written, so the whole conversation is read again.
            drop(session);
            session = model.session(SessionOptions { context_length: a.context })?;
        }
        session.read(prompt.tokens(), &CancelToken::new())?;
        let mut reply = session.generate(GenerateOptions {
            max_tokens: a.context,
            sampling,
            cancel: CancelToken::new(),
        })?;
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
            "\n\n[{:?}: {} tokens read, {waited:.2} s until the reply started, {count} written at {:.1} per second]",
            reply.finish(),
            prompt.tokens().len(),
            count.saturating_sub(1) as f64 / (seconds - waited).max(1e-9)
        );
        if a.prompt_file.is_some() {
            return Ok(());
        }
        messages.push(Message::new(Role::Assistant, answer));
    }
}
