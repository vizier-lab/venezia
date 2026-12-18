//! Project tools. See `specs/001-qwen-vulkan-poc/contracts/measurements.md`.

mod bench;
mod compare;
mod engine;
mod fetch;
mod kernels;
mod memory;
mod pins;
mod scores;
mod shaders;

use std::path::PathBuf;
use std::process::ExitCode;

/// Errors only reach the terminal here, so a message is enough.
type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

const USAGE: &str = "\
Usage: cargo xtask <command> [--data <folder>]

  fetch [--accept]      List the pinned downloads. With --accept, download and check them
  compare tokens        Compare tokens with Qwen's own tokenizer file
  compare gpu [--half]  Compare the GPU's scores with the CPU reference. With --half,
                        in 16-bit fast mode, only to show its error: no limit applies
  compare checkpoint    Compare continuing from a checkpoint with a full reread
  bench [--out <file>] [--half]
                        Measure the speed on the GPU, and save a record of it.
                        With --half, in 16-bit fast mode
  bench --profile       Show where the time goes on the GPU
  kernels               Time the GPU's matrix multiplication on its own
  memory                Compare the memory estimate with real use on the GPU
  shaders [--check]     Compile the shaders. With --check, only see if they are up to date

Commands that use a model take --model <part of its name>, such as 2B.

The data folder is .data in the repository unless --data is given.";

/// The repository root, so commands work from any folder inside it.
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..")
}

/// Removes `name` from the arguments and says whether it was there.
fn take_flag(args: &mut Vec<String>, name: &str) -> bool {
    let before = args.len();
    args.retain(|a| a != name);
    args.len() != before
}

/// Removes `name` and its value from the arguments.
fn take_value(args: &mut Vec<String>, name: &str) -> Result<Option<String>> {
    let Some(at) = args.iter().position(|a| a == name) else {
        return Ok(None);
    };
    if at + 1 >= args.len() {
        return Err(format!("{name} needs a value").into());
    }
    let value = args.remove(at + 1);
    args.remove(at);
    Ok(Some(value))
}

fn no_more(args: &[String]) -> Result {
    match args.first() {
        Some(a) => Err(format!("unexpected argument {a:?}\n\n{USAGE}").into()),
        None => Ok(()),
    }
}

fn run() -> Result {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let data = take_value(&mut args, "--data")?.map_or_else(|| root().join(".data"), PathBuf::from);
    if args.is_empty() {
        return Err(USAGE.into());
    }
    let command = args.remove(0);
    match command.as_str() {
        "fetch" => {
            let accept = take_flag(&mut args, "--accept");
            no_more(&args)?;
            fetch::run(&data, accept)
        }
        "shaders" => {
            let check = take_flag(&mut args, "--check");
            no_more(&args)?;
            shaders::run(check)
        }
        "memory" => {
            let only = take_value(&mut args, "--model")?;
            no_more(&args)?;
            memory::run(&data, only.as_deref())
        }
        "kernels" => {
            no_more(&args)?;
            kernels::run()
        }
        "bench" => {
            let only = take_value(&mut args, "--model")?;
            let out = take_value(&mut args, "--out")?.map(PathBuf::from);
            let profile = take_flag(&mut args, "--profile");
            let half = take_flag(&mut args, "--half");
            no_more(&args)?;
            if profile {
                bench::profile(&data, only.as_deref())
            } else {
                bench::run(&data, only.as_deref(), out, half)
            }
        }
        "compare" => {
            let only = take_value(&mut args, "--model")?;
            let half = take_flag(&mut args, "--half");
            let what = if args.is_empty() { String::new() } else { args.remove(0) };
            no_more(&args)?;
            if half && what != "gpu" {
                return Err("--half is only for compare gpu".into());
            }
            match what.as_str() {
                "tokens" => compare::tokens(&data, only.as_deref()),
                "gpu" => compare::gpu(&data, only.as_deref(), half),
                "checkpoint" => compare::checkpoint(&data, only.as_deref()),
                _ => Err(format!("cannot compare {what:?}\n\n{USAGE}").into()),
            }
        }
        _ => Err(format!("unknown command {command:?}\n\n{USAGE}").into()),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
