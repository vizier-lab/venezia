//! Comparing the memory estimate with what the GPU's driver reports.

use std::path::Path;

use varangian::{Backend, CancelToken, LoadOptions, Model, ModelFile, VulkanOptions};
use varangian_vulkan::VulkanBackend;

use crate::bench::long_text;
use crate::{Result, compare};

/// The estimate may be at most this much too high.
const TOO_HIGH: f64 = 0.10;

pub fn run(data: &Path, only: Option<&str>) -> Result {
    // Opened before the baseline, so that its own memory does not count.
    let driver = VulkanBackend::new(VulkanOptions::default())?;
    let mut wrong = 0;
    for path in compare::models(data, only)? {
        println!("{}", path.display());
        for context in [1024, 16_384] {
            let before = driver.used_memory();
            let backend = Backend::vulkan(VulkanOptions::default())?;
            let estimate = ModelFile::open(&path)?.estimate(&backend, context)?;
            let model = Model::load(ModelFile::open(&path)?, &backend, LoadOptions::new(context))?;
            let mut session =
                model.session(varangian::SessionOptions { context_length: context })?;
            let cancel = CancelToken::new();
            let mut most = driver.used_memory();
            // Different batch sizes, because each prepares its own commands
            // and shaders.
            let tokens = long_text(&model, context)?;
            let mut rest = &tokens[..];
            for count in [1, 5, 100, 512, 37, 1] {
                let (now, later) = rest.split_at(count.min(rest.len()));
                if !now.is_empty() {
                    session.read(now, &cancel)?;
                }
                rest = later;
                most = most.max(driver.used_memory());
            }
            if !rest.is_empty() {
                session.read(rest, &cancel)?;
            }
            let saved = session.checkpoint()?;
            session.restore(&saved)?;
            let used = most.max(driver.used_memory()).saturating_sub(before);
            let ours = estimate.total() - estimate.overhead;
            let high = estimate.total() as f64 / used as f64 - 1.0;
            let passed = used <= estimate.total() && high <= TOO_HIGH;
            wrong += usize::from(!passed);
            let mib = |bytes: u64| bytes as f64 / f64::from(1 << 20);
            println!(
                "  {} {context} tokens: estimate {:.0} MiB, used {:.0} MiB, {:.1}% too high. Beyond our own buffers, the driver took {:.1} MiB",
                if passed { "ok   " } else { "WRONG" },
                mib(estimate.total()),
                mib(used),
                high * 100.0,
                mib(used) - mib(ours)
            );
        }
    }
    if wrong > 0 {
        return Err(format!("{wrong} estimates are wrong").into());
    }
    Ok(())
}
