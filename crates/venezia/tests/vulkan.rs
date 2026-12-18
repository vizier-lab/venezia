//! The public interface on a GPU.
#![cfg(feature = "vulkan")]
#![allow(clippy::unwrap_used, clippy::panic, reason = "this file is a test")]

mod common;

use common::*;
use venezia::{Backend, VulkanOptions};

fn limited(limit: u64) -> Backend {
    Backend::vulkan(VulkanOptions { memory_limit: Some(limit), ..VulkanOptions::default() })
        .unwrap()
}

fn gpu() -> Backend {
    Backend::vulkan(VulkanOptions::default()).unwrap()
}

macro_rules! on_the_gpu {
    ($($name:ident: $test:expr;)*) => {$(
        #[test]
        #[ignore = "needs a Vulkan GPU"]
        fn $name() {
            $test;
        }
    )*};
}

on_the_gpu! {
    streams_a_reply: common::streams_a_reply(&gpu());
    stops_at_the_limits: common::stops_at_the_limits(&gpu());
    refuses_bad_input: common::refuses_bad_input(&gpu());
    can_be_cancelled: common::can_be_cancelled(&gpu());
    stable_part_is_a_prefix: common::stable_part_is_a_prefix(&gpu());
    continues_like_a_full_reread: checkpoint::continues_like_a_full_reread(&gpu(), 0.005);
    outlives_its_session: checkpoint::outlives_its_session(&gpu());
    works_after_a_cancelled_reply: checkpoint::works_after_a_cancelled_reply(&gpu());
    refuses_what_does_not_match: checkpoint::refuses_what_does_not_match(&gpu());
    refuses_before_loading: memory::refuses_before_loading(limited);
    gives_memory_back: memory::gives_memory_back(limited);
    says_where_tensors_are: memory::says_where_tensors_are(&gpu());
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn a_missing_gpu_is_an_error() {
    let result = Backend::vulkan(VulkanOptions { device: Some(99), ..VulkanOptions::default() });
    let error = result.unwrap_err();
    assert!(matches!(&error, venezia::Error::Unsupported(m) if m.contains("0: ")), "{error}");
}
