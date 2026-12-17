//! The operations, defined on `varangian_core::Op`.
//!
//! Work is split so that every number is calculated by one thread in a fixed
//! order. The results therefore do not depend on the number of threads.

pub mod attention;
pub mod basic;
pub mod linear_attention;
