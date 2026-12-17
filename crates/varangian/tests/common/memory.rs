//! Tests of memory limits that every backend must pass.

use super::*;

/// `limited` makes a backend with a memory limit.
pub fn refuses_before_loading(limited: impl Fn(u64) -> Backend) {
    let plenty = limited(1 << 40);
    let need = open(Tiny::Plain).estimate(&plenty, CONTEXT).unwrap();
    assert_eq!(need.total(), need.weights + need.session + need.working + need.overhead);
    let smaller = open(Tiny::Plain).estimate(&plenty, CONTEXT / 2).unwrap();
    assert!(smaller.total() < need.total());

    let backend = limited(need.total() - 1);
    let options = LoadOptions::new(CONTEXT);
    // Had any weights been read, the cancelled token would have shown.
    options.cancel.cancel();
    let error = Model::load(open(Tiny::Plain), &backend, options).unwrap_err();
    let Error::OutOfMemory { needed, available } = error else { panic!("{error}") };
    assert_eq!((needed, available), (need.total(), need.total() - 1));
    assert_eq!(backend.memory().unwrap().available, need.total() - 1);

    // Exactly enough is enough.
    load(Tiny::Plain, &limited(need.total()));
}

pub fn gives_memory_back(limited: impl Fn(u64) -> Backend) {
    let need = open(Tiny::Plain).estimate(&limited(1 << 40), CONTEXT).unwrap();
    let one_more = need.session + need.working;
    let limit = need.total() + one_more + one_more / 2;
    let backend = limited(limit);
    let free = || backend.memory().unwrap().available;
    let model = load(Tiny::Plain, &backend);
    let loaded = free();
    assert!(limit - loaded <= need.total());

    // The first session was part of loading, the second is new, and a third
    // does not fit.
    let first = session(&model, CONTEXT);
    assert_eq!(free(), loaded);
    let second = session(&model, CONTEXT);
    let full = free();
    assert!(full < loaded);
    let third = model.session(SessionOptions { context_length: CONTEXT });
    assert!(matches!(third, Err(Error::OutOfMemory { .. })));
    assert_eq!(free(), full);

    drop(second);
    assert_eq!(free(), loaded);
    // A session keeps the model's memory in use.
    drop(model);
    assert_eq!(free(), loaded);
    drop(first);
    assert_eq!(free(), limit);
}

pub fn says_where_tensors_are(backend: &Backend) {
    let model = load(Tiny::Shared, backend);
    let placement = model.placement();
    assert!(placement.iter().any(|p| p.name == "blk.3.attn_q.weight" && p.bytes > 0));
    assert!(placement.iter().all(|p| p.device == backend.name()));
}
