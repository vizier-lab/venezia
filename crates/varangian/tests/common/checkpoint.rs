//! Tests of checkpoints that every backend must pass.

use super::*;

const FIRST: [u32; 9] = [5, 80, 3, 7, 200, 41, 41, 9, 100];

fn read(session: &mut Session, tokens: &[u32]) {
    session.read(tokens, &CancelToken::new()).unwrap();
}

/// `limit` is the largest difference from reading everything again.
pub fn continues_like_a_full_reread(backend: &Backend, limit: f64) {
    for kind in Tiny::ALL {
        let model = load(kind, backend);
        let mut s = session(&model, CONTEXT);
        read(&mut s, &FIRST);
        let saved = s.checkpoint().unwrap();
        assert_eq!(saved.position(), FIRST.len());
        let at_save = s.scores().unwrap().to_vec();
        // Something else happens in between.
        reply(&mut s, options(20, RANDOM));

        // Two ways to continue, in either order, in this session and another.
        let mut other = session(&model, 64);
        for branch in [&[1u32, 2, 3][..], &[90], &[1, 2, 3]] {
            let mut full = session(&model, CONTEXT);
            read(&mut full, &[&FIRST, branch].concat());
            let expected = full.scores().unwrap();
            for s in [&mut s, &mut other] {
                s.restore(&saved).unwrap();
                assert_eq!(s.position(), FIRST.len());
                assert_eq!(s.scores().unwrap(), at_save);
                read(s, branch);
                let e = testkit::score_error(s.scores().unwrap(), expected, expected.len());
                assert!(e <= limit, "{kind:?}: error {e:.2e}");
            }
        }
    }
}

pub fn outlives_its_session(backend: &Backend) {
    let model = load(Tiny::Shared, backend);
    let mut s = session(&model, CONTEXT);
    read(&mut s, &FIRST);
    let saved = s.checkpoint().unwrap();
    let expected = reply(&mut s, options(10, Sampling::Greedy));
    drop(s);
    let mut s = session(&model, CONTEXT);
    s.restore(&saved).unwrap();
    // The reply can start from the saved scores, without reading anything.
    assert_eq!(reply(&mut s, options(10, Sampling::Greedy)), expected);
}

pub fn works_after_a_cancelled_reply(backend: &Backend) {
    let model = load(Tiny::Shared, backend);
    let mut s = session(&model, CONTEXT);
    read(&mut s, &FIRST);
    let saved = s.checkpoint().unwrap();
    let cancel = CancelToken::new();
    let mut r = s
        .generate(GenerateOptions { max_tokens: 50, sampling: RANDOM, cancel: cancel.clone() })
        .unwrap();
    r.next_text().unwrap();
    cancel.cancel();
    while r.next_text().unwrap().is_some() {}
    drop(r);
    s.restore(&saved).unwrap();
    let expected = reply(&mut s, options(10, Sampling::Greedy));
    s.restore(&saved).unwrap();
    assert_eq!(reply(&mut s, options(10, Sampling::Greedy)), expected);
}

pub fn refuses_what_does_not_match(backend: &Backend) {
    let model = load(Tiny::Shared, backend);
    let mut s = session(&model, CONTEXT);
    assert!(s.checkpoint().is_err());
    read(&mut s, &FIRST);
    let saved = s.checkpoint().unwrap();
    assert!(saved.bytes() > 0);

    let other_model = load(Tiny::Shared, backend);
    let mut refused = [session(&other_model, CONTEXT), session(&model, FIRST.len() - 1)];
    for s in &mut refused {
        read(s, &[1, 2]);
        let before = s.scores().unwrap().to_vec();
        let error = s.restore(&saved).unwrap_err();
        assert!(matches!(error, Error::CheckpointMismatch(_)), "{error}");
        assert_eq!((s.position(), s.scores().unwrap()), (2, &before[..]));
        read(s, &[3]);
        let mut full =
            session(if s.context_length() == CONTEXT { &other_model } else { &model }, 8);
        read(&mut full, &[1, 2, 3]);
        let expected = full.scores().unwrap();
        let e = testkit::score_error(s.scores().unwrap(), expected, expected.len());
        assert!(e < 0.005, "error {e:.2e}");
    }
}
