//! How wide a batch gets, how much prompt one call reads, and in what order.
//!
//! Every assertion here is about the calls the model saw rather than about the
//! answers it gave, because the answers are identical under a scheduler that
//! batches and one that does not. What separates them is the width of a decode
//! step, the size of a prompt quantum, and whether a prompt is allowed to run
//! between two of somebody else's tokens.

mod common;

use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt as _;
use shiso_core::{SamplingParams, Seed, TokenId};
use shiso_server::scheduler::{GenerateRequest, SchedulerConfig};

use common::Call;

/// Argmax sampling, so a scripted spike in the logits row is what comes out.
fn argmax() -> SamplingParams {
    SamplingParams {
        temperature: 0.0,
        ..SamplingParams::neutral()
    }
}

/// A request over a prompt of `prompt` tokens.
fn request(prompt: usize, max_tokens: u32) -> GenerateRequest {
    GenerateRequest::new(
        Arc::from(vec![TokenId::new(1); prompt]),
        argmax(),
        Seed::new(7),
        max_tokens,
    )
}

/// Quanta small enough that a three-hundred-token prompt takes several of
/// them, and each a whole number of the prefill grid, which a quantum that
/// does not end its prompt always ends on.
fn cfg(max_num_seqs: usize) -> SchedulerConfig {
    SchedulerConfig {
        max_num_seqs,
        mixed_quantum: 64,
        solo_chunk: 128,
        ..SchedulerConfig::new()
    }
}

/// Reads a stream to its end and counts the events.
async fn drain(mut stream: shiso_ir::EventStream) -> usize {
    let mut seen = 0;
    while stream.next().await.is_some() {
        seen += 1;
    }
    seen
}

/// With nobody to starve there is no reason to read the prompt in small
/// pieces, and the widths are the two configured numbers rather than a third
/// one derived by accident.
#[tokio::test]
async fn a_lone_prompt_is_read_at_the_solo_width() {
    let (engine, join, audit) = common::scheduled_engine(vec![10, 11], cfg(2), None);
    drain(
        engine
            .generate(request(300, 4))
            .await
            .expect("the engine accepts the request"),
    )
    .await;

    assert_eq!(
        audit.prefill_chunks(),
        vec![128, 128, 44],
        "a three-hundred-token prompt is two solo chunks and their remainder"
    );

    drop(engine);
    join.join()
        .expect("the engine thread does not panic")
        .expect("the loop exits cleanly");
}

/// A prompt arriving beside a turn that is already streaming is read in pieces
/// small enough that the streaming turn never waits a whole prompt for its next
/// token.
#[tokio::test]
async fn a_prompt_read_beside_a_decoding_turn_is_read_in_quanta() {
    let gate = common::Gate::closed();
    let (engine, join, audit) =
        common::scheduled_engine(vec![10; 400], cfg(2), Some(Arc::clone(&gate)));

    let streaming = engine
        .generate(request(1, 300))
        .await
        .expect("the engine accepts the streaming request");
    let arriving = tokio::spawn({
        let engine = engine.clone();
        async move { engine.generate(request(300, 4)).await }
    });
    common::wait_for_live(&audit, &gate, 2).await;
    let arriving = arriving
        .await
        .expect("the second request is not cancelled")
        .expect("the engine accepts the second request");

    // Let the prompt be read one quantum per step, so the assertion is about
    // the widths the scheduler chose rather than about how far it got.
    for _ in 0..20 {
        gate.allow(1);
        tokio::time::sleep(Duration::from_millis(1)).await;
    }

    let quanta: Vec<usize> = audit
        .calls
        .lock()
        .iter()
        .filter_map(|call| match call {
            Call::Prefill { tokens, .. } => Some(*tokens),
            Call::Decode(_) | Call::PrefillMany { .. } => None,
        })
        .collect();
    assert!(
        quanta.len() > 2,
        "a three-hundred-token prompt beside a decoder takes several quanta: {quanta:?}"
    );
    assert!(
        quanta.iter().all(|tokens| *tokens <= 64),
        "no quantum is wider than the shared cap: {quanta:?}"
    );

    gate.open();
    drop(streaming);
    drop(arriving);
    drop(engine);
    join.join()
        .expect("the engine thread does not panic")
        .expect("the loop exits cleanly");
}

/// The fairness rule, read off the call log: once anything is decoding, no two
/// prompt quanta run back to back. A scheduler that read a whole prompt while a
/// turn was streaming would show two adjacent quanta here, and its client would
/// see a gap in the stream.
#[tokio::test]
async fn no_two_prompt_quanta_run_between_a_sequences_decode_steps() {
    let gate = common::Gate::closed();
    let (engine, join, audit) =
        common::scheduled_engine(vec![10; 400], cfg(3), Some(Arc::clone(&gate)));

    let streaming = engine
        .generate(request(1, 300))
        .await
        .expect("the engine accepts the streaming request");
    let queued: Vec<_> = (0..2)
        .map(|_| {
            let engine = engine.clone();
            tokio::spawn(async move { engine.generate(request(300, 4)).await })
        })
        .collect();
    common::wait_for_live(&audit, &gate, 3).await;
    let mut streams = vec![streaming];
    for task in queued {
        streams.push(
            task.await
                .expect("a queued request is not cancelled")
                .expect("the engine accepts it"),
        );
    }
    for _ in 0..40 {
        gate.allow(1);
        tokio::time::sleep(Duration::from_millis(1)).await;
    }

    let calls = audit.calls.lock().clone();
    let first_decode = calls
        .iter()
        .position(|call| matches!(call, Call::Decode(_)))
        .expect("something decoded");
    for pair in calls[first_decode..].windows(2) {
        assert!(
            !matches!(
                (pair[0], pair[1]),
                (Call::Prefill { .. }, Call::Prefill { .. })
            ),
            "a decoding sequence gets a step between two prompt quanta: {calls:?}"
        );
    }

    gate.open();
    drop(streams);
    drop(engine);
    join.join()
        .expect("the engine thread does not panic")
        .expect("the loop exits cleanly");
}

/// The resident bound is what makes a batch's width predictable, and it is
/// enforced by the slot table rather than by a counter beside it - so a third
/// request waits for a seat instead of widening the batch.
#[tokio::test]
async fn no_decode_step_is_wider_than_the_resident_bound() {
    let (engine, join, audit) = common::scheduled_engine(vec![10; 8], cfg(2), None);
    let mut tasks = Vec::new();
    for _ in 0..3 {
        let engine = engine.clone();
        tasks.push(tokio::spawn(async move {
            let stream = engine
                .generate(request(4, 6))
                .await
                .expect("the engine accepts the request");
            drain(stream).await
        }));
    }
    for task in tasks {
        assert!(
            task.await.expect("a turn is not cancelled") > 0,
            "every request produced a turn"
        );
    }

    let widths = audit.decode_widths();
    assert!(
        widths.iter().all(|width| *width <= 2),
        "the resident bound is two, so no step covers three: {widths:?}"
    );

    drop(engine);
    join.join()
        .expect("the engine thread does not panic")
        .expect("the loop exits cleanly");
    assert_eq!(
        audit.opens.load(std::sync::atomic::Ordering::Relaxed),
        3,
        "all three were served, one after another where they did not fit"
    );
    assert_eq!(audit.closes.load(std::sync::atomic::Ordering::Relaxed), 3);
}

/// Starts an engine whose fake model opts into batched generation prefill
/// (`supports_batched_gen_prefill() == true`) and carries a decision head.
fn batched_gen_engine(
    cfg: SchedulerConfig,
    gate: Arc<common::Gate>,
) -> (
    shiso_server::scheduler::EngineHandle,
    std::thread::JoinHandle<Result<(), shiso_server::scheduler::EngineFailure>>,
    Arc<common::Audit>,
) {
    let backend: Arc<dyn shiso_core::Backend> = common::FakeBackend::new();
    let (model, audit) = common::FakeModel::new(&backend, vec![10; 200]);
    let model = model
        .with_gate(gate)
        .with_batched_gen_prefill()
        .with_keyed_rows()
        .with_decision_head();
    let (engine, join) = shiso_server::scheduler::spawn_engine_configured(
        backend,
        Box::new(model),
        None,
        "fake-model",
        common::CAPACITY,
        cfg,
    );
    (engine, join, audit)
}

/// Builds a synthetic decision request over `prompt_len` tokens with two
/// questions so `DecisionHead::decide` verifies every token was captured alone.
fn decision_request(prompt_len: usize) -> shiso_server::scheduler::ScoreRequest {
    let prompt: Vec<TokenId> = (0..prompt_len)
        .map(|i| TokenId::new(u32::try_from(1 + (i % 40)).unwrap_or(1)))
        .collect();
    let questions: Arc<[shiso_core::DecisionQuestion]> = Arc::from(vec![
        shiso_core::DecisionQuestion {
            kind: 0,
            span: 0..2,
            options: vec![2..3, 3..4],
        },
        shiso_core::DecisionQuestion {
            kind: 1,
            span: 0..3,
            options: vec![3..4, 4..5, 5..6],
        },
    ]);
    shiso_server::scheduler::ScoreRequest::decision(Arc::from(prompt), questions)
}

/// Simultaneous generation prompts share both non-final (`prefill_chunk_many`)
/// and final (`prefill_last_many`) batched passes when the model opts in.
#[tokio::test]
async fn simultaneous_generation_prompts_share_batched_prefill_passes() {
    let gate = common::Gate::closed();
    let mut c = cfg(4);
    c.mixed_quantum = 128;
    c.solo_chunk = 256;
    let (engine, join, audit) = batched_gen_engine(c, Arc::clone(&gate));

    // Hold the engine in a decode step so both incoming generation prompts are
    // admitted together before their first prefill tick is planned.
    let holder = engine
        .generate(request(1, 20))
        .await
        .expect("holder admitted");
    gate.wait_for_arrivals(1).await;

    let g1 = tokio::spawn({
        let engine = engine.clone();
        async move {
            let stream = engine.generate(request(100, 3)).await.expect("g1 admitted");
            drain(stream).await
        }
    });
    common::wait_for_queued(&engine, 2).await;
    let g2 = tokio::spawn({
        let engine = engine.clone();
        async move {
            let stream = engine.generate(request(100, 3)).await.expect("g2 admitted");
            drain(stream).await
        }
    });
    common::wait_for_queued(&engine, 3).await;

    gate.open();
    assert!(drain(holder).await > 0);
    assert!(g1.await.expect("g1 finished") > 0);
    assert!(g2.await.expect("g2 finished") > 0);

    assert!(
        audit
            .batched_chunk_calls
            .load(std::sync::atomic::Ordering::Relaxed)
            >= 1,
        "long simultaneous prompts should share at least one prefill_chunk_many pass: {:?}",
        audit.calls.lock()
    );
    assert!(
        audit.batched_runs().contains(&2),
        "simultaneous generation prompts should batch together: {:?}",
        audit.calls.lock()
    );

    drop(engine);
    join.join()
        .expect("the engine thread does not panic")
        .expect("the loop exits cleanly");
}

/// A decision pass carries `fact.score == None` so it is excluded from score
/// batches; it must ALSO be excluded from batched generation prefill so it
/// reaches `finish_decision` instead of `start_decoding` (which would hang
/// waiting for a `ScoreOutcome` that is never sent).
#[tokio::test]
async fn decision_pass_beside_batched_generation_prompts_reaches_decision_head() {
    let expected_logits = vec![
        vec![common::decision_logit(0, 0), common::decision_logit(0, 1)],
        vec![
            common::decision_logit(1, 0),
            common::decision_logit(1, 1),
            common::decision_logit(1, 2),
        ],
    ];

    // Test both admission orderings:
    // - `decision_first = false`: [gen_lead, decision, gen_second] (decision is
    //   a non-lead slot behind a generation lead, so it would have been pulled
    //   into `run_gen_prefill_last_batch` without the guard).
    // - `decision_first = true`: [decision_lead, gen_first, gen_second]
    //   (decision is the lead slot and must run solo via `finish_decision`,
    //   after which the two generation prompts still batch together).
    for decision_first in [false, true] {
        let gate = common::Gate::closed();
        let mut c = cfg(4);
        c.mixed_quantum = 128;
        c.solo_chunk = 256;
        let (engine, join, audit) = batched_gen_engine(c, Arc::clone(&gate));

        let holder = engine
            .generate(request(1, 20))
            .await
            .expect("holder admitted");
        gate.wait_for_arrivals(1).await;

        let mut queued = 1u64;
        let spawn_gen = |engine: shiso_server::scheduler::EngineHandle| {
            tokio::spawn(async move {
                let stream = engine.generate(request(12, 3)).await.expect("gen admitted");
                drain(stream).await
            })
        };
        let spawn_dec = |engine: shiso_server::scheduler::EngineHandle| {
            tokio::spawn(async move { engine.score(decision_request(16)).await })
        };

        let (dec_task, gen1, gen2) = if decision_first {
            let d = spawn_dec(engine.clone());
            queued += 1;
            common::wait_for_queued(&engine, queued).await;
            let g1 = spawn_gen(engine.clone());
            queued += 1;
            common::wait_for_queued(&engine, queued).await;
            let g2 = spawn_gen(engine.clone());
            queued += 1;
            common::wait_for_queued(&engine, queued).await;
            (d, g1, g2)
        } else {
            let g1 = spawn_gen(engine.clone());
            queued += 1;
            common::wait_for_queued(&engine, queued).await;
            let d = spawn_dec(engine.clone());
            queued += 1;
            common::wait_for_queued(&engine, queued).await;
            let g2 = spawn_gen(engine.clone());
            queued += 1;
            common::wait_for_queued(&engine, queued).await;
            (d, g1, g2)
        };

        gate.open();

        let outcome = tokio::time::timeout(Duration::from_secs(5), dec_task)
            .await
            .expect("decision request must not hang")
            .expect("decision task did not panic")
            .expect("decision request answered cleanly");
        assert_eq!(outcome.label_logprobs, Vec::<f64>::new());
        assert_eq!(outcome.option_logits, expected_logits);

        assert!(drain(holder).await > 0);
        assert!(gen1.await.expect("gen1 finished") > 0);
        assert!(gen2.await.expect("gen2 finished") > 0);

        assert_eq!(
            audit.decisions.lock().as_slice(),
            &[common::DecisionNote {
                prompt_len: 16,
                read_alone: 16,
                read_batched: 0,
            }],
            "decision_first={decision_first}: decision must be read alone, never batched"
        );
        assert!(
            audit.batched_runs().contains(&2),
            "decision_first={decision_first}: simultaneous generation prompts should still batch: {:?}",
            audit.calls.lock()
        );

        drop(engine);
        join.join()
            .expect("the engine thread does not panic")
            .expect("the loop exits cleanly");
    }
}

/// A scoring request (including one whose `fact.score` is `None`, such as a
/// media-carrying unkeyed score or a plain score beside generation prompts)
/// must never be routed through `run_gen_prefill_last_batch`; it must finish
/// via `finish_scoring` with exact label logprobs while generation prompts
/// still complete and batch cleanly.
#[tokio::test]
async fn score_request_beside_batched_generation_prompts_reaches_scoring_terminus() {
    let gate = common::Gate::closed();
    let mut c = cfg(4);
    c.mixed_quantum = 128;
    c.solo_chunk = 256;
    let (engine, join, audit) = batched_gen_engine(c, Arc::clone(&gate));

    let holder = engine
        .generate(request(1, 20))
        .await
        .expect("holder admitted");
    gate.wait_for_arrivals(1).await;

    // Admit [gen1, score, gen2] together on the same tick.
    let g1 = tokio::spawn({
        let engine = engine.clone();
        async move {
            let stream = engine.generate(request(12, 3)).await.expect("g1 admitted");
            drain(stream).await
        }
    });
    common::wait_for_queued(&engine, 2).await;

    let score_last = 9u32;
    let score_task = tokio::spawn({
        let engine = engine.clone();
        async move {
            let prompt: Arc<[TokenId]> = Arc::from(vec![
                TokenId::new(2),
                TokenId::new(3),
                TokenId::new(score_last),
            ]);
            let labels: Arc<[TokenId]> = Arc::from(vec![TokenId::new(0), TokenId::new(1)]);
            engine
                .score(shiso_server::scheduler::ScoreRequest::new(prompt, labels))
                .await
        }
    });
    common::wait_for_queued(&engine, 3).await;

    let g2 = tokio::spawn({
        let engine = engine.clone();
        async move {
            let stream = engine.generate(request(12, 3)).await.expect("g2 admitted");
            drain(stream).await
        }
    });
    common::wait_for_queued(&engine, 4).await;

    gate.open();

    let outcome = tokio::time::timeout(Duration::from_secs(5), score_task)
        .await
        .expect("score request must not hang")
        .expect("score task did not panic")
        .expect("score request answered cleanly");

    let row = common::keyed_row(score_last);
    let max = row.iter().fold(f32::NEG_INFINITY, |a, b| a.max(*b));
    let norm = f64::from(max)
        + row
            .iter()
            .map(|v| (f64::from(*v) - f64::from(max)).exp())
            .sum::<f64>()
            .ln();
    assert_eq!(outcome.label_logprobs.len(), 2);
    for (idx, got) in outcome.label_logprobs.iter().enumerate() {
        let want = f64::from(row[idx]) - norm;
        assert!(
            (got - want).abs() < 1e-5,
            "label {idx}: got {got}, want {want}"
        );
    }

    assert!(drain(holder).await > 0);
    assert!(g1.await.expect("g1 finished") > 0);
    assert!(g2.await.expect("g2 finished") > 0);
    assert!(
        audit.batched_runs().contains(&2),
        "simultaneous generation prompts should still batch around the score: {:?}",
        audit.calls.lock()
    );

    drop(engine);
    join.join()
        .expect("the engine thread does not panic")
        .expect("the loop exits cleanly");
}
