//! A device and a model that exist entirely in host memory.
//!
//! Every test in this crate that needs a model needs one that answers a known
//! sequence and counts what was done to it, on a machine with no GPU. The same
//! shape of fake is used one crate down for the ownership contract; it is
//! duplicated rather than shared because a fake exported from a crate becomes
//! part of that crate's API and grows to serve every consumer of it.
//!
//! # Why the fake batches
//!
//! The scheduler's whole claim is that one forward pass serves several
//! sequences, and a fake that answered one row whatever it was asked would make
//! every batching assertion vacuous - the test would pass on a loop that ran the
//! sequences one after another. So `decode_batch` here returns exactly one row
//! per step, in step order, and each session advances its own cursor through the
//! script. A test that asserted on row order would fail if the coordinator ever
//! paired a row with the wrong sequence, which is the bug worth having a fake
//! for.
//!
//! # Why every call is written down
//!
//! Fairness and residency are claims about the *order and the width* of calls,
//! not about their results. [`Audit::calls`] is that order, and it is the only
//! way a test can say "no prompt quantum ran between two of this sequence's
//! decode steps" without reaching inside the coordinator.

#![allow(
    dead_code,
    reason = "one harness serves every integration test here, and no single test uses all of it"
)]

use std::collections::{HashMap, VecDeque};
pub(crate) mod wer;
use std::io;
use std::num::NonZeroU64;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use base64::Engine as _;
use parking_lot::{Condvar, Mutex};
use shiso_core::{
    Backend, CoreError, CoreResult, DecisionModel, DecisionQuestion, DecodeStep, DeviceBuffer,
    DeviceView, KernelRef, LaunchArgs, LaunchKey, LaunchSample, Logits, Model, ModelInfo, Profiler,
    PromptRun, RawBuffer, SessionId, StopTokens, TokenId, alloc,
};
use shiso_engine::PersistRefusal;
use shiso_engine::Reason;
use shiso_engine::ckpt::{Checkpointed, CkptConfig, ResumeInfo, ResumeSource, SaveOutcome};
use shiso_server::scheduler::{
    EngineFailure, EngineHandle, SchedulerConfig, spawn_engine, spawn_engine_configured,
    spawn_engine_with_checkpoints,
};
use shiso_server::tokenizer::Vocabulary;

/// A vocabulary small enough that a logits row is a handful of bytes.
const VOCAB: u32 = 64;

/// The id that ends a turn.
///
/// Not exported: a scripted model runs out of script and ends its turn by
/// itself, so no test has to name this, and one that did would be asserting on
/// the fake rather than on the server.
pub(crate) const EOS: u32 = 63;

/// Tokens one fake session may hold.
pub(crate) const CAPACITY: u32 = 256;

/// Rows the fake's logits buffer can hold, which bounds the batch it can answer.
const MAX_ROWS: u32 = 16;

/// A device that is a map of byte vectors.
#[derive(Debug, Default)]
pub(crate) struct FakeBackend {
    allocations: Mutex<HashMap<u64, Vec<u8>>>,
    next_id: AtomicU64,
    /// `Some` for a device that can time launches; the inner `Option` is the
    /// open region's samples.
    profiler: Option<Mutex<Option<Vec<LaunchSample>>>>,
}

impl FakeBackend {
    /// A device with nothing allocated on it.
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// A device that can time launches: every `run` inside a region is one
    /// sample of one nanosecond.
    pub(crate) fn profiling() -> Arc<Self> {
        Arc::new(Self {
            profiler: Some(Mutex::new(None)),
            ..Self::default()
        })
    }

    fn fail(op: &'static str, detail: String) -> CoreError {
        CoreError::Backend {
            backend: "fake",
            op,
            source: Box::new(io::Error::other(detail)),
        }
    }

    fn range_of(
        &self,
        view: DeviceView<'_>,
        len: u64,
        op: &'static str,
    ) -> CoreResult<Range<usize>> {
        let start = usize::try_from(view.offset())
            .map_err(|_| Self::fail(op, "offset too large".to_owned()))?;
        let width =
            usize::try_from(len).map_err(|_| Self::fail(op, "length too large".to_owned()))?;
        let table = self.allocations.lock();
        let buffer = table
            .get(&view.id().get())
            .ok_or_else(|| Self::fail(op, format!("no live allocation {}", view.id())))?;
        let end = start
            .checked_add(width)
            .ok_or_else(|| Self::fail(op, "range overflows".to_owned()))?;
        if end > buffer.len() {
            return Err(CoreError::OutOfBounds {
                offset: view.offset(),
                len,
                buffer_bytes: buffer.len() as u64,
            });
        }
        Ok(start..end)
    }
}

impl Backend for FakeBackend {
    fn backend_name(&self) -> &'static str {
        "fake"
    }

    fn alloc_raw(&self, bytes: u64) -> CoreResult<RawBuffer> {
        let width = usize::try_from(bytes)
            .map_err(|_| Self::fail("alloc_raw", format!("{bytes} bytes do not fit")))?;
        let id = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        let id = NonZeroU64::new(id)
            .ok_or_else(|| Self::fail("alloc_raw", "id space exhausted".to_owned()))?;
        self.allocations.lock().insert(id.get(), vec![0u8; width]);
        Ok(RawBuffer::new(id, bytes))
    }

    fn free_raw(&self, raw: RawBuffer) -> CoreResult<()> {
        if self.allocations.lock().remove(&raw.id().get()).is_some() {
            return Ok(());
        }
        Err(Self::fail(
            "free_raw",
            format!("{} was already free", raw.id()),
        ))
    }

    fn copy_h2d(&self, dst: DeviceView<'_>, src: &[u8]) -> CoreResult<()> {
        let range = self.range_of(dst, src.len() as u64, "copy_h2d")?;
        let mut table = self.allocations.lock();
        let buffer = table
            .get_mut(&dst.id().get())
            .ok_or_else(|| Self::fail("copy_h2d", "the allocation vanished".to_owned()))?;
        buffer[range].copy_from_slice(src);
        Ok(())
    }

    fn copy_d2h(&self, src: DeviceView<'_>, dst: &mut [u8]) -> CoreResult<()> {
        let range = self.range_of(src, dst.len() as u64, "copy_d2h")?;
        let table = self.allocations.lock();
        let buffer = table
            .get(&src.id().get())
            .ok_or_else(|| Self::fail("copy_d2h", "the allocation vanished".to_owned()))?;
        dst.copy_from_slice(&buffer[range]);
        Ok(())
    }

    fn copy_d2d(&self, dst: DeviceView<'_>, src: DeviceView<'_>) -> CoreResult<()> {
        let source = self.range_of(src, src.len(), "copy_d2d")?;
        let copied = {
            let table = self.allocations.lock();
            let buffer = table
                .get(&src.id().get())
                .ok_or_else(|| Self::fail("copy_d2d", "the allocation vanished".to_owned()))?;
            buffer[source].to_vec()
        };
        let target = self.range_of(dst, dst.len(), "copy_d2d")?;
        let mut table = self.allocations.lock();
        let buffer = table
            .get_mut(&dst.id().get())
            .ok_or_else(|| Self::fail("copy_d2d", "the allocation vanished".to_owned()))?;
        buffer[target].copy_from_slice(&copied);
        Ok(())
    }

    fn run(&self, kernel: KernelRef, args: &LaunchArgs<'_>) -> CoreResult<()> {
        if let Some(region) = self.profiler.as_ref()
            && let Some(samples) = region.lock().as_mut()
        {
            samples.push(LaunchSample {
                key: LaunchKey {
                    entry: kernel.entry,
                    consts: kernel.consts,
                    grid: args.grid,
                    block: args.block,
                },
                gpu_ns: 1,
            });
        }
        Ok(())
    }

    fn sync(&self) -> CoreResult<()> {
        Ok(())
    }

    fn as_profiler(&self) -> Option<&dyn Profiler> {
        self.profiler.as_ref()?;
        Some(self)
    }
}

impl Profiler for FakeBackend {
    fn start(&self) -> CoreResult<()> {
        let region = self
            .profiler
            .as_ref()
            .ok_or_else(|| Self::fail("profile", "this fake cannot time launches".to_owned()))?;
        let mut open = region.lock();
        if open.is_some() {
            return Err(Self::fail("profile", "a region is already open".to_owned()));
        }
        *open = Some(Vec::new());
        Ok(())
    }

    fn stop(&self) -> CoreResult<Vec<LaunchSample>> {
        self.profiler
            .as_ref()
            .and_then(|region| region.lock().take())
            .ok_or_else(|| Self::fail("profile", "no region is open".to_owned()))
    }
}

/// One call the model was asked to make.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Call {
    /// A batched decode step over this many sequences.
    Decode(usize),
    /// A prompt quantum of this many tokens.
    Prefill {
        /// Tokens the quantum covered.
        tokens: usize,
        /// Whether it was the chunk that produces logits.
        last: bool,
    },
    /// A batched prompt pass over this many runs and tokens.
    PrefillMany {
        /// Runs the pass carried.
        runs: usize,
        /// Tokens across every run.
        tokens: usize,
    },
}

/// One offer to the checkpoint tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SaveNote {
    /// Positions the session had run when it was offered.
    pub(crate) tokens: usize,
    /// Why the coordinator said it was storing it.
    pub(crate) reason: Reason,
}

/// Everything a test can still observe about a model that has been moved onto
/// the engine thread.
#[derive(Debug, Default)]
pub(crate) struct Audit {
    /// Explicit teardowns. An `Arc` of its own so that the older entry point can
    /// hand a test just this counter without the rest.
    pub(crate) teardowns: Arc<AtomicU64>,
    /// Sessions opened.
    pub(crate) opens: AtomicU64,
    /// Sessions closed.
    pub(crate) closes: AtomicU64,
    /// Sessions the model believes are open right now.
    pub(crate) live: Mutex<Vec<SessionId>>,
    /// Every call, in order.
    pub(crate) calls: Mutex<Vec<Call>>,
    /// Frontiers the coordinator offered to the checkpoint tier.
    pub(crate) saves: Mutex<Vec<SaveNote>>,
    /// Resumes the coordinator asked for, by prompt length.
    pub(crate) resumes: Mutex<Vec<usize>>,
    /// Message boundaries the coordinator handed over, per session, in order.
    pub(crate) hints: Mutex<Vec<Vec<u32>>>,
    /// Every prompt chunk the model was asked to read, whole: one entry per
    /// `prefill_chunk`/`prefill_last`, the chunk's ids in order. A scoring
    /// test asserts the exact ids the prompt was read with; a decode step
    /// reads no prompt and adds nothing here.
    pub(crate) prefill_prompts: Mutex<Vec<Vec<u32>>>,
    /// Shutdown sweeps.
    pub(crate) sweeps: AtomicU64,
    /// Batched prompt passes the fake refused.
    pub(crate) batch_refusals: AtomicU64,
    /// Non-final batched prompt chunk passes (`prefill_chunk_many`).
    pub(crate) batched_chunk_calls: AtomicU64,
    /// Every decision the fake's head answered, in order.
    pub(crate) decisions: Mutex<Vec<DecisionNote>>,
}

/// What a fake decision head saw of one decision pass when it answered it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DecisionNote {
    /// Tokens of the prompt the head was asked to answer over.
    pub(crate) prompt_len: usize,
    /// Prompt rows the session read alone, through `prefill_chunk` and
    /// `prefill_last`, after the capture began.
    pub(crate) read_alone: usize,
    /// Prompt rows it read as one run of a batched prompt pass.
    pub(crate) read_batched: usize,
}

/// The option logit a fake decision head answers option `option` of a
/// question of kind `kind` with: a function of the two alone, so a test
/// computes the answer it expects.
pub(crate) fn decision_logit(kind: u32, option: usize) -> f32 {
    f32::from(u16::try_from(kind * 10).unwrap_or(0)) + f32::from(u8::try_from(option).unwrap_or(0))
}

impl Audit {
    /// The widths of every batched decode step, in order.
    pub(crate) fn decode_widths(&self) -> Vec<usize> {
        self.calls
            .lock()
            .iter()
            .filter_map(|call| match call {
                Call::Decode(width) => Some(*width),
                Call::Prefill { .. } | Call::PrefillMany { .. } => None,
            })
            .collect()
    }

    /// The token counts of every prompt quantum, in order.
    pub(crate) fn prefill_chunks(&self) -> Vec<usize> {
        self.calls
            .lock()
            .iter()
            .filter_map(|call| match call {
                Call::Prefill { tokens, .. } => Some(*tokens),
                Call::Decode(_) | Call::PrefillMany { .. } => None,
            })
            .collect()
    }

    /// The run counts of every batched prompt pass, in order.
    pub(crate) fn batched_runs(&self) -> Vec<usize> {
        self.calls
            .lock()
            .iter()
            .filter_map(|call| match call {
                Call::PrefillMany { runs, .. } => Some(*runs),
                _ => None,
            })
            .collect()
    }

    /// The widest batch any one step covered.
    pub(crate) fn widest_batch(&self) -> usize {
        self.decode_widths().into_iter().max().unwrap_or(0)
    }
}

/// A latch the model waits on, so a test can hold the engine thread still.
///
/// Permits rather than a flag: a test that needs the coordinator to get exactly
/// so far and no further cannot express that with "open" and "closed", and a
/// sleep long enough to stand in for it is the thing that makes a suite flaky on
/// a loaded machine.
#[derive(Debug)]
pub(crate) struct Gate {
    permits: Mutex<u64>,
    ready: Condvar,
    /// Calls that have reached the gate, whether or not they passed it.
    arrived: AtomicU64,
}

impl Gate {
    /// A gate nothing may pass until a test says so.
    pub(crate) fn closed() -> Arc<Self> {
        Arc::new(Self {
            permits: Mutex::new(0),
            ready: Condvar::new(),
            arrived: AtomicU64::new(0),
        })
    }

    /// Lets `count` more calls through.
    pub(crate) fn allow(&self, count: u64) {
        let mut permits = self.permits.lock();
        *permits = permits.saturating_add(count);
        self.ready.notify_all();
    }

    /// Lets everything through from now on.
    pub(crate) fn open(&self) {
        let mut permits = self.permits.lock();
        *permits = u64::MAX;
        self.ready.notify_all();
    }

    /// Waits until `want` calls have reached the gate: a closed gate is then
    /// holding the engine thread inside the last of them, past the plan of
    /// its tick, rather than somewhere before it.
    pub(crate) async fn wait_for_arrivals(&self, want: u64) {
        for _ in 0..2_000 {
            if self.arrived.load(Ordering::Acquire) >= want {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }
        panic!(
            "only {} of {want} calls reached the gate",
            self.arrived.load(Ordering::Acquire)
        );
    }

    /// Blocks until a permit is available and takes one.
    fn pass(&self) {
        self.arrived.fetch_add(1, Ordering::Release);
        let mut permits = self.permits.lock();
        while *permits == 0 {
            self.ready.wait(&mut permits);
        }
        if *permits != u64::MAX {
            *permits -= 1;
        }
    }
}

/// A model that answers a scripted sequence.
///
/// The script is written into the logits row as a spike at the scripted id, so
/// the real sampler picks it: the test then exercises the sampling path rather
/// than bypassing it, and a change that breaks argmax fails here too.
#[derive(Debug)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "test double with independent feature toggles for scripted model behavior"
)]
pub(crate) struct FakeModel {
    info: ModelInfo,
    backend: Arc<dyn Backend>,
    logits: Option<DeviceBuffer>,
    script: Vec<u32>,
    /// Whole logits rows to answer prefills with, in order: `prefill_last`
    /// pops the front row and writes it verbatim instead of scripting a
    /// spike. A scoring test scripts the exact row whose label log-probabilities
    /// it will assert on; the queue is per-model, matching the scripted-answer
    /// convention that every session reads the same script.
    prefill_rows: VecDeque<Vec<f32>>,
    /// How far through the script each session is. Per session rather than
    /// global, so two sequences in one batch answer independently and a test can
    /// tell "row `i` belongs to `steps[i]`" from "every row is the same".
    cursors: HashMap<SessionId, usize>,
    open: Vec<SessionId>,
    next_session: NonZeroU64,
    audit: Arc<Audit>,
    gate: Option<Arc<Gate>>,
    /// Whether it answers a batched prompt pass rather than refusing one.
    batched: bool,
    /// Whether it answers every prompt with [`keyed_row`] of its last token.
    keyed: bool,
    /// How its batched prompt passes misbehave.
    fault: BatchFault,
    /// Batched prompt passes it has been asked for, refused or not.
    batch_calls: u32,
    /// Whether it carries a decision head.
    decision_head: bool,
    /// Whether it opts into batched generation prefill (`supports_batched_gen_prefill`).
    batched_gen: bool,
    /// The prompt rows each session the head is capturing has read since
    /// the capture began: alone, and in batched passes.
    captures: HashMap<SessionId, (usize, usize)>,
    /// Where decode steps write their device picks, and how far past the
    /// scripted id each pick lands; see [`FakeModel::with_picks`].
    picks: Option<(DeviceBuffer, u32)>,
}

/// How a fake's batched prompt pass misbehaves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum BatchFault {
    /// It answers every pass.
    #[default]
    Never,
    /// Its first pass fails as a device would, after reading.
    FailFirst,
    /// Its second pass is refused as a call it cannot read, after the first
    /// was answered.
    RefuseSecond,
    /// Its first pass hands back one row fewer than it had runs, so the last
    /// run's row cannot be read back.
    ShortFirst,
}

/// The row a keyed fake answers a prompt with: a function of the prompt's last
/// token alone, so a test computes every answer whatever order the scheduler
/// read the prompts in.
pub(crate) fn keyed_row(last: u32) -> Vec<f32> {
    (0..VOCAB)
        .map(|i| f32::from(u8::try_from((i + last) % 7).unwrap_or(0)) * 0.5)
        .collect()
}

impl FakeModel {
    /// A model that will answer `script` to every session, then end its turn.
    pub(crate) fn new(backend: &Arc<dyn Backend>, script: Vec<u32>) -> (Self, Arc<Audit>) {
        let info = ModelInfo {
            context_capacity: CAPACITY,
            vocab: VOCAB,
            hidden: 8,
            n_layers: 2,
            stop_tokens: StopTokens::one(TokenId::new(EOS)),
        };
        let logits = alloc(backend, info.logits_row_bytes() * u64::from(MAX_ROWS))
            .expect("a logits block allocates");
        let audit = Arc::new(Audit::default());
        (
            Self {
                info,
                backend: Arc::clone(backend),
                logits: Some(logits),
                script,
                prefill_rows: VecDeque::new(),
                cursors: HashMap::new(),
                open: Vec::new(),
                next_session: NonZeroU64::MIN,
                audit: Arc::clone(&audit),
                gate: None,
                batched: false,
                keyed: false,
                fault: BatchFault::Never,
                batch_calls: 0,
                decision_head: false,
                batched_gen: false,
                captures: HashMap::new(),
                picks: None,
            },
            audit,
        )
    }

    /// The same model, handing every decode step's block out with a device
    /// pick per row: the row's scripted id moved `offset` places along.
    ///
    /// An offset of zero is the honest pick, the argmax of the row the step
    /// wrote. Any other offset is a pick that disagrees with its row, which
    /// is what lets a test see which of the two a token was drawn from.
    pub(crate) fn with_picks(mut self, offset: u32) -> Self {
        let picks = alloc(&self.backend, u64::from(MAX_ROWS) * 4).expect("a picks block allocates");
        self.picks = Some((picks, offset));
        self
    }

    /// The same model, answering the next `rows.len()` prefills with these
    /// whole logits rows, in order, before falling back to the script.
    pub(crate) fn with_prefill_rows(mut self, rows: Vec<Vec<f32>>) -> Self {
        self.prefill_rows = VecDeque::from(rows);
        self
    }

    /// The same model, held still by `gate` on every decode step.
    pub(crate) fn with_gate(mut self, gate: Arc<Gate>) -> Self {
        self.gate = Some(gate);
        self
    }

    /// The same model, answering batched prompt passes.
    pub(crate) const fn with_batched_prefill(mut self) -> Self {
        self.batched = true;
        self
    }

    /// The same model, opting into batched generation prefill (`prefill_chunk_many`
    /// and `prefill_last_many` for simultaneous generation prompts).
    pub(crate) const fn with_batched_gen_prefill(mut self) -> Self {
        self.batched = true;
        self.batched_gen = true;
        self
    }

    /// The same model, its batched prompt passes misbehaving as `fault` says.
    pub(crate) const fn with_batch_fault(mut self, fault: BatchFault) -> Self {
        self.fault = fault;
        self
    }

    /// The same model, answering every prompt with [`keyed_row`].
    pub(crate) const fn with_keyed_rows(mut self) -> Self {
        self.keyed = true;
        self
    }

    /// The same model, carrying a decision head that answers with
    /// [`decision_logit`] and refuses a pass whose captured rows do not cover
    /// its prompt, as the real head does.
    pub(crate) const fn with_decision_head(mut self) -> Self {
        self.decision_head = true;
        self
    }

    /// Counts `tokens` prompt rows `session` read toward its capture, when
    /// one is running.
    fn capture(&mut self, session: SessionId, tokens: usize, batched: bool) {
        if let Some((alone, together)) = self.captures.get_mut(&session) {
            if batched {
                *together += tokens;
            } else {
                *alone += tokens;
            }
        }
    }

    /// Writes the row a prompt ending in `tokens` answers into logits row
    /// `row_index`: keyed, scripted, or the session's next scripted spike.
    fn answer_prompt(
        &mut self,
        session: SessionId,
        tokens: &[TokenId],
        row_index: u32,
    ) -> CoreResult<()> {
        if self.keyed {
            let last = tokens.last().map_or(0, |token| token.get());
            return self.write_explicit_row(&keyed_row(last), row_index);
        }
        // A scripted row answers verbatim - it is what a scoring test reads
        // back - and only once: the queue drains and the script's spikes take
        // over, so a test that scripted one row for the score still gets
        // scripted answers from every later prefill.
        match self.prefill_rows.pop_front() {
            Some(row) => self.write_explicit_row(&row, row_index),
            None => self.write_row(session, row_index),
        }
    }

    /// Writes one session's next scripted token into `row`, and its pick
    /// beside it when the model hands picks out.
    fn write_row(&mut self, session: SessionId, row: u32) -> CoreResult<()> {
        let at = self.cursors.entry(session).or_insert(0);
        let token = self.script.get(*at).copied().unwrap_or(EOS);
        *at += 1;
        if let Some((picks, offset)) = self.picks.as_ref() {
            let pick = i32::try_from((token + offset) % VOCAB).unwrap_or(0);
            self.backend
                .copy_h2d(picks.slice(u64::from(row) * 4, 4)?, &pick.to_le_bytes())?;
        }
        let width = usize::try_from(VOCAB).expect("a small vocabulary fits a host index");
        let mut scores = vec![0f32; width];
        if let Some(slot) = scores.get_mut(usize::try_from(token).unwrap_or(0)) {
            *slot = 1.0;
        }
        let bytes: Vec<u8> = scores.iter().flat_map(|v| v.to_le_bytes()).collect();
        let buffer = self.logits.as_ref().ok_or(CoreError::Backend {
            backend: "fake",
            op: "write_row",
            source: Box::new(io::Error::other("teardown released the logits row")),
        })?;
        let offset = u64::from(row) * self.info.logits_row_bytes();
        self.backend
            .copy_h2d(buffer.slice(offset, bytes.len() as u64)?, &bytes)
    }

    /// Writes `row` verbatim into logits row `row_index`, through the same
    /// host-to-device copy a scripted spike takes.
    fn write_explicit_row(&self, row: &[f32], row_index: u32) -> CoreResult<()> {
        let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
        let buffer = self.logits.as_ref().ok_or(CoreError::Backend {
            backend: "fake",
            op: "write_explicit_row",
            source: Box::new(io::Error::other("teardown released the logits row")),
        })?;
        let offset = u64::from(row_index) * self.info.logits_row_bytes();
        self.backend
            .copy_h2d(buffer.slice(offset, bytes.len() as u64)?, &bytes)
    }

    /// The first `rows` rows, as a borrowed logits block.
    fn block(&self, rows: u32) -> CoreResult<Logits<'_>> {
        let buffer = self.logits.as_ref().ok_or(CoreError::Backend {
            backend: "fake",
            op: "block",
            source: Box::new(io::Error::other("teardown released the logits row")),
        })?;
        Logits::new(
            buffer.slice(0, self.info.logits_row_bytes() * u64::from(rows))?,
            rows,
            self.info.vocab,
        )
    }
}

/// Deterministic synthetic logits row for `FakeModel` prompt-logprobs tests:
/// rank 1 is `(tok + 1) % vocab` (logit 5.0), rank 2 is `(tok + 2) % vocab`
/// (logit 3.0), and every other vocabulary entry decreases monotonically.
fn fake_prompt_logits_row(vocab: usize, tok: TokenId) -> Vec<f32> {
    let base = usize::try_from(tok.get()).unwrap_or(0);
    let r1 = (base + 1) % vocab;
    let r2 = (base + 2) % vocab;
    (0..vocab)
        .map(|v| {
            if v == r1 {
                5.0
            } else if v == r2 {
                3.0
            } else {
                #[expect(clippy::cast_precision_loss, reason = "test vocab is small (<= 64)")]
                let dec = -(v as f32) * 0.01;
                dec
            }
        })
        .collect()
}

impl Model for FakeModel {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn open_session(&mut self) -> CoreResult<SessionId> {
        let session = SessionId::next(&mut self.next_session).ok_or(CoreError::Backend {
            backend: "fake",
            op: "open_session",
            source: Box::new(io::Error::other("session id space exhausted")),
        })?;
        self.open.push(session);
        self.audit.opens.fetch_add(1, Ordering::Relaxed);
        self.audit.live.lock().push(session);
        Ok(session)
    }

    fn close_session(&mut self, session: SessionId) -> CoreResult<()> {
        let Some(at) = self.open.iter().position(|held| *held == session) else {
            return Err(CoreError::UnknownSession(session));
        };
        self.open.remove(at);
        self.cursors.remove(&session);
        self.captures.remove(&session);
        self.audit.closes.fetch_add(1, Ordering::Relaxed);
        self.audit.live.lock().retain(|held| *held != session);
        Ok(())
    }

    fn prefill_chunk(&mut self, session: SessionId, tokens: &[TokenId]) -> CoreResult<()> {
        if !self.open.contains(&session) {
            return Err(CoreError::UnknownSession(session));
        }
        self.audit.calls.lock().push(Call::Prefill {
            tokens: tokens.len(),
            last: false,
        });
        self.capture(session, tokens.len(), false);
        self.audit
            .prefill_prompts
            .lock()
            .push(tokens.iter().map(|t| t.get()).collect());
        Ok(())
    }

    fn prefill_last(&mut self, session: SessionId, tokens: &[TokenId]) -> CoreResult<Logits<'_>> {
        if !self.open.contains(&session) {
            return Err(CoreError::UnknownSession(session));
        }
        self.audit.calls.lock().push(Call::Prefill {
            tokens: tokens.len(),
            last: true,
        });
        self.capture(session, tokens.len(), false);
        self.audit
            .prefill_prompts
            .lock()
            .push(tokens.iter().map(|t| t.get()).collect());
        self.answer_prompt(session, tokens, 0)?;
        self.block(1)
    }

    fn prefill_chunk_logprobs(
        &mut self,
        session: SessionId,
        tokens: &[TokenId],
        next_tokens: &[TokenId],
        top_k: u32,
        out: &mut Vec<shiso_core::PromptPositionLogprobs>,
    ) -> CoreResult<()> {
        if tokens.len() != next_tokens.len() {
            return Err(CoreError::ShapeMismatch {
                field: "prompt_logprobs next_tokens",
                expected: tokens.len() as u64,
                got: next_tokens.len() as u64,
            });
        }
        self.prefill_chunk(session, tokens)?;
        let vocab = self.info.vocab as usize;
        for (&tok, &next) in tokens.iter().zip(next_tokens) {
            let row = fake_prompt_logits_row(vocab, tok);
            out.push(shiso_engine::logprobs::extract_prompt_position_logprobs(
                &row, next, top_k,
            ));
        }
        Ok(())
    }

    fn prefill_last_logprobs(
        &mut self,
        session: SessionId,
        tokens: &[TokenId],
        top_k: u32,
        out: &mut Vec<shiso_core::PromptPositionLogprobs>,
    ) -> CoreResult<Logits<'_>> {
        let vocab = self.info.vocab as usize;
        for pair in tokens.windows(2) {
            let row = fake_prompt_logits_row(vocab, pair[0]);
            out.push(shiso_engine::logprobs::extract_prompt_position_logprobs(
                &row, pair[1], top_k,
            ));
        }
        self.prefill_last(session, tokens)
    }

    fn supports_batched_gen_prefill(&self) -> bool {
        self.batched_gen
    }

    fn prefill_chunk_many(&mut self, runs: &[PromptRun<'_>]) -> CoreResult<()> {
        if !self.batched_gen {
            self.audit.batch_refusals.fetch_add(1, Ordering::Relaxed);
            return Err(CoreError::Unsupported {
                what: shiso_core::NO_BATCHED_PROMPT_PASS,
                backend: "fake",
            });
        }
        if runs.is_empty() || runs.len() > usize::try_from(MAX_ROWS).unwrap_or(usize::MAX) {
            return Err(CoreError::Unsupported {
                what: "a batch wider than the fake's logits block",
                backend: "fake",
            });
        }
        if let Some(run) = runs.iter().find(|run| !self.open.contains(&run.session)) {
            return Err(CoreError::UnknownSession(run.session));
        }
        self.audit
            .batched_chunk_calls
            .fetch_add(1, Ordering::Relaxed);
        self.audit.calls.lock().push(Call::PrefillMany {
            runs: runs.len(),
            tokens: runs.iter().map(|run| run.tokens.len()).sum(),
        });
        for run in runs {
            self.capture(run.session, run.tokens.len(), true);
            self.audit
                .prefill_prompts
                .lock()
                .push(run.tokens.iter().map(|t| t.get()).collect());
        }
        Ok(())
    }

    fn prefill_last_many(&mut self, runs: &[PromptRun<'_>]) -> CoreResult<Logits<'_>> {
        if !self.batched {
            self.audit.batch_refusals.fetch_add(1, Ordering::Relaxed);
            return Err(CoreError::Unsupported {
                what: shiso_core::NO_BATCHED_PROMPT_PASS,
                backend: "fake",
            });
        }
        let count = u32::try_from(runs.len()).unwrap_or(u32::MAX);
        if count == 0 || count > MAX_ROWS {
            return Err(CoreError::Unsupported {
                what: "a batch wider than the fake's logits block",
                backend: "fake",
            });
        }
        if let Some(run) = runs.iter().find(|run| !self.open.contains(&run.session)) {
            return Err(CoreError::UnknownSession(run.session));
        }
        self.batch_calls += 1;
        if self.fault == BatchFault::RefuseSecond && self.batch_calls == 2 {
            self.audit.batch_refusals.fetch_add(1, Ordering::Relaxed);
            return Err(CoreError::Unsupported {
                what: "a batched prompt pass this call cannot be read as",
                backend: "fake",
            });
        }
        self.audit.calls.lock().push(Call::PrefillMany {
            runs: runs.len(),
            tokens: runs.iter().map(|run| run.tokens.len()).sum(),
        });
        for (at, run) in (0_u32..).zip(runs) {
            self.capture(run.session, run.tokens.len(), true);
            self.audit
                .prefill_prompts
                .lock()
                .push(run.tokens.iter().map(|t| t.get()).collect());
            self.answer_prompt(run.session, run.tokens, at)?;
        }
        let first = self.batch_calls == 1;
        match self.fault {
            BatchFault::FailFirst if first => Err(CoreError::Backend {
                backend: "fake",
                op: "prefill_last_many",
                source: Box::new(io::Error::other("an injected device failure")),
            }),
            BatchFault::ShortFirst if first => self.block(count - 1),
            _ => self.block(count),
        }
    }

    fn decode_batch(&mut self, steps: &[DecodeStep]) -> CoreResult<Logits<'_>> {
        for step in steps {
            if !self.open.contains(&step.session) {
                return Err(CoreError::UnknownSession(step.session));
            }
        }
        if let Some(gate) = self.gate.clone() {
            gate.pass();
        }
        self.audit.calls.lock().push(Call::Decode(steps.len()));
        for (row, step) in steps.iter().enumerate() {
            let row = u32::try_from(row).unwrap_or(u32::MAX);
            self.write_row(step.session, row)?;
        }
        let rows = u32::try_from(steps.len()).unwrap_or(MAX_ROWS);
        let block = self.block(rows)?;
        match self.picks.as_ref() {
            Some((picks, _)) => block.with_picks(picks.slice(0, u64::from(rows) * 4)?),
            None => Ok(block),
        }
    }

    fn decision_mut(&mut self) -> Option<&mut dyn DecisionModel> {
        if self.decision_head { Some(self) } else { None }
    }

    fn teardown(&mut self) -> CoreResult<()> {
        self.audit.teardowns.fetch_add(1, Ordering::Relaxed);
        self.logits = None;
        Ok(())
    }
}

/// The fake head's layout: the state's characters, then one token per
/// question and one per option, each its own span, in the caller's order.
#[derive(Debug)]
pub(crate) struct FakeLayout;

impl shiso_core::DecisionLayout for FakeLayout {
    fn encode(
        &self,
        encoder: &dyn shiso_core::PromptEncoder,
        record: &shiso_core::DecisionRecord<'_>,
    ) -> Result<shiso_core::DecisionPrompt, shiso_core::DecisionLayoutError> {
        let mut tokens = encoder
            .encode(record.state, std::slice::from_ref(&(0..record.state.len())))
            .map_err(shiso_core::DecisionLayoutError::Encode)?;
        let mut questions = Vec::with_capacity(record.questions.len());
        let mut order = Vec::with_capacity(record.questions.len());
        for question in record.questions {
            let options = match &question.answer {
                shiso_core::SchemaAnswer::YesNo { .. } => 2,
                shiso_core::SchemaAnswer::Choice(options)
                | shiso_core::SchemaAnswer::Score(options) => options.len(),
            };
            let span = tokens.len()..tokens.len() + 1;
            tokens.push(TokenId::new(1));
            let options: Vec<_> = (0..options)
                .map(|_| {
                    tokens.push(TokenId::new(2));
                    tokens.len() - 1..tokens.len()
                })
                .collect();
            order.push((0..options.len()).collect());
            questions.push(DecisionQuestion {
                kind: 0,
                span,
                options,
            });
        }
        Ok(shiso_core::DecisionPrompt {
            tokens,
            questions,
            order,
        })
    }
}

/// The fake's decision head: it answers [`decision_logit`] for every option,
/// and only over a prompt whose every row its session read after the capture
/// began - the real head's refusal when a resume left rows unread.
impl DecisionModel for FakeModel {
    fn layout(&self) -> Arc<dyn shiso_core::DecisionLayout> {
        Arc::new(FakeLayout)
    }

    fn capture_hidden(&mut self, session: SessionId) -> CoreResult<()> {
        if !self.open.contains(&session) {
            return Err(CoreError::UnknownSession(session));
        }
        self.captures.insert(session, (0, 0));
        Ok(())
    }

    fn decide(
        &mut self,
        session: SessionId,
        prompt: &[TokenId],
        questions: &[DecisionQuestion],
    ) -> CoreResult<Vec<Vec<f32>>> {
        let (read_alone, read_batched) = self
            .captures
            .remove(&session)
            .ok_or(CoreError::UnknownSession(session))?;
        self.audit.decisions.lock().push(DecisionNote {
            prompt_len: prompt.len(),
            read_alone,
            read_batched,
        });
        if read_alone + read_batched != prompt.len() {
            return Err(CoreError::ShapeMismatch {
                field: "decision.captured_rows",
                expected: prompt.len() as u64,
                got: (read_alone + read_batched) as u64,
            });
        }
        Ok(questions
            .iter()
            .map(|question| {
                (0..question.options.len())
                    .map(|option| decision_logit(question.kind, option))
                    .collect()
            })
            .collect())
    }
}

/// The same model with a checkpoint tier that records what it was asked.
///
/// It resumes whatever `hit` says it should - nothing by default - and counts
/// the positions each session has run, which is what a save stores: the
/// session's own history, never a path the caller hands over.
#[derive(Debug)]
pub(crate) struct FakeCheckpointed {
    inner: FakeModel,
    enabled: bool,
    /// Positions each open session has run.
    written: HashMap<SessionId, usize>,
    /// How many prompt tokens a resume reports reusing, when it reports a hit.
    hit: Option<u32>,
}

impl FakeCheckpointed {
    /// A checkpointing model whose tier is already on.
    pub(crate) fn new(backend: &Arc<dyn Backend>, script: Vec<u32>) -> (Self, Arc<Audit>) {
        let (inner, audit) = FakeModel::new(backend, script);
        (
            Self {
                inner,
                enabled: true,
                written: HashMap::new(),
                hit: None,
            },
            audit,
        )
    }

    /// The same model, held still by `gate` on every decode step.
    pub(crate) fn with_gate(mut self, gate: Arc<Gate>) -> Self {
        self.inner = self.inner.with_gate(gate);
        self
    }

    /// The same model, its inner fake rebuilt by `f`.
    pub(crate) fn map_inner(mut self, f: impl FnOnce(FakeModel) -> FakeModel) -> Self {
        self.inner = f(self.inner);
        self
    }

    /// The same model, reporting a resume of `tokens` prompt tokens to every
    /// prompt at least that long.
    pub(crate) const fn with_hit(mut self, tokens: u32) -> Self {
        self.hit = Some(tokens);
        self
    }
}

impl Model for FakeCheckpointed {
    fn info(&self) -> &ModelInfo {
        self.inner.info()
    }

    fn open_session(&mut self) -> CoreResult<SessionId> {
        let session = self.inner.open_session()?;
        self.written.insert(session, 0);
        Ok(session)
    }

    fn close_session(&mut self, session: SessionId) -> CoreResult<()> {
        self.written.remove(&session);
        self.inner.close_session(session)
    }

    fn prefill_chunk(&mut self, session: SessionId, tokens: &[TokenId]) -> CoreResult<()> {
        self.inner.prefill_chunk(session, tokens)?;
        *self.written.entry(session).or_insert(0) += tokens.len();
        Ok(())
    }

    fn prefill_last(&mut self, session: SessionId, tokens: &[TokenId]) -> CoreResult<Logits<'_>> {
        *self.written.entry(session).or_insert(0) += tokens.len();
        self.inner.prefill_last(session, tokens)
    }

    fn prefill_chunk_logprobs(
        &mut self,
        session: SessionId,
        tokens: &[TokenId],
        next_tokens: &[TokenId],
        top_k: u32,
        out: &mut Vec<shiso_core::PromptPositionLogprobs>,
    ) -> CoreResult<()> {
        *self.written.entry(session).or_insert(0) += tokens.len();
        self.inner
            .prefill_chunk_logprobs(session, tokens, next_tokens, top_k, out)
    }

    fn prefill_last_logprobs(
        &mut self,
        session: SessionId,
        tokens: &[TokenId],
        top_k: u32,
        out: &mut Vec<shiso_core::PromptPositionLogprobs>,
    ) -> CoreResult<Logits<'_>> {
        *self.written.entry(session).or_insert(0) += tokens.len();
        self.inner
            .prefill_last_logprobs(session, tokens, top_k, out)
    }

    fn supports_batched_gen_prefill(&self) -> bool {
        self.inner.supports_batched_gen_prefill()
    }

    fn prefill_chunk_many(&mut self, runs: &[PromptRun<'_>]) -> CoreResult<()> {
        for run in runs {
            *self.written.entry(run.session).or_insert(0) += run.tokens.len();
        }
        self.inner.prefill_chunk_many(runs)
    }

    fn prefill_last_many(&mut self, runs: &[PromptRun<'_>]) -> CoreResult<Logits<'_>> {
        for run in runs {
            *self.written.entry(run.session).or_insert(0) += run.tokens.len();
        }
        self.inner.prefill_last_many(runs)
    }

    fn decode_batch(&mut self, steps: &[DecodeStep]) -> CoreResult<Logits<'_>> {
        for step in steps {
            *self.written.entry(step.session).or_insert(0) += 1;
        }
        self.inner.decode_batch(steps)
    }

    fn decision_mut(&mut self) -> Option<&mut dyn DecisionModel> {
        self.inner.decision_mut()
    }

    fn teardown(&mut self) -> CoreResult<()> {
        self.inner.teardown()
    }
}

impl Checkpointed for FakeCheckpointed {
    fn kv_enable(&mut self, _config: &CkptConfig) -> CoreResult<()> {
        self.enabled = true;
        Ok(())
    }

    fn kv_checkpoint_enabled(&self) -> bool {
        self.enabled
    }

    fn kv_resume(
        &mut self,
        session: SessionId,
        prompt: &[TokenId],
    ) -> CoreResult<Option<ResumeInfo<'_>>> {
        self.inner.audit.resumes.lock().push(prompt.len());
        let Some(hit) = self
            .hit
            .filter(|hit| usize::try_from(*hit).is_ok_and(|n| n <= prompt.len()))
        else {
            return Ok(None);
        };
        let reused = usize::try_from(hit).unwrap_or(prompt.len());
        self.written.insert(session, reused);
        // A resume of the whole prompt stands on the row its next token is
        // drawn from; the fake writes one, as the real tier restores one.
        let logits = if reused == prompt.len() {
            self.inner.write_row(session, 0)?;
            Some(self.inner.block(1)?)
        } else {
            None
        };
        Ok(Some(ResumeInfo::new(
            hit,
            prompt[..reused].to_vec(),
            logits,
            ResumeSource::Memory,
        )))
    }

    fn kv_save(&mut self, session: SessionId, reason: Reason) -> CoreResult<SaveOutcome> {
        if !self.inner.open.contains(&session) {
            return Err(CoreError::UnknownSession(session));
        }
        self.inner.audit.saves.lock().push(SaveNote {
            tokens: self.written.get(&session).copied().unwrap_or(0),
            reason,
        });
        // Refused rather than stored, because a fake that claimed to have
        // stored a file would let a test assert on a store this harness does
        // not have. What is being pinned is the offer and its reason.
        Ok(SaveOutcome::Refused(PersistRefusal::NoCheckpoint))
    }

    fn kv_set_hints(&mut self, _session: SessionId, hints: &[u32]) -> CoreResult<()> {
        self.inner.audit.hints.lock().push(hints.to_vec());
        Ok(())
    }

    fn kv_shutdown_sweep(&mut self) -> usize {
        self.inner.audit.sweeps.fetch_add(1, Ordering::Relaxed);
        0
    }
}

/// Starts an engine thread over a model that answers `script`.
///
/// The third value counts teardowns, and is the only thing a test can still
/// observe about the model once it has been moved onto the engine thread. It is
/// a bare counter rather than a named audit type because a named type with one
/// field is a type every test that ignores the counter has to be told to
/// ignore.
///
/// `vocabulary` is what turns the scripted ids into text. `None` is what the
/// boundary tests want - ids reach the caller and the text is empty - and a
/// vocabulary is what a wire test needs, because the thing an adapter encodes
/// is the text.
pub(crate) fn fake_engine(
    script: Vec<u32>,
    vocabulary: Option<Arc<Vocabulary>>,
) -> (
    EngineHandle,
    std::thread::JoinHandle<Result<(), EngineFailure>>,
    Arc<AtomicU64>,
) {
    let backend: Arc<dyn Backend> = FakeBackend::new();
    let (model, audit) = FakeModel::new(&backend, script);
    let teardowns = Arc::clone(&audit.teardowns);
    let (engine, join) = spawn_engine(backend, Box::new(model), vocabulary, "fake-model", CAPACITY);
    (engine, join, teardowns)
}

/// Starts an engine thread over a model that answers prefills with these whole
/// logits rows, in order, and an empty script after them: a scoring pass reads
/// its scripted row, and anything that generates afterwards ends its turn on
/// the script's exhaustion. The whole audit, rather than just the teardown
/// count, because a scoring test asserts on the prompts the model read.
pub(crate) fn fake_engine_rows(
    rows: Vec<Vec<f32>>,
    vocabulary: Option<Arc<Vocabulary>>,
) -> (
    EngineHandle,
    std::thread::JoinHandle<Result<(), EngineFailure>>,
    Arc<Audit>,
) {
    let backend: Arc<dyn Backend> = FakeBackend::new();
    let (model, audit) = FakeModel::new(&backend, Vec::new());
    let model = model.with_prefill_rows(rows);
    let (engine, join) = spawn_engine(backend, Box::new(model), vocabulary, "fake-model", CAPACITY);
    (engine, join, audit)
}

/// Starts an engine thread with a chosen configuration and the whole audit.
pub(crate) fn scheduled_engine(
    script: Vec<u32>,
    cfg: SchedulerConfig,
    gate: Option<Arc<Gate>>,
) -> (
    EngineHandle,
    std::thread::JoinHandle<Result<(), EngineFailure>>,
    Arc<Audit>,
) {
    let backend: Arc<dyn Backend> = FakeBackend::new();
    let (model, audit) = FakeModel::new(&backend, script);
    let model = match gate {
        Some(gate) => model.with_gate(gate),
        None => model,
    };
    let (engine, join) =
        spawn_engine_configured(backend, Box::new(model), None, "fake-model", CAPACITY, cfg);
    (engine, join, audit)
}

/// Starts an engine thread over a model whose decode steps hand out device
/// picks `offset` places past their scripted ids; see
/// [`FakeModel::with_picks`].
pub(crate) fn picked_engine(
    script: Vec<u32>,
    offset: u32,
    cfg: SchedulerConfig,
) -> (
    EngineHandle,
    std::thread::JoinHandle<Result<(), EngineFailure>>,
    Arc<Audit>,
) {
    let backend: Arc<dyn Backend> = FakeBackend::new();
    let (model, audit) = FakeModel::new(&backend, script);
    let model = model.with_picks(offset);
    let (engine, join) =
        spawn_engine_configured(backend, Box::new(model), None, "fake-model", CAPACITY, cfg);
    (engine, join, audit)
}

/// Starts an engine thread over a model whose checkpoint tier is on.
pub(crate) fn checkpointed_engine(
    script: Vec<u32>,
    cfg: SchedulerConfig,
    gate: Option<Arc<Gate>>,
) -> (
    EngineHandle,
    std::thread::JoinHandle<Result<(), EngineFailure>>,
    Arc<Audit>,
) {
    checkpointed_engine_hitting(script, cfg, gate, None)
}

/// As [`checkpointed_engine`], with the tier reporting a resume of `hit`
/// prompt tokens to every prompt at least that long.
pub(crate) fn checkpointed_engine_hitting(
    script: Vec<u32>,
    cfg: SchedulerConfig,
    gate: Option<Arc<Gate>>,
    hit: Option<u32>,
) -> (
    EngineHandle,
    std::thread::JoinHandle<Result<(), EngineFailure>>,
    Arc<Audit>,
) {
    let backend: Arc<dyn Backend> = FakeBackend::new();
    let (model, audit) = FakeCheckpointed::new(&backend, script);
    let model = match gate {
        Some(gate) => model.with_gate(gate),
        None => model,
    };
    let model = match hit {
        Some(tokens) => model.with_hit(tokens),
        None => model,
    };
    let (engine, join) = spawn_engine_with_checkpoints(
        backend,
        Box::new(model),
        shiso_server::media::MediaTowers::default(),
        None,
        "fake-model",
        CAPACITY,
        cfg,
        (
            shiso_parsers::ReasoningScheme::None,
            shiso_parsers::ToolCallScheme::None,
        ),
    );
    (engine, join, audit)
}

/// Starts an engine thread over a scripted model with the parsers named.
///
/// The checkpointing fake rather than the plain one, because that is the shape
/// the factory hands a real server and the only [`spawn_engine`] entry that
/// takes a scheme pair at all.
pub(crate) fn parsed_engine(
    script: Vec<u32>,
    vocabulary: Option<Arc<Vocabulary>>,
    parsers: (
        shiso_parsers::ReasoningScheme,
        shiso_parsers::ToolCallScheme,
    ),
) -> (
    EngineHandle,
    std::thread::JoinHandle<Result<(), EngineFailure>>,
) {
    let backend: Arc<dyn Backend> = FakeBackend::new();
    let (model, _audit) = FakeCheckpointed::new(&backend, script);
    spawn_engine_with_checkpoints(
        backend,
        Box::new(model),
        shiso_server::media::MediaTowers::default(),
        vocabulary,
        "fake-model",
        CAPACITY,
        SchedulerConfig::new(),
        parsers,
    )
}

/// Feeds the gate until `want` sessions are resident, or gives up.
///
/// A progress loop rather than a sleep long enough to "probably" be enough: each
/// permit lets the coordinator finish one decode step and go round its loop
/// once, which is its only chance to admit whatever is waiting. The test
/// therefore drives the coordinator forward one step at a time until it has
/// admitted what the test needs, and never asserts on how fast a machine ran.
pub(crate) async fn wait_for_live(audit: &Audit, gate: &Gate, want: usize) {
    for _ in 0..2_000 {
        if audit.live.lock().len() >= want {
            return;
        }
        gate.allow(1);
        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
    }
    panic!(
        "only {} of {want} sequences became resident",
        audit.live.lock().len()
    );
}

/// Waits until the model has been asked to do `want` things.
///
/// A session exists from the moment it is opened, which is before the prompt
/// has been read and before the stream's opening frame has been sent - so a test
/// that acted on residency alone could act in the window where the turn has not
/// started yet, and would be testing a different case on the runs where it lost
/// the race.
pub(crate) async fn wait_for_calls(audit: &Audit, want: usize) {
    for _ in 0..2_000 {
        if audit.calls.lock().len() >= want {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
    }
    panic!(
        "only {} of {want} calls were made",
        audit.calls.lock().len()
    );
}

/// Waits until the queue has seen `want` requests.
///
/// What "the coordinator is busy and these are waiting behind it" looks like
/// from outside: the counter moves when a request enters the queue, which is
/// before anything can admit it.
pub(crate) async fn wait_for_queued(engine: &EngineHandle, want: u64) {
    for _ in 0..2_000 {
        if engine.stats().requests() >= want {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
    }
    panic!(
        "only {} of {want} requests reached the queue",
        engine.stats().requests()
    );
}

// --- the media-capable fakes -------------------------------------------------

/// The recorded geometry every media fake here shares: a 96x96 picture is a
/// 6x6 patch grid pooled 3x3 into four soft tokens, so a pad run is four
/// long and "the prompt was read in one piece" is a claim about more than
/// one token.
pub(crate) fn media_spec() -> shiso_vision::PreprocessSpec {
    shiso_vision::PreprocessSpec::qwen35(
        shiso_vision::PatchGeometry::new(16, 1, 3).expect("a 3x3-pooled 16-pixel patch"),
    )
}

/// A solid-colour PNG, as the data URI a request would carry.
pub(crate) fn png_data_uri(width: u32, height: u32) -> String {
    let image = image::RgbImage::from_pixel(width, height, image::Rgb([40, 90, 160]));
    let mut bytes = Vec::new();
    image::DynamicImage::ImageRgb8(image)
        .write_to(&mut io::Cursor::new(&mut bytes), image::ImageFormat::Png)
        .expect("a solid-colour PNG encodes");
    format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(&bytes)
    )
}

/// A tower that hands over rows sized to each item's own post-merge grid -
/// the contract the splice leans on - or refuses every encode.
#[derive(Debug)]
pub(crate) struct FakeTower {
    pub spec: shiso_vision::PreprocessSpec,
    pub fail: bool,
}

impl shiso_vision::VisionTower for FakeTower {
    fn preprocess(&self) -> &shiso_vision::PreprocessSpec {
        &self.spec
    }

    fn placement(&self) -> shiso_vision::MediaPlacement {
        shiso_vision::MediaPlacement::QWEN35
    }

    fn out_hidden(&self) -> u32 {
        // The fake model's residual width; the rows are `[pads, hidden]`.
        8
    }

    fn device_bytes(&self) -> u64 {
        0
    }

    fn encode(
        &self,
        backend: &Arc<dyn Backend>,
        items: &[shiso_vision::VisionItem],
    ) -> Result<shiso_vision::EncodedRows, shiso_vision::VisionError> {
        if self.fail {
            return Err(shiso_vision::VisionError::Encode {
                step: "fake",
                source: CoreError::Unsupported {
                    what: "the fake tower was told to refuse",
                    backend: "fake",
                },
            });
        }
        let merge = self.spec.geometry.spatial_merge_size().max(1);
        let mut grids = Vec::with_capacity(items.len());
        let mut pads = 0u64;
        for item in items {
            let (t, gh, gw) = item.grid();
            let grid = shiso_core::VisionGrid::new(
                u32::try_from(t).unwrap_or(u32::MAX),
                u32::try_from(gh / merge).unwrap_or(u32::MAX),
                u32::try_from(gw / merge).unwrap_or(u32::MAX),
            );
            pads += u64::from(grid.pad_count());
            grids.push(grid);
        }
        let rows = alloc(backend, pads * 8 * 4).expect("the fake allocates");
        Ok(shiso_vision::EncodedRows { rows, grids })
    }
}

/// The scripted model with a media path: `prefill_media` is counted, and both
/// entry points record through the shared audit like [`FakeModel`] does.
#[derive(Debug)]
pub(crate) struct FakeMediaModel {
    inner: FakeModel,
    media_calls: Arc<AtomicUsize>,
    /// A checkpoint tier that files media prompts under their content key,
    /// when the test asked for one.
    keyed: Option<KeyedTier>,
}

/// A checkpoint tier in miniature that keeps only the rule under test: a
/// prefix is filed under the path the session was keyed with, at each shared
/// boundary its reads cross, and a resume stands on the longest filed prefix
/// of its own key. Nothing unkeyed is ever filed.
#[derive(Debug, Default)]
struct KeyedTier {
    sessions: HashMap<SessionId, KeyedSession>,
    filed: Vec<Vec<TokenId>>,
}

/// One session as the keyed tier sees it.
#[derive(Debug, Default)]
struct KeyedSession {
    key: Option<Vec<TokenId>>,
    written: usize,
    hints: Vec<u32>,
}

impl KeyedTier {
    /// Advances `session` by `n` tokens, filing its key at every boundary
    /// the read crosses.
    fn read(&mut self, session: SessionId, n: usize) {
        let Some(live) = self.sessions.get_mut(&session) else {
            return;
        };
        let (from, to) = (live.written, live.written + n);
        live.written = to;
        let Some(key) = live.key.as_ref() else {
            return;
        };
        for hint in &live.hints {
            let at = usize::try_from(*hint).unwrap_or(usize::MAX);
            if at > from && at <= to && at <= key.len() {
                self.filed.push(key[..at].to_vec());
            }
        }
    }
}

impl FakeMediaModel {
    /// Wraps a scripted model; the counter comes back so a test can tell the
    /// media entry point from the plain one after the model has moved to the
    /// engine thread.
    pub(crate) fn new(inner: FakeModel) -> (Self, Arc<AtomicUsize>) {
        let media_calls = Arc::new(AtomicUsize::new(0));
        (
            Self {
                inner,
                media_calls: Arc::clone(&media_calls),
                keyed: None,
            },
            media_calls,
        )
    }

    /// The same model, its checkpoint tier filing media prompts by content.
    pub(crate) fn with_keyed_tier(mut self) -> Self {
        self.keyed = Some(KeyedTier::default());
        self
    }

    /// Advances `session` on the keyed tier, when there is one.
    fn read(&mut self, session: SessionId, n: usize) {
        if let Some(tier) = self.keyed.as_mut() {
            tier.read(session, n);
        }
    }
}

impl Model for FakeMediaModel {
    fn info(&self) -> &ModelInfo {
        self.inner.info()
    }

    fn open_session(&mut self) -> CoreResult<SessionId> {
        let session = self.inner.open_session()?;
        if let Some(tier) = self.keyed.as_mut() {
            tier.sessions.insert(session, KeyedSession::default());
        }
        Ok(session)
    }

    fn close_session(&mut self, session: SessionId) -> CoreResult<()> {
        if let Some(tier) = self.keyed.as_mut() {
            tier.sessions.remove(&session);
        }
        self.inner.close_session(session)
    }

    fn prefill_chunk(&mut self, session: SessionId, tokens: &[TokenId]) -> CoreResult<()> {
        self.read(session, tokens.len());
        self.inner.prefill_chunk(session, tokens)
    }

    fn prefill_last(&mut self, session: SessionId, tokens: &[TokenId]) -> CoreResult<Logits<'_>> {
        self.read(session, tokens.len());
        self.inner.prefill_last(session, tokens)
    }

    fn supports_batched_gen_prefill(&self) -> bool {
        self.inner.supports_batched_gen_prefill()
    }

    fn prefill_chunk_many(&mut self, runs: &[PromptRun<'_>]) -> CoreResult<()> {
        for run in runs {
            self.read(run.session, run.tokens.len());
        }
        self.inner.prefill_chunk_many(runs)
    }

    fn prefill_last_many(&mut self, runs: &[PromptRun<'_>]) -> CoreResult<Logits<'_>> {
        for run in runs {
            self.read(run.session, run.tokens.len());
        }
        self.inner.prefill_last_many(runs)
    }

    fn decode_batch(&mut self, steps: &[DecodeStep]) -> CoreResult<Logits<'_>> {
        self.inner.decode_batch(steps)
    }

    fn teardown(&mut self) -> CoreResult<()> {
        self.inner.teardown()
    }

    fn media_mut(&mut self) -> Option<&mut dyn shiso_core::MediaModel> {
        Some(self)
    }
}

impl shiso_core::MediaModel for FakeMediaModel {
    fn prefill_media(
        &mut self,
        session: SessionId,
        tokens: &[TokenId],
        _media: &shiso_core::VisionPrefill<'_>,
    ) -> CoreResult<Logits<'_>> {
        self.media_calls.fetch_add(1, Ordering::SeqCst);
        self.read(session, tokens.len());
        // The scripted row answers through the plain entry point, which also
        // records the prompt: a media read and a text read differ by the
        // counter, not by what the audit's prompt list shows.
        self.inner.prefill_last(session, tokens)
    }
}

impl Checkpointed for FakeMediaModel {
    fn kv_enable(&mut self, _config: &CkptConfig) -> CoreResult<()> {
        Ok(())
    }

    fn kv_checkpoint_enabled(&self) -> bool {
        self.keyed.is_some()
    }

    fn kv_resume(
        &mut self,
        session: SessionId,
        prompt: &[TokenId],
    ) -> CoreResult<Option<ResumeInfo<'_>>> {
        self.inner.audit.resumes.lock().push(prompt.len());
        let Some(tier) = self.keyed.as_mut() else {
            return Ok(None);
        };
        let Some(live) = tier.sessions.get_mut(&session) else {
            return Err(CoreError::UnknownSession(session));
        };
        let lookup = live.key.clone().unwrap_or_else(|| prompt.to_vec());
        let reused = tier
            .filed
            .iter()
            .filter(|path| path.len() < prompt.len() && lookup.starts_with(path))
            .map(Vec::len)
            .max()
            .unwrap_or(0);
        if reused == 0 {
            return Ok(None);
        }
        live.written = reused;
        Ok(Some(ResumeInfo::new(
            u32::try_from(reused).unwrap_or(u32::MAX),
            prompt[..reused].to_vec(),
            None,
            ResumeSource::Memory,
        )))
    }

    fn kv_set_media_key(
        &mut self,
        session: SessionId,
        _prompt: &[TokenId],
        key: shiso_core::media::MediaKey<'_>,
    ) -> CoreResult<()> {
        match self.keyed.as_mut() {
            Some(tier) => {
                if let Some(live) = tier.sessions.get_mut(&session) {
                    live.key = Some(key.path().to_vec());
                }
                Ok(())
            }
            None => Err(CoreError::Unsupported {
                what: "a content-keyed prefix for a media prompt",
                backend: "fake",
            }),
        }
    }

    fn kv_save(&mut self, _session: SessionId, _reason: Reason) -> CoreResult<SaveOutcome> {
        Ok(SaveOutcome::Refused(PersistRefusal::NoCheckpoint))
    }

    fn kv_set_hints(&mut self, session: SessionId, hints: &[u32]) -> CoreResult<()> {
        self.inner.audit.hints.lock().push(hints.to_vec());
        if let Some(live) = self
            .keyed
            .as_mut()
            .and_then(|tier| tier.sessions.get_mut(&session))
        {
            live.hints = hints.to_vec();
        }
        Ok(())
    }

    fn kv_shutdown_sweep(&mut self) -> usize {
        0
    }
}

/// What a media-capable fake engine hands back: the handle, the loop's
/// thread, the audit, and the media-prefill counter.
pub(crate) type MediaEngine = (
    EngineHandle,
    std::thread::JoinHandle<Result<(), EngineFailure>>,
    Arc<Audit>,
    Arc<AtomicUsize>,
);

/// An engine over the media-capable fake, with `fail_tower` deciding whether
/// the vision tower encodes or refuses. The media-call counter and the audit
/// come back; the model does not - it lives on the engine thread now.
pub(crate) fn fake_media_engine(
    rows: Vec<Vec<f32>>,
    vocabulary: Option<Arc<Vocabulary>>,
    fail_tower: bool,
) -> MediaEngine {
    let tower = shiso_server::vision::VisionTower::from_tower(Box::new(FakeTower {
        spec: media_spec(),
        fail: fail_tower,
    }));
    media_engine_with(rows, vocabulary, Some(tower))
}

/// As [`fake_media_engine`], with the media path and no vision tower: a
/// server started without `--vision`.
pub(crate) fn fake_media_engine_without_tower(
    rows: Vec<Vec<f32>>,
    vocabulary: Option<Arc<Vocabulary>>,
) -> MediaEngine {
    media_engine_with(rows, vocabulary, None)
}

/// As [`fake_media_engine`], over a model whose checkpoint tier files media
/// prompts under their content key.
pub(crate) fn fake_keyed_media_engine(
    rows: Vec<Vec<f32>>,
    vocabulary: Option<Arc<Vocabulary>>,
) -> MediaEngine {
    let tower = shiso_server::vision::VisionTower::from_tower(Box::new(FakeTower {
        spec: media_spec(),
        fail: false,
    }));
    media_engine_keyed(rows, vocabulary, Some(tower), true)
}

/// As [`fake_keyed_media_engine`], with the batched prompt pass on: a model
/// that reads several scores' tails in one pass, as both real stacks do.
pub(crate) fn fake_keyed_batching_media_engine(
    rows: Vec<Vec<f32>>,
    vocabulary: Option<Arc<Vocabulary>>,
) -> MediaEngine {
    let tower = shiso_server::vision::VisionTower::from_tower(Box::new(FakeTower {
        spec: media_spec(),
        fail: false,
    }));
    let backend: Arc<dyn Backend> = FakeBackend::new();
    let (model, audit) = FakeModel::new(&backend, Vec::new());
    let (model, media_calls) =
        FakeMediaModel::new(model.with_prefill_rows(rows).with_batched_prefill());
    media_engine_from(
        backend,
        model.with_keyed_tier(),
        audit,
        media_calls,
        vocabulary,
        Some(tower),
    )
}

fn media_engine_with(
    rows: Vec<Vec<f32>>,
    vocabulary: Option<Arc<Vocabulary>>,
    vision: Option<shiso_server::vision::VisionTower>,
) -> MediaEngine {
    media_engine_keyed(rows, vocabulary, vision, false)
}

fn media_engine_keyed(
    rows: Vec<Vec<f32>>,
    vocabulary: Option<Arc<Vocabulary>>,
    vision: Option<shiso_server::vision::VisionTower>,
    keyed: bool,
) -> MediaEngine {
    let backend: Arc<dyn Backend> = FakeBackend::new();
    let (model, audit) = FakeModel::new(&backend, Vec::new());
    let (model, media_calls) = FakeMediaModel::new(model.with_prefill_rows(rows));
    let model = if keyed {
        model.with_keyed_tier()
    } else {
        model
    };
    media_engine_from(backend, model, audit, media_calls, vocabulary, vision)
}

/// Spawns the engine over an already-built media fake.
fn media_engine_from(
    backend: Arc<dyn Backend>,
    model: FakeMediaModel,
    audit: Arc<Audit>,
    media_calls: Arc<AtomicUsize>,
    vocabulary: Option<Arc<Vocabulary>>,
    vision: Option<shiso_server::vision::VisionTower>,
) -> MediaEngine {
    let (engine, join) = spawn_engine_with_checkpoints(
        backend,
        Box::new(model),
        shiso_server::media::MediaTowers {
            vision,
            ..shiso_server::media::MediaTowers::default()
        },
        vocabulary,
        "fake-model",
        CAPACITY,
        SchedulerConfig::new(),
        (
            shiso_parsers::ReasoningScheme::None,
            shiso_parsers::ToolCallScheme::None,
        ),
    );
    (engine, join, audit, media_calls)
}

/// An engine over a checkpointing fake that answers prompts with keyed rows,
/// reads batched prompt passes when `batched` is set, resumes `hit` prompt
/// tokens, and holds every decode step at `gate`.
pub(crate) fn batched_scoring_engine(
    cfg: SchedulerConfig,
    gate: Arc<Gate>,
    batched: bool,
    hit: Option<u32>,
) -> (
    EngineHandle,
    std::thread::JoinHandle<Result<(), EngineFailure>>,
    Arc<Audit>,
) {
    faulty_scoring_engine(cfg, gate, batched, hit, BatchFault::Never)
}

/// [`batched_scoring_engine`], its batched passes misbehaving as `fault` says.
pub(crate) fn faulty_scoring_engine(
    cfg: SchedulerConfig,
    gate: Arc<Gate>,
    batched: bool,
    hit: Option<u32>,
    fault: BatchFault,
) -> (
    EngineHandle,
    std::thread::JoinHandle<Result<(), EngineFailure>>,
    Arc<Audit>,
) {
    scoring_engine(cfg, gate, (batched, hit, fault), false)
}

/// [`faulty_scoring_engine`] over `(batched, hit, fault)`, carrying a fake
/// decision head when `decision_head` is set.
pub(crate) fn scoring_engine(
    cfg: SchedulerConfig,
    gate: Arc<Gate>,
    (batched, hit, fault): (bool, Option<u32>, BatchFault),
    decision_head: bool,
) -> (
    EngineHandle,
    std::thread::JoinHandle<Result<(), EngineFailure>>,
    Arc<Audit>,
) {
    let backend: Arc<dyn Backend> = FakeBackend::new();
    let (model, audit) = FakeCheckpointed::new(&backend, vec![10; 400]);
    let model = model.with_gate(gate).map_inner(|inner| {
        let inner = inner.with_keyed_rows().with_batch_fault(fault);
        let inner = if decision_head {
            inner.with_decision_head()
        } else {
            inner
        };
        if batched {
            inner.with_batched_prefill()
        } else {
            inner
        }
    });
    let model = match hit {
        Some(tokens) => model.with_hit(tokens),
        None => model,
    };
    let (engine, join) = spawn_engine_with_checkpoints(
        backend,
        Box::new(model),
        shiso_server::media::MediaTowers::default(),
        None,
        "fake-model",
        CAPACITY,
        cfg,
        (
            shiso_parsers::ReasoningScheme::None,
            shiso_parsers::ToolCallScheme::None,
        ),
    );
    (engine, join, audit)
}
