//! CUDA's run of the shared `nemochonk` module cases.

#![cfg(target_os = "linux")]

use std::sync::Arc;

use shiso_core::{Backend, KernelRef};
use shiso_cuda::{CudaBackend, CudaOptions};
use shiso_kerneltest::Gpu;
use shiso_kerneltest::nemochonk;

#[expect(
    clippy::print_stderr,
    reason = "the GPU cases are opt-in, so the reason they did not run belongs on stderr"
)]
fn open_gpu() -> Option<Gpu> {
    let cuda = match CudaBackend::new(0, CudaOptions::default()) {
        Ok(b) => b,
        Err(err) => {
            eprintln!("note: no CUDA device available ({err}), skipping nemochonk GPU cases");
            return None;
        }
    };
    let device: Arc<dyn Backend> = cuda.clone();
    Some(Gpu::new(device, Box::new(cuda)))
}

#[test]
#[ignore = "requires a CUDA device"]
fn every_nemochonk_entry_resolves_as_a_pipeline() {
    let Some(gpu) = open_gpu() else { return };
    for entry in nemochonk::ENTRIES {
        assert!(
            gpu.device()
                .max_block_threads(KernelRef::new(nemochonk::MODULE, entry))
                .is_some(),
            "{entry} does not resolve"
        );
    }
}

macro_rules! nemochonk_cases {
    ($($name:ident),* $(,)?) => {
        $(
            #[test]
            #[ignore = "requires a CUDA device"]
            fn $name() {
                let Some(gpu) = open_gpu() else { return };
                nemochonk::$name(&gpu);
            }
        )*
    };
}

nemochonk_cases!(
    wide_residual_matches_oracle,
    norms_linear_and_argmax_match_oracle,
    gdp_kernels_match_oracle,
    dsa_indexer_and_sparse_mqa_match_oracle,
    moe_routing_and_mxfp4_experts_match_oracle,
    mtp_and_splitk_mqa_match_oracle,
    multiblock_topk_matches_oracle_at_long_context,
    vit_kernels_match_oracle,
);

/// End-to-end synthetic 4-block model parity check against independent
/// reference logits (set `SHISO_NEMOCHONK_PARITY_DIR` to the generated
/// directory containing `params.json`, `consolidated.safetensors`, and
/// `reference_logits.json`).
#[test]
#[ignore = "requires a CUDA device and SHISO_NEMOCHONK_PARITY_DIR"]
#[expect(
    clippy::print_stderr,
    clippy::cast_possible_truncation,
    reason = "parity test prints skip reason and diagnostic error metrics on stderr"
)]
fn synthetic_model_matches_reference_logits() {
    use std::path::PathBuf;

    use serde::Deserialize;
    use shiso_core::{CoreError, DecodeStep, Model, TokenId};
    use shiso_engine::Checkpointed;
    use shiso_models::nemochonk::NemoChonkModel;

    let Ok(dir_str) = std::env::var("SHISO_NEMOCHONK_PARITY_DIR") else {
        eprintln!("note: SHISO_NEMOCHONK_PARITY_DIR not set, skipping synthetic parity test");
        return;
    };
    let Some(gpu) = open_gpu() else { return };
    let dir = PathBuf::from(dir_str);

    #[derive(Deserialize)]
    struct RefDoc {
        tokens: Vec<u32>,
        prefill_len: usize,
        logits: Vec<Vec<f32>>,
    }

    let raw = std::fs::read_to_string(dir.join("reference_logits.json"))
        .expect("read reference_logits.json");
    let doc: RefDoc = serde_json::from_str(&raw).expect("parse reference_logits.json");

    let backend = Arc::clone(gpu.device());
    let mut model = NemoChonkModel::load(Arc::clone(&backend), &dir, 64).expect("load model");

    // Verify unsupported disk checkpointing refuses loudly.
    assert!(matches!(
        model.kv_enable(&shiso_engine::CkptConfig::new(dir.clone())),
        Err(CoreError::Unsupported { .. })
    ));

    let read_logits_and_pick = |backend: &Arc<dyn Backend>, logits: shiso_core::Logits<'_>| {
        let vocab = logits.vocab() as usize;
        let mut row_bytes = vec![0u8; vocab * 4];
        backend
            .copy_d2h(logits.row(0).expect("row 0"), &mut row_bytes)
            .expect("d2h logits");
        let row: Vec<f32> = row_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().expect("4b")))
            .collect();
        let mut pick_bytes = [0u8; 4];
        backend
            .copy_d2h(logits.picks().expect("picks view"), &mut pick_bytes)
            .expect("d2h pick");
        let pick = i32::from_le_bytes(pick_bytes);
        (row, pick)
    };

    // Session 1: prefill `prefill_len` tokens in one chunk (crosses topk=6, using cuBLAS BF16),
    // then run autoregressive `decode_batch` steps for the remaining tokens.
    let s1 = model.open_session().expect("open s1");
    let prefill_toks: Vec<TokenId> = doc.tokens[..doc.prefill_len]
        .iter()
        .copied()
        .map(TokenId::new)
        .collect();
    let mut got_steps: Vec<(Vec<f32>, i32)> = Vec::new();
    {
        let logits = model.prefill_last(s1, &prefill_toks).expect("prefill_last");
        got_steps.push(read_logits_and_pick(&backend, logits));
    }
    for &tok in &doc.tokens[doc.prefill_len..] {
        let logits = model
            .decode_batch(&[DecodeStep {
                session: s1,
                token: TokenId::new(tok),
            }])
            .expect("decode_batch");
        got_steps.push(read_logits_and_pick(&backend, logits));
    }

    assert_eq!(got_steps.len(), doc.logits.len());
    for (step, ((got, pick), want)) in got_steps.iter().zip(&doc.logits).enumerate() {
        assert_eq!(got.len(), want.len());
        let mut max_abs = 0.0_f32;
        let mut dot = 0.0_f64;
        let mut ng = 0.0_f64;
        let mut nw = 0.0_f64;
        for (&g, &w) in got.iter().zip(want) {
            assert!(g.is_finite(), "non-finite logit at step {step}");
            max_abs = max_abs.max((g - w).abs());
            dot += f64::from(g) * f64::from(w);
            ng += f64::from(g) * f64::from(g);
            nw += f64::from(w) * f64::from(w);
        }
        let cos = dot / (ng.sqrt() * nw.sqrt());
        let got_top1 = got
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .map(|(i, _)| i as i32)
            .expect("non-empty");
        let want_top1 = want
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .map(|(i, _)| i as i32)
            .expect("non-empty");
        eprintln!(
            "parity step {step}: max_abs={max_abs:.6}, cos={cos:.8}, got_top1={got_top1}, want_top1={want_top1}, gpu_pick={pick}"
        );
        assert_eq!(*pick, got_top1, "GPU argmax pick mismatch at step {step}");
        assert_eq!(got_top1, want_top1, "top-1 token mismatch at step {step}");
        // BF16 cuBLAS prefill rounds input activations to BF16 (7-bit mantissa)
        // before GEMM while the FP32 reference keeps activations in FP32.
        assert!(
            cos > 0.9998,
            "cosine similarity too low at step {step}: {cos}"
        );
        assert!(max_abs < 0.15, "max_abs too high at step {step}: {max_abs}");
    }

    // Session 2: feed all tokens 1-by-1 via decode_batch (keeps activations in FP32
    // matching the FP32 reference) and verify tight FP32 parity on every step.
    let s2 = model.open_session().expect("open s2");
    let mut s2_steps = Vec::new();
    for (idx, &tok) in doc.tokens.iter().enumerate() {
        let logits = model
            .decode_batch(&[DecodeStep {
                session: s2,
                token: TokenId::new(tok),
            }])
            .expect("decode s2");
        if idx + 1 >= doc.prefill_len {
            s2_steps.push(read_logits_and_pick(&backend, logits));
        }
    }
    for (step, ((got, pick), want)) in s2_steps.iter().zip(&doc.logits).enumerate() {
        let mut max_abs = 0.0_f32;
        let mut dot = 0.0_f64;
        let mut ng = 0.0_f64;
        let mut nw = 0.0_f64;
        for (&g, &w) in got.iter().zip(want) {
            max_abs = max_abs.max((g - w).abs());
            dot += f64::from(g) * f64::from(w);
            ng += f64::from(g) * f64::from(g);
            nw += f64::from(w) * f64::from(w);
        }
        let cos = dot / (ng.sqrt() * nw.sqrt());
        let got_top1 = got
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .map(|(i, _)| i as i32)
            .expect("non-empty");
        let want_top1 = want
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .map(|(i, _)| i as i32)
            .expect("non-empty");
        eprintln!(
            "fp32-decode step {step}: max_abs={max_abs:.6}, cos={cos:.8}, got_top1={got_top1}, want_top1={want_top1}, gpu_pick={pick}"
        );
        assert_eq!(*pick, got_top1);
        assert_eq!(got_top1, want_top1);
        assert!(
            cos > 0.999_99,
            "fp32 decode cos too low at step {step}: {cos}"
        );
        assert!(
            max_abs < 0.005,
            "fp32 decode max_abs too high at step {step}: {max_abs}"
        );
    }
    let s1_last = &got_steps.last().expect("steps").0;
    let s2_last = &s2_steps.last().expect("steps").0;
    let diff_s1_s2 = s1_last
        .iter()
        .zip(s2_last)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    eprintln!("prefill+decode vs 1-by-1 decode max_abs={diff_s1_s2:.6}");
    assert!(
        diff_s1_s2 < 0.15,
        "prefill vs 1-by-1 decode diverged: {diff_s1_s2}"
    );

    // Context overflow check (ctx = 64; feeding 60 more tokens into s1 at pos=13 must refuse cleanly).
    let overflow_toks = vec![TokenId::new(1); 60];
    assert!(matches!(
        model.prefill_chunk(s1, &overflow_toks),
        Err(CoreError::ContextOverflow { cap: 64, .. })
    ));

    model.close_session(s1).expect("close s1");
    model.close_session(s2).expect("close s2");
    model.teardown().expect("teardown");
}

/// End-to-end synthetic parity for embedded MTP speculation (both greedy
/// `speculate` and two-phase `verify_block`/`settle_block`), native Vision
/// Tower + `MediaModel::prefill_media`, and grow-on-demand 1M-context capacity.
#[test]
#[ignore = "requires a CUDA device and SHISO_NEMOCHONK_PARITY_DIR"]
#[expect(
    clippy::print_stderr,
    clippy::cast_possible_truncation,
    reason = "parity test prints skip reason and diagnostic metrics on stderr"
)]
fn synthetic_mtp_vision_and_1m_context_parity() {
    use std::path::PathBuf;

    use serde::Deserialize;
    use shiso_core::{
        DecodeStep, DraftHint, MediaModel, Model, PadTokens, Speculating, TokenId, VisionPrefill,
    };
    use shiso_models::nemochonk::{NemoChonkModel, NemoChonkVisionTower};
    use shiso_vision::{VisionTower, pack_rgb};

    let Ok(dir_str) = std::env::var("SHISO_NEMOCHONK_PARITY_DIR") else {
        eprintln!("note: SHISO_NEMOCHONK_PARITY_DIR not set, skipping MTP/vision/1M parity test");
        return;
    };
    let Some(gpu) = open_gpu() else { return };
    let dir = PathBuf::from(dir_str);

    #[derive(Deserialize)]
    struct RefDoc {
        tokens: Vec<u32>,
        prefill_len: usize,
        mtp_first_tok: u32,
        mtp_drafts: Vec<u32>,
        vision_rgb_u8: Vec<u8>,
        vision_w: u32,
        vision_h: u32,
        vision_rows: Vec<Vec<f32>>,
        mm_tokens: Vec<u32>,
        mm_last_logits: Vec<f32>,
    }

    let raw = std::fs::read_to_string(dir.join("reference_logits.json"))
        .expect("read reference_logits.json");
    let doc: RefDoc = serde_json::from_str(&raw).expect("parse reference_logits.json");
    let backend = Arc::clone(gpu.device());

    // 1. Verify VisionTower reference parity on exact packed 28x56 RGB image.
    let tower =
        NemoChonkVisionTower::load_from_dir(&backend, &dir).expect("load NemoChonkVisionTower");
    let item = pack_rgb(
        &doc.vision_rgb_u8,
        doc.vision_w,
        doc.vision_h,
        tower.preprocess(),
    )
    .expect("pack_rgb 28x56");
    let encoded = tower.encode(&backend, &[item]).expect("vision encode");
    assert_eq!(encoded.pad_total(), 2);
    let dim = tower.out_hidden() as usize;
    let mut vis_bytes = vec![0u8; 2 * dim * 4];
    backend
        .copy_d2h(encoded.rows.view(), &mut vis_bytes)
        .expect("d2h vision rows");
    let got_vis: Vec<f32> = vis_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().expect("4b")))
        .collect();
    let want_vis: Vec<f32> = doc.vision_rows.iter().flatten().copied().collect();
    assert_eq!(got_vis.len(), want_vis.len());
    let (mut v_max_abs, mut v_dot, mut v_ng, mut v_nw) = (0.0_f32, 0.0_f64, 0.0_f64, 0.0_f64);
    for (&g, &w) in got_vis.iter().zip(&want_vis) {
        assert!(g.is_finite());
        v_max_abs = v_max_abs.max((g - w).abs());
        v_dot += f64::from(g) * f64::from(w);
        v_ng += f64::from(g) * f64::from(g);
        v_nw += f64::from(w) * f64::from(w);
    }
    let v_cos = v_dot / (v_ng.sqrt() * v_nw.sqrt());
    eprintln!("vision tower parity: max_abs={v_max_abs:.6}, cos={v_cos:.8}");
    assert!(v_cos > 0.9998, "vision cosine too low: {v_cos}");

    // 2. Load model with 1M context (`ctx = 1_048_576`) AND `spec_k = 3`.
    let mut model = NemoChonkModel::load_with_options(Arc::clone(&backend), &dir, 1_048_576, 3)
        .expect("load model with 1M ctx + spec_k=3");
    assert_eq!(model.info().context_capacity, 1_048_576);
    assert!(model.spec_mut().is_some());
    assert!(model.media_mut().is_some());

    // 3. Verify MediaModel::prefill_media parity against reference + MTP after multimodal prefill.
    let s_mm = model.open_session().expect("open s_mm");
    assert_eq!(
        model.session_kv_capacity(s_mm),
        Some(8192),
        "session should start grow-on-demand at 8192 slots instead of allocating 1M upfront"
    );
    let mm_toks: Vec<TokenId> = doc.mm_tokens.iter().copied().map(TokenId::new).collect();
    let pads = PadTokens::new(Some(TokenId::new(10)), None);
    let prefill =
        VisionPrefill::new(encoded.rows.view(), &encoded.grids, pads, dim as u32).expect("prefill");
    let mm_first = {
        let logits = model
            .prefill_media(s_mm, &mm_toks, &prefill)
            .expect("prefill_media");
        let vocab = logits.vocab() as usize;
        let mut row_bytes = vec![0u8; vocab * 4];
        backend
            .copy_d2h(logits.row(0).expect("row 0"), &mut row_bytes)
            .expect("d2h mm logits");
        let got: Vec<f32> = row_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().expect("4b")))
            .collect();
        let (mut m_dot, mut m_ng, mut m_nw) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (&g, &w) in got.iter().zip(&doc.mm_last_logits) {
            m_dot += f64::from(g) * f64::from(w);
            m_ng += f64::from(g) * f64::from(g);
            m_nw += f64::from(w) * f64::from(w);
        }
        let m_cos = m_dot / (m_ng.sqrt() * m_nw.sqrt());
        let got_top1 = got
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .map(|(i, _)| i as u32)
            .expect("non-empty");
        let want_top1 = doc
            .mm_last_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .map(|(i, _)| i as u32)
            .expect("non-empty");
        eprintln!(
            "multimodal prefill parity: cos={m_cos:.8}, got_top1={got_top1}, want_top1={want_top1}"
        );
        assert!(m_cos > 0.9997, "multimodal prefill cosine too low: {m_cos}");
        assert_eq!(got_top1, want_top1, "multimodal top-1 mismatch");
        TokenId::new(got_top1)
    };
    // Speculate immediately after multimodal prefill to confirm MTP absorbed spliced vision embeddings!
    let mm_spec = model
        .speculate(s_mm, mm_first)
        .expect("speculate after media");
    assert_eq!(mm_spec.drafted, 3);
    assert!(!mm_spec.produced.is_empty());
    model.close_session(s_mm).expect("close s_mm");

    // 4. Verify exact MTP draft parity + bit-exact greedy equivalence between:
    //    (a) baseline non-speculative `decode_batch`,
    //    (b) single-phase `speculate()`, and
    //    (c) two-phase `verify_block()` + `settle_block()`.
    let prompt: Vec<TokenId> = doc.tokens[..doc.prefill_len]
        .iter()
        .copied()
        .map(TokenId::new)
        .collect();
    let decode_greedy_steps = 12usize;

    let read_pick = |backend: &Arc<dyn Backend>, logits: shiso_core::Logits<'_>| -> TokenId {
        let mut pb = [0u8; 4];
        backend
            .copy_d2h(logits.picks().expect("picks"), &mut pb)
            .expect("d2h pick");
        TokenId::new(i32::from_le_bytes(pb) as u32)
    };

    // (a) Non-speculative baseline
    let mut base_model =
        NemoChonkModel::load_with_options(Arc::clone(&backend), &dir, 1_048_576, 0)
            .expect("load baseline");
    let sb = base_model.open_session().expect("open sb");
    let mut base_seq = Vec::new();
    let mut tok = {
        let l = base_model.prefill_last(sb, &prompt).expect("base prefill");
        read_pick(&backend, l)
    };
    assert_eq!(
        tok.get(),
        doc.mtp_first_tok,
        "prefill greedy token mismatch"
    );
    base_seq.push(tok);
    for _ in 0..decode_greedy_steps {
        let l = base_model
            .decode_batch(&[DecodeStep {
                session: sb,
                token: tok,
            }])
            .expect("base decode");
        tok = read_pick(&backend, l);
        base_seq.push(tok);
    }
    base_model.close_session(sb).expect("close sb");
    base_model.teardown().expect("teardown base");

    // (b) Single-phase `speculate()`
    let ss = model.open_session().expect("open ss");
    let mut spec_seq = Vec::new();
    let first_s = {
        let l = model.prefill_last(ss, &prompt).expect("spec prefill");
        read_pick(&backend, l)
    };
    spec_seq.push(first_s);
    while spec_seq.len() < base_seq.len() {
        let cur = *spec_seq.last().expect("non-empty");
        let step = model.speculate(ss, cur).expect("speculate");
        assert_eq!(step.drafted, 3);
        spec_seq.extend(step.produced);
    }
    spec_seq.truncate(base_seq.len());
    assert_eq!(
        spec_seq, base_seq,
        "single-phase speculate diverged from non-speculative greedy decoding!"
    );
    model.close_session(ss).expect("close ss");

    // (c) Two-phase `verify_block()` + `settle_block()` (also checks exact reference MTP drafts on step 0!)
    let s2p = model.open_session().expect("open s2p");
    let mut two_phase_seq = Vec::new();
    let first_2p = {
        let l = model.prefill_last(s2p, &prompt).expect("2p prefill");
        read_pick(&backend, l)
    };
    two_phase_seq.push(first_2p);
    let mut step_num = 0usize;
    while two_phase_seq.len() < base_seq.len() {
        let cur = *two_phase_seq.last().expect("non-empty");
        let block = model
            .verify_block(s2p, cur, DraftHint::greedy(), &[])
            .expect("verify_block")
            .expect("Some(VerifiedBlock)");
        if step_num == 0 {
            let got_drafts: Vec<u32> = block.drafts.iter().map(|t| t.get()).collect();
            eprintln!(
                "step 0 MTP drafts: got={got_drafts:?}, ref={:?}",
                doc.mtp_drafts
            );
            assert_eq!(
                got_drafts, doc.mtp_drafts,
                "sequential MTP drafts do not match reference"
            );
        }
        let mut accepted = 0u32;
        for row in 0..=block.drafts.len() {
            let slice = block.row(row);
            let best = slice
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                .map(|(i, _)| TokenId::new(i as u32))
                .expect("non-empty");
            two_phase_seq.push(best);
            if row < block.drafts.len() && best == block.drafts[row] {
                accepted += 1;
            } else {
                break;
            }
        }
        model
            .settle_block(s2p, block, accepted)
            .expect("settle_block");
        step_num += 1;
    }
    two_phase_seq.truncate(base_seq.len());
    assert_eq!(
        two_phase_seq, base_seq,
        "two-phase verify_block/settle_block diverged from non-speculative greedy decoding!"
    );
    model.close_session(s2p).expect("close s2p");

    // 5. Grow-on-demand long-context test (> 16,384 tokens -> exercises cache doubling AND multi-block top-k!).
    let slong = model.open_session().expect("open slong");
    assert_eq!(model.session_kv_capacity(slong), Some(8192));
    let chunk: Vec<TokenId> = (0u32..512).map(|i| TokenId::new(i % 250 + 1)).collect();
    // Prefill 16,896 tokens (33 chunks of 512) -> grows 8192 -> 16384 -> 32768 and crosses IDX_TOPK_MULTIBLOCK_MIN_SEQ!
    for _ in 0..33 {
        model
            .prefill_chunk(slong, &chunk)
            .expect("long prefill chunk");
    }
    assert_eq!(
        model.session_kv_capacity(slong),
        Some(32_768),
        "session KV cache should have grown on demand to 32768"
    );
    let long_step = model
        .speculate(slong, TokenId::new(42))
        .expect("speculate past 16384 tokens");
    assert_eq!(long_step.drafted, 3);
    assert!(!long_step.produced.is_empty());
    model.close_session(slong).expect("close slong");
    model.teardown().expect("teardown model");
}
