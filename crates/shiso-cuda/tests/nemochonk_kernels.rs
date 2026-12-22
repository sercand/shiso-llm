//! CUDA's run of the shared `nemochonk` module cases.

#![cfg(target_os = "linux")]
#![expect(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::items_after_statements,
    clippy::assert_is_empty,
    reason = "GPU kernel parity harnesses check dense reference outputs over explicit synthetic tensor shapes"
)]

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
            let best = if let Some(top) = block.tops.get(row) {
                top.ids[0]
            } else {
                let slice = block.row(row);
                slice
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                    .map(|(i, _)| TokenId::new(i as u32))
                    .expect("non-empty")
            };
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

fn bf16_from_f32(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = ((bits >> 16) & 1) + 0x7FFF;
    ((bits.wrapping_add(round)) >> 16) as u16
}

fn deterministic_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
        out.push(u * scale);
    }
    out
}

fn upload_f32(backend: &Arc<dyn Backend>, data: &[f32]) -> shiso_core::DeviceBuffer {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    upload_u8(backend, &bytes)
}

fn upload_u16(backend: &Arc<dyn Backend>, data: &[u16]) -> shiso_core::DeviceBuffer {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    upload_u8(backend, &bytes)
}

fn upload_u32(backend: &Arc<dyn Backend>, data: &[u32]) -> shiso_core::DeviceBuffer {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    upload_u8(backend, &bytes)
}

fn upload_u8(backend: &Arc<dyn Backend>, data: &[u8]) -> shiso_core::DeviceBuffer {
    let buf = shiso_core::alloc(backend, data.len().max(4) as u64).expect("alloc u8");
    if !data.is_empty() {
        backend
            .copy_h2d(buf.slice(0, data.len() as u64).expect("slice"), data)
            .expect("h2d u8");
    }
    buf
}

fn read_f32(backend: &Arc<dyn Backend>, buf: &shiso_core::DeviceBuffer, len: usize) -> Vec<f32> {
    backend.sync().expect("sync");
    let mut bytes = vec![0u8; len * 4];
    backend
        .copy_d2h(buf.slice(0, (len * 4) as u64).expect("slice"), &mut bytes)
        .expect("d2h f32");
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().expect("4b")))
        .collect()
}

fn read_i32(backend: &Arc<dyn Backend>, buf: &shiso_core::DeviceBuffer, len: usize) -> Vec<i32> {
    backend.sync().expect("sync");
    let mut bytes = vec![0u8; len * 4];
    backend
        .copy_d2h(buf.slice(0, (len * 4) as u64).expect("slice"), &mut bytes)
        .expect("d2h i32");
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().expect("4b")))
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
#[ignore = "requires a CUDA device"]
fn fast_caps_linear_v8_splits_and_argmax2_match_baseline() {
    use shiso_models::nemochonk::ops::{
        self, ARGMAX_STAGE1_BLOCKS, ArgmaxArgs, FastCaps, LinearArgs, LinearSplit2Args,
        LinearSplit4Args, LinearSplit6Args, Split4Views, Split6Views,
    };

    let Some(gpu) = open_gpu() else { return };
    let backend = Arc::clone(gpu.device());
    let caps = FastCaps::probe(backend.as_ref());
    assert!(caps.linear_v8);
    assert!(caps.mqa_sharedkv);
    assert!(caps.argmax_2stage);
    assert!(caps.lm_head_screen);
    assert!(caps.moe_compact_sparse);
    assert!(caps.gdp_fused_snap);

    let in_dim = 3072u32;
    for rows in [1u32, 4u32] {
        let x_host = deterministic_vec((rows * in_dim) as usize, 101 + u64::from(rows), 0.5);
        let x_dev = upload_f32(&backend, &x_host);

        // split6 check
        let dims = [128u32, 384, 192, 64, 16, 48];
        let total_out: u32 = dims.iter().sum();
        let w_f32 = deterministic_vec((total_out * in_dim) as usize, 202, 0.25);
        let w_bf16: Vec<u16> = w_f32.iter().copied().map(bf16_from_f32).collect();
        let w_dev = upload_u16(&backend, &w_bf16);

        let mut outs_split = Vec::new();
        let mut outs_ref = Vec::new();
        let mut row_off = 0u64;
        for &d_i in &dims {
            let o_s = shiso_core::alloc(&backend, u64::from(rows * d_i) * 4).expect("alloc");
            let o_r = shiso_core::alloc(&backend, u64::from(rows * d_i) * 4).expect("alloc");
            let w_len = u64::from(d_i) * u64::from(in_dim) * 2;
            ops::linear_bf16_direct(
                backend.as_ref(),
                LinearArgs {
                    rows,
                    in_dim,
                    out_dim: d_i,
                },
                x_dev.view(),
                w_dev.slice(row_off, w_len).expect("w slice"),
                o_r.view(),
            )
            .expect("ref linear");
            outs_split.push(o_s);
            outs_ref.push(o_r);
            row_off += w_len;
        }
        ops::linear_bf16_split6(
            backend.as_ref(),
            LinearSplit6Args {
                rows,
                in_dim,
                d0: dims[0],
                d1: dims[1],
                d2: dims[2],
                d3: dims[3],
                d4: dims[4],
                d5: dims[5],
            },
            x_dev.view(),
            w_dev.view(),
            &Split6Views {
                o0: outs_split[0].view(),
                o1: outs_split[1].view(),
                o2: outs_split[2].view(),
                o3: outs_split[3].view(),
                o4: outs_split[4].view(),
                o5: outs_split[5].view(),
            },
        )
        .expect("split6");
        for (i, &d_i) in dims.iter().enumerate() {
            let got = read_f32(&backend, &outs_split[i], (rows * d_i) as usize);
            let want = read_f32(&backend, &outs_ref[i], (rows * d_i) as usize);
            assert!(
                max_abs_diff(&got, &want) < 1e-4,
                "split6 mismatch rows={rows} slot={i}"
            );
        }

        // linear_bf16_v8, split4, split2 check
        let o_v8 = shiso_core::alloc(&backend, u64::from(rows * dims[0]) * 4).expect("alloc");
        ops::linear_bf16_v8(
            backend.as_ref(),
            LinearArgs {
                rows,
                in_dim,
                out_dim: dims[0],
            },
            x_dev.view(),
            w_dev
                .slice(0, u64::from(dims[0]) * u64::from(in_dim) * 2)
                .expect("slice"),
            o_v8.view(),
        )
        .expect("v8");
        assert!(
            max_abs_diff(
                &read_f32(&backend, &o_v8, (rows * dims[0]) as usize),
                &read_f32(&backend, &outs_ref[0], (rows * dims[0]) as usize),
            ) < 1e-4
        );

        ops::linear_bf16_split4(
            backend.as_ref(),
            LinearSplit4Args {
                rows,
                in_dim,
                d0: dims[0],
                d1: dims[1],
                d2: dims[2],
                d3: dims[3],
            },
            x_dev.view(),
            w_dev.view(),
            &Split4Views {
                o0: outs_split[0].view(),
                o1: outs_split[1].view(),
                o2: outs_split[2].view(),
                o3: outs_split[3].view(),
            },
        )
        .expect("split4");
        for i in 0..4 {
            assert!(
                max_abs_diff(
                    &read_f32(&backend, &outs_split[i], (rows * dims[i]) as usize),
                    &read_f32(&backend, &outs_ref[i], (rows * dims[i]) as usize),
                ) < 1e-4
            );
        }

        ops::linear_bf16_split2(
            backend.as_ref(),
            LinearSplit2Args {
                rows,
                in_dim,
                d0: dims[0],
                d1: dims[1],
            },
            x_dev.view(),
            w_dev.view(),
            outs_split[0].view(),
            outs_split[1].view(),
        )
        .expect("split2");
        for i in 0..2 {
            assert!(
                max_abs_diff(
                    &read_f32(&backend, &outs_split[i], (rows * dims[i]) as usize),
                    &read_f32(&backend, &outs_ref[i], (rows * dims[i]) as usize),
                ) < 1e-4
            );
        }
    }

    // Two-stage argmax tie-breaking check (lowest index wins)
    let vocab = 131_072usize;
    let rows = 4u32;
    let mut logits = deterministic_vec(rows as usize * vocab, 303, 5.0);
    logits[1234] = 99.0;
    logits[98_765] = 99.0; // tie -> 1234 must win
    logits[vocab + 55_555] = 42.5;
    logits[2 * vocab + 131_071] = 100.0;
    logits[3 * vocab] = 77.0;
    let logits_dev = upload_f32(&backend, &logits);
    let part_v =
        shiso_core::alloc(&backend, u64::from(rows * ARGMAX_STAGE1_BLOCKS) * 4).expect("pv");
    let part_i =
        shiso_core::alloc(&backend, u64::from(rows * ARGMAX_STAGE1_BLOCKS) * 4).expect("pi");
    let p_fast = shiso_core::alloc(&backend, u64::from(rows) * 4).expect("pf");
    let p_ref = shiso_core::alloc(&backend, u64::from(rows) * 4).expect("pr");
    let a_args = ArgmaxArgs {
        rows,
        vocab: vocab as u32,
    };
    ops::argmax_f32(backend.as_ref(), a_args, logits_dev.view(), p_ref.view()).expect("ref");
    ops::argmax_f32_2stage(
        backend.as_ref(),
        a_args,
        logits_dev.view(),
        part_v.view(),
        part_i.view(),
        p_fast.view(),
    )
    .expect("2stage");
    assert_eq!(
        read_i32(&backend, &p_fast, rows as usize),
        read_i32(&backend, &p_ref, rows as usize)
    );
    assert_eq!(
        read_i32(&backend, &p_fast, rows as usize),
        vec![1234, 55_555, 131_071, 0]
    );
}

#[test]
#[ignore = "requires a CUDA device"]
fn mqa_sharedkv_and_dpos_match_baseline() {
    use shiso_models::nemochonk::ops::{
        self, FP8_MQA_KV_ROW_BYTES, KvWriteDposArgs, MqaAttnArgs, MqaKvWriteArgs, MqaSharedKvArgs,
    };

    let Some(gpu) = open_gpu() else { return };
    let backend = Arc::clone(gpu.device());
    let n_heads = 16u32;
    let head_dim = 256u32;
    let kv_cap = 256u32;
    let hist = 80u32;
    let rows = 4u32;

    let k_hist = upload_f32(
        &backend,
        &deterministic_vec((hist * head_dim) as usize, 401, 1.0),
    );
    let v_hist = upload_f32(
        &backend,
        &deterministic_vec((hist * head_dim) as usize, 402, 1.0),
    );
    let k_new = upload_f32(
        &backend,
        &deterministic_vec((rows * head_dim) as usize, 403, 1.0),
    );
    let v_new = upload_f32(
        &backend,
        &deterministic_vec((rows * head_dim) as usize, 404, 1.0),
    );
    let q_new = upload_f32(
        &backend,
        &deterministic_vec((rows * n_heads * head_dim) as usize, 405, 1.0),
    );

    let kv_ref = shiso_core::alloc(&backend, u64::from(kv_cap) * FP8_MQA_KV_ROW_BYTES).expect("kv");
    let kv_dpos =
        shiso_core::alloc(&backend, u64::from(kv_cap) * FP8_MQA_KV_ROW_BYTES).expect("kv");
    let pos_dev = upload_u32(&backend, &[hist]);
    let dummy_topk = upload_u32(&backend, &[0u32; 4]);

    // Populate history identically, then write 4 rows with host pos0 vs device pos_dev.
    ops::mqa_fp8_kv_write(
        backend.as_ref(),
        MqaKvWriteArgs {
            rows: hist,
            head_dim,
            pos0: 0,
            kv_cap,
            amax_floor: 0.0,
        },
        k_hist.view(),
        v_hist.view(),
        kv_ref.view(),
    )
    .expect("hist ref");
    backend
        .copy_d2d(kv_dpos.view(), kv_ref.view())
        .expect("copy hist");

    ops::mqa_fp8_kv_write(
        backend.as_ref(),
        MqaKvWriteArgs {
            rows,
            head_dim,
            pos0: hist,
            kv_cap,
            amax_floor: 0.0,
        },
        k_new.view(),
        v_new.view(),
        kv_ref.view(),
    )
    .expect("new ref");
    ops::mqa_fp8_kv_write_dpos(
        backend.as_ref(),
        KvWriteDposArgs {
            rows,
            head_dim,
            kv_cap,
            pos_offset: 0,
            eps: 0.0,
            amax_floor: 0.0,
        },
        k_new.view(),
        v_new.view(),
        pos_dev.view(),
        kv_dpos.view(),
    )
    .expect("new dpos");

    let out_elems = (rows * n_heads * head_dim) as usize;
    let out_ref = shiso_core::alloc(&backend, (out_elems * 4) as u64).expect("out");
    let out_fast = shiso_core::alloc(&backend, (out_elems * 4) as u64).expect("out");
    let scale = (head_dim as f32).powf(-0.5);

    ops::mqa_fp8_attn(
        backend.as_ref(),
        MqaAttnArgs {
            rows,
            n_heads,
            head_dim,
            pos0: hist,
            topk: 2048,
            scale,
        },
        q_new.view(),
        kv_ref.view(),
        dummy_topk.view(),
        out_ref.view(),
    )
    .expect("ref attn");
    ops::mqa_fp8_attn_sharedkv(
        backend.as_ref(),
        MqaSharedKvArgs {
            rows,
            n_heads,
            head_dim,
            pos0: 0,
            topk: 2048,
            use_pos_dev: 1,
            pos_offset: 0,
            scale,
        },
        q_new.view(),
        kv_dpos.view(),
        dummy_topk.view(),
        pos_dev.view(),
        out_fast.view(),
    )
    .expect("sharedkv attn");

    let diff = max_abs_diff(
        &read_f32(&backend, &out_fast, out_elems),
        &read_f32(&backend, &out_ref, out_elems),
    );
    assert!(diff < 1e-4, "mqa_fp8_attn_sharedkv max_abs={diff}");
}

#[test]
#[ignore = "requires a CUDA device"]
fn gdp_fused_snap_matches_per_row_baseline() {
    use shiso_models::nemochonk::ops::{
        self, GdpConvArgs, GdpConvQkvSnapArgs, GdpConvQkvSnapViews, GdpRecSnapArgs,
        GdpRecurrenceArgs, GdpRecurrenceViews,
    };

    let Some(gpu) = open_gpu() else { return };
    let backend = Arc::clone(gpu.device());
    let rows = 4u32;
    let n_heads = 8u32;
    let qk_dim = 128u32;
    let v_dim = 64u32;
    let nhh = 3u32;
    let conv_k = 4u32;
    let lags = conv_k - 1;
    let q_ch = n_heads * qk_dim;
    let k_ch = q_ch * nhh;
    let v_out = n_heads * v_dim;
    let v_ch = v_out * nhh;
    let state_elems = (n_heads * v_dim * qk_dim) as usize;

    let q_raw = upload_f32(
        &backend,
        &deterministic_vec((rows * q_ch) as usize, 501, 0.5),
    );
    let k_raw = upload_f32(
        &backend,
        &deterministic_vec((rows * k_ch) as usize, 502, 0.5),
    );
    let v_raw = upload_f32(
        &backend,
        &deterministic_vec((rows * v_ch) as usize, 503, 0.5),
    );
    let decay = upload_f32(
        &backend,
        &deterministic_vec((rows * n_heads) as usize, 504, 0.3),
    );
    let beta = upload_f32(
        &backend,
        &deterministic_vec((rows * n_heads * nhh) as usize, 505, 0.3),
    );
    let q_w = upload_u16(
        &backend,
        &deterministic_vec((q_ch * conv_k) as usize, 506, 0.4)
            .into_iter()
            .map(bf16_from_f32)
            .collect::<Vec<_>>(),
    );
    let k_w = upload_u16(
        &backend,
        &deterministic_vec((k_ch * conv_k) as usize, 507, 0.4)
            .into_iter()
            .map(bf16_from_f32)
            .collect::<Vec<_>>(),
    );
    let v_w = upload_u16(
        &backend,
        &deterministic_vec((v_ch * conv_k) as usize, 508, 0.4)
            .into_iter()
            .map(bf16_from_f32)
            .collect::<Vec<_>>(),
    );
    let a_log = upload_u16(
        &backend,
        &deterministic_vec(n_heads as usize, 509, 0.2)
            .into_iter()
            .map(bf16_from_f32)
            .collect::<Vec<_>>(),
    );
    let dt_bias = upload_u16(
        &backend,
        &deterministic_vec(n_heads as usize, 510, 0.2)
            .into_iter()
            .map(bf16_from_f32)
            .collect::<Vec<_>>(),
    );

    let init_qs = deterministic_vec((lags * q_ch) as usize, 511, 0.2);
    let init_ks = deterministic_vec((lags * k_ch) as usize, 512, 0.2);
    let init_vs = deterministic_vec((lags * v_ch) as usize, 513, 0.2);
    let init_st = deterministic_vec(state_elems, 514, 0.2);

    // Baseline row-by-row
    let qs_ref = upload_f32(&backend, &init_qs);
    let ks_ref = upload_f32(&backend, &init_ks);
    let vs_ref = upload_f32(&backend, &init_vs);
    let st_ref = upload_f32(&backend, &init_st);
    let q_dst_ref = shiso_core::alloc(&backend, u64::from(rows * q_ch) * 4).expect("qd");
    let k_dst_ref = shiso_core::alloc(&backend, u64::from(rows * k_ch) * 4).expect("kd");
    let v_dst_ref = shiso_core::alloc(&backend, u64::from(rows * v_ch) * 4).expect("vd");
    let out_ref = shiso_core::alloc(&backend, u64::from(rows * v_out) * 4).expect("out");
    let mut ref_st_snaps = Vec::new();
    let mut ref_qs_snaps = Vec::new();
    for r in 0..rows {
        let ru = u64::from(r);
        ops::gdp_conv1d_silu(
            backend.as_ref(),
            GdpConvArgs {
                rows: 1,
                channels: q_ch,
                kernel_size: conv_k,
            },
            q_raw
                .slice(ru * u64::from(q_ch) * 4, u64::from(q_ch) * 4)
                .expect("s"),
            q_w.view(),
            qs_ref.view(),
            q_dst_ref
                .slice(ru * u64::from(q_ch) * 4, u64::from(q_ch) * 4)
                .expect("s"),
        )
        .expect("qconv");
        ops::gdp_conv1d_silu(
            backend.as_ref(),
            GdpConvArgs {
                rows: 1,
                channels: k_ch,
                kernel_size: conv_k,
            },
            k_raw
                .slice(ru * u64::from(k_ch) * 4, u64::from(k_ch) * 4)
                .expect("s"),
            k_w.view(),
            ks_ref.view(),
            k_dst_ref
                .slice(ru * u64::from(k_ch) * 4, u64::from(k_ch) * 4)
                .expect("s"),
        )
        .expect("kconv");
        ops::gdp_conv1d_silu(
            backend.as_ref(),
            GdpConvArgs {
                rows: 1,
                channels: v_ch,
                kernel_size: conv_k,
            },
            v_raw
                .slice(ru * u64::from(v_ch) * 4, u64::from(v_ch) * 4)
                .expect("s"),
            v_w.view(),
            vs_ref.view(),
            v_dst_ref
                .slice(ru * u64::from(v_ch) * 4, u64::from(v_ch) * 4)
                .expect("s"),
        )
        .expect("vconv");
        ops::gdp_recurrence(
            backend.as_ref(),
            GdpRecurrenceArgs {
                rows: 1,
                n_heads,
                qk_dim,
                v_dim,
                num_householder: nhh,
                eps: 1e-6,
                q_scale: (qk_dim as f32).powf(-0.5),
            },
            &GdpRecurrenceViews {
                q: q_dst_ref
                    .slice(ru * u64::from(q_ch) * 4, u64::from(q_ch) * 4)
                    .expect("s"),
                k: k_dst_ref
                    .slice(ru * u64::from(k_ch) * 4, u64::from(k_ch) * 4)
                    .expect("s"),
                v: v_dst_ref
                    .slice(ru * u64::from(v_ch) * 4, u64::from(v_ch) * 4)
                    .expect("s"),
                decay_in: decay
                    .slice(ru * u64::from(n_heads) * 4, u64::from(n_heads) * 4)
                    .expect("s"),
                beta_in: beta
                    .slice(
                        ru * u64::from(n_heads * nhh) * 4,
                        u64::from(n_heads * nhh) * 4,
                    )
                    .expect("s"),
                a_log: a_log.view(),
                dt_bias: dt_bias.view(),
                state: st_ref.view(),
                out: out_ref
                    .slice(ru * u64::from(v_out) * 4, u64::from(v_out) * 4)
                    .expect("s"),
            },
        )
        .expect("rec");
        if r + 1 < rows {
            ref_qs_snaps.push(read_f32(&backend, &qs_ref, (lags * q_ch) as usize));
            ref_st_snaps.push(read_f32(&backend, &st_ref, state_elems));
        }
    }

    // Fused single-launch conv + single-launch recurrence with inline snapshots
    let qs_f = upload_f32(&backend, &init_qs);
    let ks_f = upload_f32(&backend, &init_ks);
    let vs_f = upload_f32(&backend, &init_vs);
    let st_f = upload_f32(&backend, &init_st);
    let q_dst_f = shiso_core::alloc(&backend, u64::from(rows * q_ch) * 4).expect("qd");
    let k_dst_f = shiso_core::alloc(&backend, u64::from(rows * k_ch) * 4).expect("kd");
    let v_dst_f = shiso_core::alloc(&backend, u64::from(rows * v_ch) * 4).expect("vd");
    let out_f = shiso_core::alloc(&backend, u64::from(rows * v_out) * 4).expect("out");
    let q_snaps = shiso_core::alloc(&backend, u64::from((rows - 1) * lags * q_ch) * 4).expect("qs");
    let k_snaps = shiso_core::alloc(&backend, u64::from((rows - 1) * lags * k_ch) * 4).expect("ks");
    let v_snaps = shiso_core::alloc(&backend, u64::from((rows - 1) * lags * v_ch) * 4).expect("vs");
    let st_snaps =
        shiso_core::alloc(&backend, u64::from(rows - 1) * (state_elems as u64) * 4).expect("ss");

    ops::gdp_conv1d_silu_qkv_snap(
        backend.as_ref(),
        GdpConvQkvSnapArgs {
            rows,
            q_channels: q_ch,
            k_channels: k_ch,
            v_channels: v_ch,
            kernel_size: conv_k,
            save_snaps: 1,
        },
        &GdpConvQkvSnapViews {
            q_src: q_raw.view(),
            k_src: k_raw.view(),
            v_src: v_raw.view(),
            q_w: q_w.view(),
            k_w: k_w.view(),
            v_w: v_w.view(),
            q_state: qs_f.view(),
            k_state: ks_f.view(),
            v_state: vs_f.view(),
            q_dst: q_dst_f.view(),
            k_dst: k_dst_f.view(),
            v_dst: v_dst_f.view(),
            q_snaps: q_snaps.view(),
            k_snaps: k_snaps.view(),
            v_snaps: v_snaps.view(),
        },
    )
    .expect("fused conv");
    ops::gdp_recurrence_snap(
        backend.as_ref(),
        GdpRecSnapArgs {
            rows,
            n_heads,
            qk_dim,
            v_dim,
            num_householder: nhh,
            save_snaps: 1,
            eps: 1e-6,
            q_scale: (qk_dim as f32).powf(-0.5),
        },
        &GdpRecurrenceViews {
            q: q_dst_f.view(),
            k: k_dst_f.view(),
            v: v_dst_f.view(),
            decay_in: decay.view(),
            beta_in: beta.view(),
            a_log: a_log.view(),
            dt_bias: dt_bias.view(),
            state: st_f.view(),
            out: out_f.view(),
        },
        st_snaps.view(),
    )
    .expect("fused rec");

    assert!(
        max_abs_diff(
            &read_f32(&backend, &out_f, (rows * v_out) as usize),
            &read_f32(&backend, &out_ref, (rows * v_out) as usize),
        ) < 1e-5
    );
    assert!(
        max_abs_diff(
            &read_f32(&backend, &st_f, state_elems),
            &read_f32(&backend, &st_ref, state_elems),
        ) < 1e-5
    );
    let got_q_snaps = read_f32(&backend, &q_snaps, ((rows - 1) * lags * q_ch) as usize);
    let got_st_snaps = read_f32(&backend, &st_snaps, ((rows - 1) as usize) * state_elems);
    for s in 0..(rows - 1) as usize {
        let q_len = (lags * q_ch) as usize;
        assert!(
            max_abs_diff(&got_q_snaps[s * q_len..(s + 1) * q_len], &ref_qs_snaps[s]) < 1e-5,
            "q_conv snapshot {s} mismatch"
        );
        assert!(
            max_abs_diff(
                &got_st_snaps[s * state_elems..(s + 1) * state_elems],
                &ref_st_snaps[s],
            ) < 1e-5,
            "state snapshot {s} mismatch"
        );
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn moe_dead_weight_compacted_sparse_matches_dense_baseline() {
    use shiso_models::nemochonk::ops::{
        self, ExpertMeta, MoePlanArgs, MoeW1Args, MoeW1CompactArgs, MoeW1CompactViews, MoeW2Args,
        MoeW2SparseArgs, MoeW2SparseViews,
    };

    let Some(gpu) = open_gpu() else { return };
    let backend = Arc::clone(gpu.device());

    let ne = 4usize;
    let ld = 768usize;
    let eh = 4096usize;
    let w1_row_bytes = ld / 2;
    let s1_row_bytes = ld / 32;
    let half_eh = eh / 2;
    let n_blks = eh / 32;

    // Build deterministic dense MXFP4 weights and inject exact-zero (±0.0) dead w2 columns
    // scattered across mixed 32-col blocks while keeping paired w1 rows nonzero.
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let mut next_u8 = || -> u8 {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (rng >> 56) as u8
    };

    let mut w1_dense = vec![0u8; ne * eh * w1_row_bytes];
    let mut s1_dense = vec![0u8; ne * eh * s1_row_bytes];
    let mut w2_dense = vec![0u8; ne * ld * half_eh];
    let mut s2_dense = vec![0u8; ne * ld * n_blks];
    for b in &mut w1_dense {
        *b = next_u8() | 0x11; // ensure nonzero w1 rows even into dead w2 columns
    }
    for s in &mut s1_dense {
        *s = 124 + (next_u8() % 6);
    }
    for b in &mut w2_dense {
        *b = next_u8();
    }
    for s in &mut s2_dense {
        *s = 124 + (next_u8() % 6);
    }

    // Zero ~18% of w2 columns with alternating +0.0 (0x0) and -0.0 (0x8) nibbles across all 768 rows.
    for e in 0..ne {
        let w2_e = &mut w2_dense[e * ld * half_eh..(e + 1) * ld * half_eh];
        for c in 0..eh {
            if (c * 7 + e * 13) % 11 < 2 {
                let cb = c >> 1;
                let mask = if (c & 1) == 0 { 0xF0u8 } else { 0x0Fu8 };
                let zero_nib = if (c & 2) == 0 { 0x0u8 } else { 0x8u8 }; // +0.0 vs -0.0
                let ins = if (c & 1) == 0 {
                    zero_nib
                } else {
                    zero_nib << 4
                };
                for r in 0..ld {
                    w2_e[r * half_eh + cb] = (w2_e[r * half_eh + cb] & mask) | ins;
                }
            }
        }
    }

    // Build compacted w1 + column-major w2 + block-major s2 matching `stream.rs`.
    let mut w1_comp = Vec::new();
    let mut s1_comp = Vec::new();
    let mut w2_col = Vec::new();
    let mut s2_blk = Vec::new();
    let mut live_blk_idx = Vec::new();
    let mut meta = Vec::new();
    let mut per_expert_live = Vec::with_capacity(ne);
    let mut max_live = 0u32;
    let mut total_live = 0u32;

    for e in 0..ne {
        let w1_e = &w1_dense[e * eh * w1_row_bytes..(e + 1) * eh * w1_row_bytes];
        let s1_e = &s1_dense[e * eh * s1_row_bytes..(e + 1) * eh * s1_row_bytes];
        let w2_e = &w2_dense[e * ld * half_eh..(e + 1) * ld * half_eh];
        let s2_e = &s2_dense[e * ld * n_blks..(e + 1) * ld * n_blks];

        let mut col_or = vec![0u8; half_eh];
        for r in 0..ld {
            for cb in 0..half_eh {
                col_or[cb] |= w2_e[r * half_eh + cb];
            }
        }
        let mut live = Vec::new();
        for (cb, &b) in col_or.iter().enumerate() {
            if (b & 0x07) != 0 {
                live.push(cb * 2);
            }
            if (b & 0x70) != 0 {
                live.push(cb * 2 + 1);
            }
        }
        assert!(live.len() < eh, "expected dead columns to be pruned");
        meta.push(ExpertMeta {
            offset: total_live,
            n_live: live.len() as u32,
        });
        total_live += live.len() as u32;
        max_live = max_live.max(live.len() as u32);

        for &c in &live {
            w1_comp.extend_from_slice(&w1_e[c * w1_row_bytes..(c + 1) * w1_row_bytes]);
            s1_comp.extend_from_slice(&s1_e[c * s1_row_bytes..(c + 1) * s1_row_bytes]);
            live_blk_idx.push((c >> 5) as u8);
            let cb = c >> 1;
            let sh = (c & 1) * 4;
            for k in 0..w1_row_bytes {
                let n0 = (w2_e[(2 * k) * half_eh + cb] >> sh) & 0x0F;
                let n1 = (w2_e[(2 * k + 1) * half_eh + cb] >> sh) & 0x0F;
                w2_col.push(n0 | (n1 << 4));
            }
        }
        for b in 0..n_blks {
            for r in 0..ld {
                s2_blk.push(s2_e[r * n_blks + b]);
            }
        }
        per_expert_live.push(live);
    }

    let w1_dense_d = upload_u8(&backend, &w1_dense);
    let s1_dense_d = upload_u8(&backend, &s1_dense);
    let w2_dense_d = upload_u8(&backend, &w2_dense);
    let s2_dense_d = upload_u8(&backend, &s2_dense);

    let w1_comp_d = upload_u8(&backend, &w1_comp);
    let s1_comp_d = upload_u8(&backend, &s1_comp);
    let w2_col_d = upload_u8(&backend, &w2_col);
    let s2_blk_d = upload_u8(&backend, &s2_blk);
    let blk_idx_d = upload_u8(&backend, &live_blk_idx);
    let meta_bytes: Vec<u8> = meta
        .iter()
        .flat_map(|m| [m.offset.to_le_bytes(), m.n_live.to_le_bytes()].concat())
        .collect();
    let meta_d = upload_u8(&backend, &meta_bytes);

    for (rows, top_k, ids) in [
        (1u32, 2u32, vec![1u32, 3]),
        (4u32, 2u32, vec![0u32, 2, 2, 1, 3, 0, 1, 2]),
    ] {
        let total_pairs = rows * top_k;
        let max_items = total_pairs;
        let mask_words = (eh as u32).div_ceil(32);
        let x_d = upload_f32(
            &backend,
            &deterministic_vec(rows as usize * ld, 601 + u64::from(rows), 0.15),
        );
        let ids_d = upload_u32(&backend, &ids);
        let act_ref =
            shiso_core::alloc(&backend, u64::from(total_pairs) * eh as u64 * 4).expect("act");
        let out_ref =
            shiso_core::alloc(&backend, u64::from(total_pairs) * ld as u64 * 4).expect("out");
        let act_fast =
            shiso_core::alloc(&backend, u64::from(total_pairs) * eh as u64 * 4).expect("act");
        let mask_fast =
            shiso_core::alloc(&backend, u64::from(total_pairs * mask_words) * 4).expect("m");
        let out_fast =
            shiso_core::alloc(&backend, u64::from(total_pairs) * ld as u64 * 4).expect("out");
        let sorted = shiso_core::alloc(&backend, u64::from(total_pairs) * 4).expect("sp");
        let items = shiso_core::alloc(&backend, u64::from(max_items) * 16).expect("it");
        let num_items = shiso_core::alloc(&backend, 4).expect("ni");

        // Dense baseline
        ops::moe_mxfp4_w1(
            backend.as_ref(),
            MoeW1Args {
                rows,
                top_k,
                in_dim: ld as u32,
                out_dim: eh as u32,
                clamp_scale: 16.0,
            },
            x_d.view(),
            w1_dense_d.view(),
            s1_dense_d.view(),
            ids_d.view(),
            act_ref.view(),
        )
        .expect("dense w1");
        ops::moe_mxfp4_w2(
            backend.as_ref(),
            MoeW2Args {
                rows,
                top_k,
                in_dim: eh as u32,
                out_dim: ld as u32,
            },
            act_ref.view(),
            w2_dense_d.view(),
            s2_dense_d.view(),
            ids_d.view(),
            out_ref.view(),
        )
        .expect("dense w2");

        // Compacted sparse path
        ops::moe_plan_groups(
            backend.as_ref(),
            MoePlanArgs {
                rows,
                top_k,
                n_experts: ne as u32,
                max_items,
            },
            ids_d.view(),
            sorted.view(),
            items.view(),
            num_items.view(),
        )
        .expect("plan");
        ops::moe_mxfp4_w1_compact_grouped(
            backend.as_ref(),
            MoeW1CompactArgs {
                rows,
                top_k,
                in_dim: ld as u32,
                max_out_dim: eh as u32,
                mask_words,
                clamp_scale: 16.0,
            },
            max_live,
            max_items,
            &MoeW1CompactViews {
                input: x_d.view(),
                w1_compact: w1_comp_d.view(),
                s1_compact: s1_comp_d.view(),
                meta: meta_d.view(),
                sorted_pairs: sorted.view(),
                items: items.view(),
                num_items: num_items.view(),
                act_out: act_fast.view(),
                act_mask: mask_fast.view(),
            },
        )
        .expect("compact w1");
        ops::moe_mxfp4_w2_colmajor_sparse(
            backend.as_ref(),
            MoeW2SparseArgs {
                rows,
                top_k,
                max_in_dim: eh as u32,
                out_dim: ld as u32,
                orig_k_blocks: n_blks as u32,
                mask_words,
            },
            max_items,
            &MoeW2SparseViews {
                act: act_fast.view(),
                act_mask: mask_fast.view(),
                w2_col: w2_col_d.view(),
                s2_blk: s2_blk_d.view(),
                live_blk_idx: blk_idx_d.view(),
                meta: meta_d.view(),
                sorted_pairs: sorted.view(),
                items: items.view(),
                num_items: num_items.view(),
                slots_out: out_fast.view(),
            },
        )
        .expect("sparse w2");

        let got_act = read_f32(&backend, &act_fast, (total_pairs as usize) * eh);
        let want_act = read_f32(&backend, &act_ref, (total_pairs as usize) * eh);
        let mut max_act_err = 0.0_f32;
        for pair in 0..total_pairs as usize {
            let e = ids[pair] as usize;
            let live_cols = &per_expert_live[e];
            for (j, &c) in live_cols.iter().enumerate() {
                let g = got_act[pair * eh + j];
                let w = want_act[pair * eh + c];
                max_act_err = max_act_err.max((g - w).abs() / w.abs().max(1.0));
            }
        }
        assert!(
            max_act_err < 5e-5,
            "compacted w1 activation mismatch (rows={rows}, max_act_rel={max_act_err})"
        );

        let got = read_f32(&backend, &out_fast, (total_pairs as usize) * ld);
        let want = read_f32(&backend, &out_ref, (total_pairs as usize) * ld);
        let max_abs = max_abs_diff(&got, &want);
        // Scale error against RMS of the output vector (individual random dot entries cancel near 0).
        let rms = (want
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / want.len() as f64)
            .sqrt() as f32;
        assert!(
            max_abs / rms.max(1.0) < 1e-5,
            "compacted sparse MoE diverged from dense baseline (rows={rows}, max_abs={max_abs}, rms={rms})"
        );
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn lm_head_q4_greedy_and_q2_draft_match_bf16_oracle() {
    use shiso_models::nemochonk::ops::{
        self, ArgmaxArgs, DRAFT_Q2_SCREEN_BLOCKS, LM_XPACK_STRIDE_U32, LinearArgs, LmHeadPackViews,
        LmHeadQ2DraftViews, LmHeadQ4GreedyViews, LmPackArgs, LmScreenArgs, Q4_REFINE_STAGE1_BLOCKS,
        SuppressArgs, TARGET_Q4_SURVIVOR_CAP,
    };

    let Some(gpu) = open_gpu() else { return };
    let backend = Arc::clone(gpu.device());
    let vocab = 8192u32;
    let in_dim = 3072u32;
    let rows = 4u32;

    let w_f32 = deterministic_vec((vocab * in_dim) as usize, 701, 0.04);
    let w_bf16: Vec<u16> = w_f32.iter().copied().map(bf16_from_f32).collect();
    let w_dev = upload_u16(&backend, &w_bf16);
    // Construct realistic hidden states aligned with distinct top-1 / top-2 vocab rows
    // (pure white noise has no signal above the quantization error floor and tests overflow).
    let mut x_host = deterministic_vec((rows * in_dim) as usize, 702, 0.05);
    let target_pairs = [(1234usize, 5678usize), (777, 4321), (8000, 19), (42, 4099)];
    for (r, &(t1, t2)) in target_pairs.iter().enumerate() {
        for d in 0..in_dim as usize {
            x_host[r * in_dim as usize + d] +=
                2.5 * w_f32[t1 * in_dim as usize + d] + 2.1 * w_f32[t2 * in_dim as usize + d];
        }
    }
    let x_dev = upload_f32(&backend, &x_host);

    let q4 = shiso_core::alloc(&backend, u64::from(vocab) * u64::from(in_dim / 2)).expect("q4");
    let s4 =
        shiso_core::alloc(&backend, u64::from(vocab) * u64::from(in_dim / 64) * 2).expect("s4");
    let err_norm = shiso_core::alloc(&backend, u64::from(vocab) * 8).expect("en");
    let q2 = shiso_core::alloc(&backend, u64::from(vocab) * u64::from(in_dim / 8)).expect("q2");
    let s2 = shiso_core::alloc(&backend, u64::from(vocab) * 2).expect("s2");

    ops::lm_head_pack_shadows(
        backend.as_ref(),
        LmPackArgs { vocab, in_dim },
        &LmHeadPackViews {
            w_bf16: w_dev.view(),
            q4_out: q4.view(),
            s4_out: s4.view(),
            err_norm_out: err_norm.view(),
            q2_out: q2.view(),
            s2_out: s2.view(),
        },
    )
    .expect("pack shadows");

    // Exact BF16 oracle (unsuppressed)
    let logits_ref = shiso_core::alloc(&backend, u64::from(rows * vocab) * 4).expect("l");
    let picks_ref = shiso_core::alloc(&backend, u64::from(rows) * 4).expect("pr");
    ops::linear_bf16_direct(
        backend.as_ref(),
        LinearArgs {
            rows,
            in_dim,
            out_dim: vocab,
        },
        x_dev.view(),
        w_dev.view(),
        logits_ref.view(),
    )
    .expect("ref linear");
    ops::argmax_f32(
        backend.as_ref(),
        ArgmaxArgs { rows, vocab },
        logits_ref.view(),
        picks_ref.view(),
    )
    .expect("ref argmax");
    let want_unsup = read_i32(&backend, &picks_ref, rows as usize);

    // Exact Q4 Cauchy-Schwarz screen + refine (unsuppressed)
    let norm_x =
        shiso_core::alloc(&backend, u64::from(rows * LM_XPACK_STRIDE_U32) * 4).expect("nx");
    let best_lb = shiso_core::alloc(&backend, u64::from(rows) * 4).expect("lb");
    let best_pair = shiso_core::alloc(&backend, u64::from(rows) * 8).expect("bp");
    let ub = shiso_core::alloc(&backend, u64::from(rows * vocab) * 4).expect("ub");
    let surv =
        shiso_core::alloc(&backend, u64::from(rows * TARGET_Q4_SURVIVOR_CAP) * 4).expect("sv");
    let scnt = shiso_core::alloc(&backend, u64::from(rows) * 4).expect("sc");
    let q4_pval =
        shiso_core::alloc(&backend, u64::from(rows * Q4_REFINE_STAGE1_BLOCKS) * 4).expect("pv");
    let q4_pidx =
        shiso_core::alloc(&backend, u64::from(rows * Q4_REFINE_STAGE1_BLOCKS) * 4).expect("pi");
    let picks_q4 = shiso_core::alloc(&backend, u64::from(rows) * 4).expect("pq");
    let dummy_mask = upload_u32(&backend, &[0u32]);

    ops::lm_head_q4_greedy(
        backend.as_ref(),
        LmScreenArgs {
            rows,
            vocab,
            in_dim,
            has_suppressed: 0,
        },
        TARGET_Q4_SURVIVOR_CAP,
        &LmHeadQ4GreedyViews {
            x: x_dev.view(),
            w_bf16: w_dev.view(),
            q4: q4.view(),
            s4: s4.view(),
            err_norm: err_norm.view(),
            suppressed_mask: dummy_mask.view(),
            norm_x: norm_x.view(),
            best_lb_ord: best_lb.view(),
            best_approx_pair: best_pair.view(),
            ub: ub.view(),
            survivors: surv.view(),
            surv_count: scnt.view(),
            part_val: q4_pval.view(),
            part_idx: q4_pidx.view(),
            picks: picks_q4.view(),
        },
    )
    .expect("q4 greedy");
    assert_eq!(
        read_i32(&backend, &picks_q4, rows as usize),
        want_unsup,
        "Q4 Cauchy-Schwarz greedy must match exact BF16 oracle"
    );

    // Suppress the winning tokens from every row and re-verify exact suppressed parity!
    let sup_ids: Vec<u32> = want_unsup.iter().map(|&p| p as u32).collect();
    let sup_dev = upload_u32(&backend, &sup_ids);
    let mut mask_host = vec![0u32; vocab.div_ceil(32) as usize];
    for &id in &sup_ids {
        mask_host[(id >> 5) as usize] |= 1u32 << (id & 31);
    }
    let mask_dev = upload_u32(&backend, &mask_host);

    ops::suppress_logits_f32(
        backend.as_ref(),
        SuppressArgs {
            rows,
            vocab,
            n_suppressed: sup_ids.len() as u32,
        },
        sup_dev.view(),
        logits_ref.view(),
    )
    .expect("suppress ref");
    ops::argmax_f32(
        backend.as_ref(),
        ArgmaxArgs { rows, vocab },
        logits_ref.view(),
        picks_ref.view(),
    )
    .expect("ref argmax sup");
    let want_sup = read_i32(&backend, &picks_ref, rows as usize);

    ops::lm_head_q4_greedy(
        backend.as_ref(),
        LmScreenArgs {
            rows,
            vocab,
            in_dim,
            has_suppressed: 1,
        },
        TARGET_Q4_SURVIVOR_CAP,
        &LmHeadQ4GreedyViews {
            x: x_dev.view(),
            w_bf16: w_dev.view(),
            q4: q4.view(),
            s4: s4.view(),
            err_norm: err_norm.view(),
            suppressed_mask: mask_dev.view(),
            norm_x: norm_x.view(),
            best_lb_ord: best_lb.view(),
            best_approx_pair: best_pair.view(),
            ub: ub.view(),
            survivors: surv.view(),
            surv_count: scnt.view(),
            part_val: q4_pval.view(),
            part_idx: q4_pidx.view(),
            picks: picks_q4.view(),
        },
    )
    .expect("q4 greedy sup");
    assert_eq!(
        read_i32(&backend, &picks_q4, rows as usize),
        want_sup,
        "suppressed Q4 Cauchy-Schwarz greedy must match exact BF16 oracle"
    );

    // Q2 draft head writes directly into `step_tokens[1]` and respects suppression mask!
    let cand_ids = shiso_core::alloc(&backend, u64::from(DRAFT_Q2_SCREEN_BLOCKS) * 4).expect("c");
    let part_val = shiso_core::alloc(&backend, 32 * 4).expect("pv");
    let part_idx = shiso_core::alloc(&backend, 32 * 4).expect("pi");
    let step_tokens = upload_u32(&backend, &[0u32, 0u32]);
    ops::lm_head_q2_draft(
        backend.as_ref(),
        LmScreenArgs {
            rows: 1,
            vocab,
            in_dim,
            has_suppressed: 1,
        },
        1,
        &LmHeadQ2DraftViews {
            x: x_dev.slice(0, u64::from(in_dim) * 4).expect("x0"),
            w_bf16: w_dev.view(),
            q2: q2.view(),
            s2: s2.view(),
            suppressed_mask: mask_dev.view(),
            cand_ids: cand_ids.view(),
            part_val: part_val.view(),
            part_idx: part_idx.view(),
            step_tokens: step_tokens.view(),
        },
    )
    .expect("q2 draft");
    let step_out = read_i32(&backend, &step_tokens, 2);
    assert_eq!(
        step_out[1], want_sup[0],
        "Q1 draft 512-candidate refinement should match exact row-0 top-1 on 8K vocab"
    );
}

#[test]
#[ignore = "requires a CUDA device"]
fn fused_megakernels_match_unfused_baseline() {
    use shiso_models::nemochonk::ops::{
        self, LinearArgs, LinearRelu2Args, LinearWideWriteArgs, LinearWideWriteViews, MoePlanArgs,
        MoeReduceSplitArgs, MoeW1Args, MoeW1W2FusedArgs, MoeW1W2FusedViews, MoeW2Args,
        WideWriteViews,
    };

    let Some(gpu) = open_gpu() else { return };
    let backend = Arc::clone(gpu.device());

    // 1. Verify `linear_bf16_v8_relu2` and `linear_bf16_v8_wide_write` (with & without extra)
    //    for rows = 1 and rows = 4.
    let d_in = 768u32;
    let d_out = 512u32;
    let num_streams = 3u32;
    let max_forget = 0.1_f32;
    let clamp_scale = 16.0_f32;

    let w_f32 = deterministic_vec((d_out * d_in) as usize, 801, 0.08);
    let w_bf16: Vec<u16> = w_f32.iter().copied().map(bf16_from_f32).collect();
    let w_dev = upload_u16(&backend, &w_bf16);
    let wl: Vec<u16> = vec![bf16_from_f32(-0.3), bf16_from_f32(0.2), bf16_from_f32(0.7)];
    let rl: Vec<u16> = vec![bf16_from_f32(0.5), bf16_from_f32(-0.4), bf16_from_f32(0.1)];
    let wl_dev = upload_u16(&backend, &wl);
    let rl_dev = upload_u16(&backend, &rl);

    for rows in [1u32, 4u32] {
        let x_host = deterministic_vec((rows * d_in) as usize, 810 + u64::from(rows), 0.25);
        let x_dev = upload_f32(&backend, &x_host);
        let extra_host = deterministic_vec((rows * d_out) as usize, 820 + u64::from(rows), 0.2);
        let extra_dev = upload_f32(&backend, &extra_host);
        let streams_init = deterministic_vec(
            (rows * num_streams * d_out) as usize,
            830 + u64::from(rows),
            0.3,
        );

        // (a) linear_bf16_v8_relu2 vs linear_bf16_v8 + clamped_relu2_f32
        let ref_lin = shiso_core::alloc(&backend, u64::from(rows * d_out) * 4).expect("rl");
        let got_relu2 = shiso_core::alloc(&backend, u64::from(rows * d_out) * 4).expect("gr");
        ops::linear_bf16_v8(
            backend.as_ref(),
            LinearArgs {
                rows,
                in_dim: d_in,
                out_dim: d_out,
            },
            x_dev.view(),
            w_dev.view(),
            ref_lin.view(),
        )
        .expect("ref lin");
        ops::clamped_relu2_f32(
            backend.as_ref(),
            rows * d_out,
            clamp_scale,
            ref_lin.view(),
            ref_lin.view(),
        )
        .expect("ref relu2");
        ops::linear_bf16_v8_relu2(
            backend.as_ref(),
            LinearRelu2Args {
                rows,
                in_dim: d_in,
                out_dim: d_out,
                clamp_scale,
            },
            x_dev.view(),
            w_dev.view(),
            got_relu2.view(),
        )
        .expect("fused relu2");
        let d_relu = max_abs_diff(
            &read_f32(&backend, &got_relu2, (rows * d_out) as usize),
            &read_f32(&backend, &ref_lin, (rows * d_out) as usize),
        );
        assert!(
            d_relu < 1e-5,
            "linear_bf16_v8_relu2 mismatch (rows={rows}, diff={d_relu})"
        );

        // (b) linear_bf16_v8_wide_write without extra_update
        let st_ref = upload_f32(&backend, &streams_init);
        let st_got = upload_f32(&backend, &streams_init);
        ops::linear_bf16_v8(
            backend.as_ref(),
            LinearArgs {
                rows,
                in_dim: d_in,
                out_dim: d_out,
            },
            x_dev.view(),
            w_dev.view(),
            ref_lin.view(),
        )
        .expect("ref lin2");
        ops::wide_write_f32(
            backend.as_ref(),
            rows,
            d_out,
            num_streams,
            max_forget,
            &WideWriteViews {
                streams: st_ref.view(),
                update: ref_lin.view(),
                extra_update: None,
                write_logit: wl_dev.view(),
                retention_logit: rl_dev.view(),
            },
        )
        .expect("ref ww");
        ops::linear_bf16_v8_wide_write(
            backend.as_ref(),
            LinearWideWriteArgs {
                rows,
                in_dim: d_in,
                out_dim: d_out,
                num_streams,
                has_extra: 0,
                max_forget,
            },
            &LinearWideWriteViews {
                x: x_dev.view(),
                w: w_dev.view(),
                streams: st_got.view(),
                extra_update: None,
                write_logit: wl_dev.view(),
                retention_logit: rl_dev.view(),
            },
        )
        .expect("fused ww");
        let d_ww = max_abs_diff(
            &read_f32(&backend, &st_got, streams_init.len()),
            &read_f32(&backend, &st_ref, streams_init.len()),
        );
        assert!(
            d_ww < 1e-5,
            "linear_bf16_v8_wide_write mismatch (rows={rows}, diff={d_ww})"
        );

        // (c) linear_bf16_v8_wide_write with extra_update
        let st_ref2 = upload_f32(&backend, &streams_init);
        let st_got2 = upload_f32(&backend, &streams_init);
        ops::wide_write_f32(
            backend.as_ref(),
            rows,
            d_out,
            num_streams,
            max_forget,
            &WideWriteViews {
                streams: st_ref2.view(),
                update: ref_lin.view(),
                extra_update: Some(extra_dev.view()),
                write_logit: wl_dev.view(),
                retention_logit: rl_dev.view(),
            },
        )
        .expect("ref ww2");
        ops::linear_bf16_v8_wide_write(
            backend.as_ref(),
            LinearWideWriteArgs {
                rows,
                in_dim: d_in,
                out_dim: d_out,
                num_streams,
                has_extra: 1,
                max_forget,
            },
            &LinearWideWriteViews {
                x: x_dev.view(),
                w: w_dev.view(),
                streams: st_got2.view(),
                extra_update: Some(extra_dev.view()),
                write_logit: wl_dev.view(),
                retention_logit: rl_dev.view(),
            },
        )
        .expect("fused ww extra");
        let d_ww2 = max_abs_diff(
            &read_f32(&backend, &st_got2, streams_init.len()),
            &read_f32(&backend, &st_ref2, streams_init.len()),
        );
        assert!(
            d_ww2 < 1e-5,
            "linear_bf16_v8_wide_write (extra) mismatch (rows={rows}, diff={d_ww2})"
        );
    }

    // 2. Verify fused single-launch MXFP4 W1+ReLU²+W2 + split reduce vs dense W1+W2+reduce.
    let ne = 4usize;
    let ld = 768usize;
    let eh = 256usize;
    let n_blks = eh / 32;
    let w1_row_bytes = ld / 2;
    let s1_row_bytes = ld / 32;
    let half_eh = eh / 2;

    let mut w1_dense = Vec::new();
    let mut s1_dense = Vec::new();
    let mut w2_dense = Vec::new();
    let mut s2_dense = Vec::new();
    let mut w1_comp = Vec::new();
    let mut s1_comp = Vec::new();
    let mut w2_col = Vec::new();
    let mut s2_blk = Vec::new();
    let mut live_blk_idx = Vec::new();
    let mut meta = Vec::new();
    let mut rng = 0x51a7_92c3_1104_88ef_u64;
    let mut next_u8 = || -> u8 {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (rng >> 56) as u8
    };
    let mut offset = 0u32;
    for e in 0..ne {
        let mut w1_e = vec![0u8; eh * w1_row_bytes];
        let mut s1_e = vec![125u8; eh * s1_row_bytes];
        let mut w2_e = vec![0u8; ld * half_eh];
        let mut s2_e = vec![125u8; ld * n_blks];
        for b in &mut w1_e {
            *b = next_u8();
        }
        for b in &mut s1_e {
            *b = 123 + (next_u8() % 5);
        }
        for b in &mut w2_e {
            *b = next_u8();
        }
        for b in &mut s2_e {
            *b = 123 + (next_u8() % 5);
        }
        let dead_start = (e * 19) % (eh - 32);
        for c in dead_start..dead_start + 27 {
            let cb = c >> 1;
            let mask = if (c & 1) == 0 { 0xF0u8 } else { 0x0Fu8 };
            for r in 0..ld {
                w2_e[r * half_eh + cb] &= mask;
            }
        }
        let mut live = Vec::new();
        for c in 0..eh {
            let cb = c >> 1;
            let sh = (c & 1) * 4;
            let is_dead = (0..ld).all(|r| (w2_e[r * half_eh + cb] >> sh).trailing_zeros() >= 3);
            if !is_dead {
                live.push(c);
            }
        }
        meta.push(ops::ExpertMeta {
            offset,
            n_live: live.len() as u32,
        });
        offset += live.len() as u32;
        w1_dense.extend_from_slice(&w1_e);
        s1_dense.extend_from_slice(&s1_e);
        w2_dense.extend_from_slice(&w2_e);
        s2_dense.extend_from_slice(&s2_e);
        for &c in &live {
            w1_comp.extend_from_slice(&w1_e[c * w1_row_bytes..(c + 1) * w1_row_bytes]);
            s1_comp.extend_from_slice(&s1_e[c * s1_row_bytes..(c + 1) * s1_row_bytes]);
            live_blk_idx.push((c >> 5) as u8);
            let cb = c >> 1;
            let sh = (c & 1) * 4;
            for k in 0..w1_row_bytes {
                let n0 = (w2_e[(2 * k) * half_eh + cb] >> sh) & 0x0F;
                let n1 = (w2_e[(2 * k + 1) * half_eh + cb] >> sh) & 0x0F;
                w2_col.push(n0 | (n1 << 4));
            }
        }
        for b in 0..n_blks {
            for r in 0..ld {
                s2_blk.push(s2_e[r * n_blks + b]);
            }
        }
    }

    let w1_dense_d = upload_u8(&backend, &w1_dense);
    let s1_dense_d = upload_u8(&backend, &s1_dense);
    let w2_dense_d = upload_u8(&backend, &w2_dense);
    let s2_dense_d = upload_u8(&backend, &s2_dense);
    let w1_comp_d = upload_u8(&backend, &w1_comp);
    let s1_comp_d = upload_u8(&backend, &s1_comp);
    let w2_col_d = upload_u8(&backend, &w2_col);
    let s2_blk_d = upload_u8(&backend, &s2_blk);
    let blk_idx_d = upload_u8(&backend, &live_blk_idx);
    let meta_bytes: Vec<u8> = meta
        .iter()
        .flat_map(|m| [m.offset.to_le_bytes(), m.n_live.to_le_bytes()].concat())
        .collect();
    let meta_d = upload_u8(&backend, &meta_bytes);

    for (rows, top_k, k_splits, ids) in [
        (1u32, 2u32, 8u32, vec![1u32, 3]),
        (4u32, 2u32, 6u32, vec![0u32, 2, 2, 1, 3, 0, 1, 2]),
    ] {
        let total_pairs = rows * top_k;
        let x_d = upload_f32(
            &backend,
            &deterministic_vec(rows as usize * ld, 901 + u64::from(rows), 0.15),
        );
        let ids_d = upload_u32(&backend, &ids);
        let wts_d = upload_f32(
            &backend,
            &deterministic_vec(total_pairs as usize, 911 + u64::from(rows), 0.5)
                .into_iter()
                .map(|v| v.abs() + 0.1)
                .collect::<Vec<_>>(),
        );
        let act_ref =
            shiso_core::alloc(&backend, u64::from(total_pairs) * eh as u64 * 4).expect("act");
        let slots_ref =
            shiso_core::alloc(&backend, u64::from(total_pairs) * ld as u64 * 4).expect("sr");
        let out_ref = shiso_core::alloc(&backend, u64::from(rows) * ld as u64 * 4).expect("or");
        let slots_part =
            shiso_core::alloc(&backend, u64::from(total_pairs * k_splits) * ld as u64 * 4)
                .expect("sp");
        let out_fused = shiso_core::alloc(&backend, u64::from(rows) * ld as u64 * 4).expect("of");
        let sorted = shiso_core::alloc(&backend, u64::from(total_pairs) * 4).expect("srt");
        let items = shiso_core::alloc(&backend, u64::from(total_pairs) * 16).expect("it");
        let num_items = shiso_core::alloc(&backend, 4).expect("ni");

        ops::moe_mxfp4_w1(
            backend.as_ref(),
            MoeW1Args {
                rows,
                top_k,
                in_dim: ld as u32,
                out_dim: eh as u32,
                clamp_scale,
            },
            x_d.view(),
            w1_dense_d.view(),
            s1_dense_d.view(),
            ids_d.view(),
            act_ref.view(),
        )
        .expect("dense w1");
        ops::moe_mxfp4_w2(
            backend.as_ref(),
            MoeW2Args {
                rows,
                top_k,
                in_dim: eh as u32,
                out_dim: ld as u32,
            },
            act_ref.view(),
            w2_dense_d.view(),
            s2_dense_d.view(),
            ids_d.view(),
            slots_ref.view(),
        )
        .expect("dense w2");
        ops::moe_reduce_topk(
            backend.as_ref(),
            MoeW2Args {
                rows,
                top_k,
                in_dim: eh as u32,
                out_dim: ld as u32,
            },
            slots_ref.view(),
            wts_d.view(),
            out_ref.view(),
        )
        .expect("dense reduce");

        ops::moe_plan_groups(
            backend.as_ref(),
            MoePlanArgs {
                rows,
                top_k,
                n_experts: ne as u32,
                max_items: total_pairs,
            },
            ids_d.view(),
            sorted.view(),
            items.view(),
            num_items.view(),
        )
        .expect("plan");
        ops::moe_mxfp4_w1w2_fused(
            backend.as_ref(),
            MoeW1W2FusedArgs {
                rows,
                top_k,
                in_dim: ld as u32,
                out_dim: ld as u32,
                orig_k_blocks: n_blks as u32,
                k_splits,
                clamp_scale,
            },
            total_pairs,
            &MoeW1W2FusedViews {
                input: x_d.view(),
                w1_compact: w1_comp_d.view(),
                s1_compact: s1_comp_d.view(),
                w2_col: w2_col_d.view(),
                s2_blk: s2_blk_d.view(),
                live_blk_idx: blk_idx_d.view(),
                meta: meta_d.view(),
                sorted_pairs: sorted.view(),
                items: items.view(),
                num_items: num_items.view(),
                slots_part: slots_part.view(),
            },
        )
        .expect("fused w1w2");
        ops::moe_reduce_topk_split(
            backend.as_ref(),
            MoeReduceSplitArgs {
                rows,
                top_k,
                dim: ld as u32,
                k_splits,
            },
            slots_part.view(),
            wts_d.view(),
            out_fused.view(),
        )
        .expect("split reduce");

        let got = read_f32(&backend, &out_fused, (rows as usize) * ld);
        let want = read_f32(&backend, &out_ref, (rows as usize) * ld);
        let max_abs = max_abs_diff(&got, &want);
        let rms = (want
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / want.len() as f64)
            .sqrt() as f32;
        assert!(
            max_abs / rms.max(1.0) < 1e-5,
            "fused W1+ReLU²+W2 MoE diverged from dense baseline (rows={rows}, max_abs={max_abs}, rms={rms})"
        );
    }
}
