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
    decode_projection_packing,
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

    // Disk checkpointing is supported and opens cleanly when no sessions are active.
    let ckpt_tmp = tempfile::tempdir().expect("tempdir for kv_enable");
    model
        .kv_enable(&shiso_engine::CkptConfig::new(
            ckpt_tmp.path().to_path_buf(),
        ))
        .expect("kv_enable should succeed on nemochonk");
    assert!(model.kv_checkpoint_enabled());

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
    let run_draft = |words: [u32; 4]| {
        let noise = upload_u32(&backend, &words);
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
                noise: noise.view(),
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
        read_i32(&backend, &step_tokens, 2)[1]
    };
    let greedy = run_draft([0; 4]);
    assert_eq!(greedy, want_sup[0]);
    let logits = read_f32(&backend, &logits_ref, (rows * vocab) as usize);
    let mut ids: Vec<u32> = read_i32(&backend, &cand_ids, DRAFT_Q2_SCREEN_BLOCKS as usize)
        .into_iter()
        .filter_map(|id| u32::try_from(id).ok().filter(|&i| i < vocab))
        .collect();
    ids.sort_unstable();
    let values: Vec<_> = ids.iter().map(|&id| logits[id as usize]).collect();
    let params = shiso_core::SamplingParams::neutral();
    let mut changed = false;
    for pos in 94400..94416 {
        let want =
            shiso_engine::keyed_sample_ids(&values, &ids, &params, 0x1234_5678_0000_0009, pos);
        let got = run_draft([9, 0x1234_5678, pos, params.temperature.to_bits()]);
        assert_eq!(got.cast_unsigned(), want.get(), "position {pos}");
        changed |= got != greedy;
    }
    assert!(
        changed,
        "sampled proposals must follow the seed and position"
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

#[test]
#[ignore = "requires a CUDA device"]
fn batched_gdp_conv_and_recurrence_match_single_session() {
    use shiso_models::nemochonk::ops::{
        self, BatchSessMeta, FastCaps, GdpConvQkvBatchArgs, GdpConvQkvBatchViews,
        GdpConvQkvSnapArgs, GdpConvQkvSnapViews, GdpRecBatchArgs, GdpRecBatchViews, GdpRecSnapArgs,
        GdpRecurrenceViews,
    };

    let Some(gpu) = open_gpu() else { return };
    let backend = Arc::clone(gpu.device());
    let caps = FastCaps::probe(backend.as_ref());
    assert!(
        caps.batched_sessions,
        "CUDA backend must expose batched_sessions"
    );
    let pack = backend
        .as_pointers()
        .expect("CUDA backend must expose PointerPack");

    let n_sess = 4usize;
    let row_lens = [1u32, 4, 2, 3];
    let total_rows: u32 = row_lens.iter().sum();
    let snap_depth = 3u32;
    let n_heads = 4u32;
    let qk_dim = 64u32;
    let v_dim = 32u32;
    let num_hh = 3u32;
    let conv_k = 4u32;
    let lags = conv_k - 1;
    let q_ch = n_heads * qk_dim;
    let k_ch = q_ch * num_hh;
    let v_ch = n_heads * v_dim * num_hh;
    let v_out = n_heads * v_dim;
    let state_elems = (n_heads * v_dim * qk_dim) as usize;

    let qw_d = upload_u16(
        &backend,
        &deterministic_vec((q_ch * conv_k) as usize, 101, 0.3)
            .into_iter()
            .map(bf16_from_f32)
            .collect::<Vec<_>>(),
    );
    let kw_d = upload_u16(
        &backend,
        &deterministic_vec((k_ch * conv_k) as usize, 102, 0.3)
            .into_iter()
            .map(bf16_from_f32)
            .collect::<Vec<_>>(),
    );
    let vw_d = upload_u16(
        &backend,
        &deterministic_vec((v_ch * conv_k) as usize, 103, 0.3)
            .into_iter()
            .map(bf16_from_f32)
            .collect::<Vec<_>>(),
    );
    let a_log_d = upload_u16(
        &backend,
        &deterministic_vec(n_heads as usize, 104, 0.5)
            .into_iter()
            .map(bf16_from_f32)
            .collect::<Vec<_>>(),
    );
    let dt_bias_d = upload_u16(
        &backend,
        &deterministic_vec(n_heads as usize, 105, 0.5)
            .into_iter()
            .map(bf16_from_f32)
            .collect::<Vec<_>>(),
    );

    let q_src_all = deterministic_vec((total_rows * q_ch) as usize, 201, 0.4);
    let k_src_all = deterministic_vec((total_rows * k_ch) as usize, 202, 0.4);
    let v_src_all = deterministic_vec((total_rows * v_ch) as usize, 203, 0.4);
    let dec_all = deterministic_vec((total_rows * n_heads) as usize, 204, 0.5);
    let beta_all = deterministic_vec((total_rows * n_heads * num_hh) as usize, 205, 0.5);

    let q_src_d = upload_f32(&backend, &q_src_all);
    let k_src_d = upload_f32(&backend, &k_src_all);
    let v_src_d = upload_f32(&backend, &v_src_all);
    let dec_d = upload_f32(&backend, &dec_all);
    let beta_d = upload_f32(&backend, &beta_all);

    let mut q_st_b = Vec::new();
    let mut k_st_b = Vec::new();
    let mut v_st_b = Vec::new();
    let mut r_st_b = Vec::new();
    let mut q_st_ref = Vec::new();
    let mut k_st_ref = Vec::new();
    let mut v_st_ref = Vec::new();
    let mut r_st_ref = Vec::new();
    for s in 0..n_sess {
        let q0 = deterministic_vec((lags * q_ch) as usize, 300 + s as u64, 0.25);
        let k0 = deterministic_vec((lags * k_ch) as usize, 400 + s as u64, 0.25);
        let v0 = deterministic_vec((lags * v_ch) as usize, 500 + s as u64, 0.25);
        let r0 = deterministic_vec(state_elems, 600 + s as u64, 0.1);
        q_st_b.push(upload_f32(&backend, &q0));
        k_st_b.push(upload_f32(&backend, &k0));
        v_st_b.push(upload_f32(&backend, &v0));
        r_st_b.push(upload_f32(&backend, &r0));
        q_st_ref.push(upload_f32(&backend, &q0));
        k_st_ref.push(upload_f32(&backend, &k0));
        v_st_ref.push(upload_f32(&backend, &v0));
        r_st_ref.push(upload_f32(&backend, &r0));
    }

    let mut sess_meta = Vec::new();
    let mut row_start = 0u32;
    for &len in &row_lens {
        sess_meta.push(BatchSessMeta {
            row_start,
            row_len: len,
            pos0: 0,
            kv_cap: 64,
        });
        row_start += len;
    }
    let sess_meta_bytes: Vec<u8> = sess_meta
        .iter()
        .flat_map(|m| {
            [
                m.row_start.to_le_bytes(),
                m.row_len.to_le_bytes(),
                m.pos0.to_le_bytes(),
                m.kv_cap.to_le_bytes(),
            ]
            .concat()
        })
        .collect();
    let sess_meta_d = upload_u8(&backend, &sess_meta_bytes);
    let q_ptrs_d = shiso_core::alloc(&backend, (n_sess * 8) as u64).expect("q_ptrs");
    let k_ptrs_d = shiso_core::alloc(&backend, (n_sess * 8) as u64).expect("k_ptrs");
    let v_ptrs_d = shiso_core::alloc(&backend, (n_sess * 8) as u64).expect("v_ptrs");
    let r_ptrs_d = shiso_core::alloc(&backend, (n_sess * 8) as u64).expect("r_ptrs");
    pack.pack_pointers(
        q_ptrs_d.view(),
        &q_st_b.iter().map(|b| b.view()).collect::<Vec<_>>(),
    )
    .expect("pack q");
    pack.pack_pointers(
        k_ptrs_d.view(),
        &k_st_b.iter().map(|b| b.view()).collect::<Vec<_>>(),
    )
    .expect("pack k");
    pack.pack_pointers(
        v_ptrs_d.view(),
        &v_st_b.iter().map(|b| b.view()).collect::<Vec<_>>(),
    )
    .expect("pack v");
    pack.pack_pointers(
        r_ptrs_d.view(),
        &r_st_b.iter().map(|b| b.view()).collect::<Vec<_>>(),
    )
    .expect("pack r");

    let q_dst_b = shiso_core::alloc(&backend, u64::from(total_rows * q_ch) * 4).expect("qd");
    let k_dst_b = shiso_core::alloc(&backend, u64::from(total_rows * k_ch) * 4).expect("kd");
    let v_dst_b = shiso_core::alloc(&backend, u64::from(total_rows * v_ch) * 4).expect("vd");
    let out_b = shiso_core::alloc(&backend, u64::from(total_rows * v_out) * 4).expect("ob");
    let total_snaps = (n_sess as u64) * u64::from(snap_depth);
    let q_snaps_b =
        shiso_core::alloc(&backend, total_snaps * u64::from(lags * q_ch) * 4).expect("qs");
    let k_snaps_b =
        shiso_core::alloc(&backend, total_snaps * u64::from(lags * k_ch) * 4).expect("ks");
    let v_snaps_b =
        shiso_core::alloc(&backend, total_snaps * u64::from(lags * v_ch) * 4).expect("vs");
    let r_snaps_b =
        shiso_core::alloc(&backend, total_snaps * (state_elems as u64) * 4).expect("rs");

    ops::gdp_conv1d_silu_qkv_batch(
        backend.as_ref(),
        GdpConvQkvBatchArgs {
            n_sessions: n_sess as u32,
            q_channels: q_ch,
            k_channels: k_ch,
            v_channels: v_ch,
            kernel_size: conv_k,
            save_snaps: 1,
            snap_depth,
        },
        &GdpConvQkvBatchViews {
            sess_meta: sess_meta_d.view(),
            q_src: q_src_d.view(),
            k_src: k_src_d.view(),
            v_src: v_src_d.view(),
            q_w: qw_d.view(),
            k_w: kw_d.view(),
            v_w: vw_d.view(),
            q_state_ptrs: q_ptrs_d.view(),
            k_state_ptrs: k_ptrs_d.view(),
            v_state_ptrs: v_ptrs_d.view(),
            q_dst: q_dst_b.view(),
            k_dst: k_dst_b.view(),
            v_dst: v_dst_b.view(),
            q_snaps: q_snaps_b.view(),
            k_snaps: k_snaps_b.view(),
            v_snaps: v_snaps_b.view(),
        },
    )
    .expect("gdp_conv1d_silu_qkv_batch");
    ops::gdp_recurrence_batch(
        backend.as_ref(),
        GdpRecBatchArgs {
            n_sessions: n_sess as u32,
            n_heads,
            qk_dim,
            v_dim,
            num_householder: num_hh,
            save_snaps: 1,
            snap_depth,
            eps: 1e-6,
            q_scale: (qk_dim as f32).powf(-0.5),
        },
        &GdpRecBatchViews {
            sess_meta: sess_meta_d.view(),
            q: q_dst_b.view(),
            k: k_dst_b.view(),
            v: v_dst_b.view(),
            decay_in: dec_d.view(),
            beta_in: beta_d.view(),
            a_log: a_log_d.view(),
            dt_bias: dt_bias_d.view(),
            state_ptrs: r_ptrs_d.view(),
            state_snaps: r_snaps_b.view(),
            out: out_b.view(),
        },
    )
    .expect("gdp_recurrence_batch");

    let got_out = read_f32(&backend, &out_b, (total_rows * v_out) as usize);
    let got_rsnaps = read_f32(&backend, &r_snaps_b, (total_snaps as usize) * state_elems);
    let got_qsnaps = read_f32(
        &backend,
        &q_snaps_b,
        (total_snaps as usize) * (lags * q_ch) as usize,
    );

    // Run independent single-session reference per session and verify exact equality.
    for (s, sm) in sess_meta.iter().enumerate() {
        let r0 = u64::from(sm.row_start);
        let len = sm.row_len;
        let qd = shiso_core::alloc(&backend, u64::from(len * q_ch) * 4).expect("rqd");
        let kd = shiso_core::alloc(&backend, u64::from(len * k_ch) * 4).expect("rkd");
        let vd = shiso_core::alloc(&backend, u64::from(len * v_ch) * 4).expect("rvd");
        let ob = shiso_core::alloc(&backend, u64::from(len * v_out) * 4).expect("rob");
        let qsn =
            shiso_core::alloc(&backend, u64::from(snap_depth * lags * q_ch) * 4).expect("rqs");
        let ksn =
            shiso_core::alloc(&backend, u64::from(snap_depth * lags * k_ch) * 4).expect("rks");
        let vsn =
            shiso_core::alloc(&backend, u64::from(snap_depth * lags * v_ch) * 4).expect("rvs");
        let rsn = shiso_core::alloc(&backend, u64::from(snap_depth) * (state_elems as u64) * 4)
            .expect("rrs");

        ops::gdp_conv1d_silu_qkv_snap(
            backend.as_ref(),
            GdpConvQkvSnapArgs {
                rows: len,
                q_channels: q_ch,
                k_channels: k_ch,
                v_channels: v_ch,
                kernel_size: conv_k,
                save_snaps: u32::from(len > 1),
            },
            &GdpConvQkvSnapViews {
                q_src: q_src_d
                    .slice(r0 * u64::from(q_ch) * 4, u64::from(len * q_ch) * 4)
                    .expect("qs"),
                k_src: k_src_d
                    .slice(r0 * u64::from(k_ch) * 4, u64::from(len * k_ch) * 4)
                    .expect("ks"),
                v_src: v_src_d
                    .slice(r0 * u64::from(v_ch) * 4, u64::from(len * v_ch) * 4)
                    .expect("vs"),
                q_w: qw_d.view(),
                k_w: kw_d.view(),
                v_w: vw_d.view(),
                q_state: q_st_ref[s].view(),
                k_state: k_st_ref[s].view(),
                v_state: v_st_ref[s].view(),
                q_dst: qd.view(),
                k_dst: kd.view(),
                v_dst: vd.view(),
                q_snaps: qsn.view(),
                k_snaps: ksn.view(),
                v_snaps: vsn.view(),
            },
        )
        .expect("ref conv");
        ops::gdp_recurrence_snap(
            backend.as_ref(),
            GdpRecSnapArgs {
                rows: len,
                n_heads,
                qk_dim,
                v_dim,
                num_householder: num_hh,
                save_snaps: u32::from(len > 1),
                eps: 1e-6,
                q_scale: (qk_dim as f32).powf(-0.5),
            },
            &GdpRecurrenceViews {
                q: qd.view(),
                k: kd.view(),
                v: vd.view(),
                decay_in: dec_d
                    .slice(r0 * u64::from(n_heads) * 4, u64::from(len * n_heads) * 4)
                    .expect("ds"),
                beta_in: beta_d
                    .slice(
                        r0 * u64::from(n_heads * num_hh) * 4,
                        u64::from(len * n_heads * num_hh) * 4,
                    )
                    .expect("bs"),
                a_log: a_log_d.view(),
                dt_bias: dt_bias_d.view(),
                state: r_st_ref[s].view(),
                out: ob.view(),
            },
            rsn.view(),
        )
        .expect("ref rec");

        let want_out = read_f32(&backend, &ob, (len * v_out) as usize);
        let got_slice =
            &got_out[(sm.row_start * v_out) as usize..((sm.row_start + len) * v_out) as usize];
        assert_eq!(
            max_abs_diff(got_slice, &want_out),
            0.0,
            "batched GDP out diverged for session {s}"
        );
        let got_r = read_f32(&backend, &r_st_b[s], state_elems);
        let want_r = read_f32(&backend, &r_st_ref[s], state_elems);
        assert_eq!(
            max_abs_diff(&got_r, &want_r),
            0.0,
            "batched GDP live state diverged for session {s}"
        );
        for t in 0..len.saturating_sub(1) {
            let slot = s * (snap_depth as usize) + (t as usize);
            let want_rs = read_f32(&backend, &rsn, (snap_depth as usize) * state_elems);
            let g_rs = &got_rsnaps[slot * state_elems..(slot + 1) * state_elems];
            let w_rs = &want_rs[(t as usize) * state_elems..((t as usize) + 1) * state_elems];
            assert_eq!(
                max_abs_diff(g_rs, w_rs),
                0.0,
                "batched GDP state snapshot diverged for sess {s} step {t}"
            );
            let q_sz = (lags * q_ch) as usize;
            let want_qs = read_f32(&backend, &qsn, (snap_depth as usize) * q_sz);
            let g_qs = &got_qsnaps[slot * q_sz..(slot + 1) * q_sz];
            let w_qs = &want_qs[(t as usize) * q_sz..((t as usize) + 1) * q_sz];
            assert_eq!(
                max_abs_diff(g_qs, w_qs),
                0.0,
                "batched GDP conv snapshot diverged for sess {s} step {t}"
            );
        }
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn batched_sparse_mqa_and_indexer_match_single_session() {
    use shiso_models::nemochonk::ops::{
        self, BF16_MQA_KV_ROW_BYTES, BatchRowMeta, FP8_MQA_KV_ROW_BYTES, FastCaps, IdxKCacheArgs,
        IdxScoresArgs, IdxScoresBatchArgs, IdxTopkArgs, IdxTopkBatchArgs, KvWriteBatchArgs,
        MqaAttnBatchArgs, MqaKvWriteArgs, MqaSharedKvArgs,
    };

    let Some(gpu) = open_gpu() else { return };
    let backend = Arc::clone(gpu.device());
    let caps = FastCaps::probe(backend.as_ref());
    assert!(caps.batched_sessions);
    let pack = backend.as_pointers().expect("PointerPack");

    let n_sess = 4usize;
    let kv_cap = 64u32;
    let n_heads = 16u32;
    let head_dim = 256u32;
    let idx_h = 4u32;
    let idx_d = 128u32;
    let topk = 12u32;
    let scale = (head_dim as f32).powf(-0.5);
    let idx_row_bytes = u64::from(idx_d) + 4;

    // Mixed dense (seq_len <= 12) and sparse (seq_len > 12) sessions with heterogeneous lengths.
    let prefill_lens = [3u32, 18, 7, 25];
    let step_lens = [1u32, 4, 2, 3];
    let total_rows: u32 = step_lens.iter().sum();

    let norm_w = upload_u16(
        &backend,
        &deterministic_vec(idx_d as usize, 701, 0.5)
            .into_iter()
            .map(|v| bf16_from_f32(v.abs() + 0.5))
            .collect::<Vec<_>>(),
    );
    let norm_b = upload_u16(
        &backend,
        &deterministic_vec(idx_d as usize, 702, 0.1)
            .into_iter()
            .map(bf16_from_f32)
            .collect::<Vec<_>>(),
    );

    let mut fp8_kv_b = Vec::new();
    let mut fp8_kv_ref = Vec::new();
    let mut bf16_kv_b = Vec::new();
    let mut bf16_kv_ref = Vec::new();
    let mut idx_k_b = Vec::new();
    let mut idx_k_ref = Vec::new();
    for (s, &plen) in prefill_lens.iter().enumerate() {
        let kp = upload_f32(
            &backend,
            &deterministic_vec((plen * head_dim) as usize, 800 + s as u64, 0.4),
        );
        let vp = upload_f32(
            &backend,
            &deterministic_vec((plen * head_dim) as usize, 900 + s as u64, 0.4),
        );
        let ikp = upload_f32(
            &backend,
            &deterministic_vec((plen * idx_d) as usize, 1000 + s as u64, 0.4),
        );
        for (fp8_vec, bf16_vec, idx_vec) in [
            (&mut fp8_kv_b, &mut bf16_kv_b, &mut idx_k_b),
            (&mut fp8_kv_ref, &mut bf16_kv_ref, &mut idx_k_ref),
        ] {
            let fkv =
                shiso_core::alloc(&backend, u64::from(kv_cap) * FP8_MQA_KV_ROW_BYTES).expect("fkv");
            let bkv = shiso_core::alloc(&backend, u64::from(kv_cap) * BF16_MQA_KV_ROW_BYTES)
                .expect("bkv");
            let ik = shiso_core::alloc(&backend, u64::from(kv_cap) * idx_row_bytes).expect("ik");
            ops::mqa_fp8_kv_write(
                backend.as_ref(),
                MqaKvWriteArgs {
                    rows: plen,
                    head_dim,
                    pos0: 0,
                    kv_cap,
                    amax_floor: 0.0,
                },
                kp.view(),
                vp.view(),
                fkv.view(),
            )
            .expect("prefill fp8 kv");
            ops::mqa_bf16_kv_write(
                backend.as_ref(),
                MqaKvWriteArgs {
                    rows: plen,
                    head_dim,
                    pos0: 0,
                    kv_cap,
                    amax_floor: 0.0,
                },
                kp.view(),
                vp.view(),
                bkv.view(),
            )
            .expect("prefill bf16 kv");
            ops::idx_k_cache_write(
                backend.as_ref(),
                IdxKCacheArgs {
                    rows: plen,
                    head_dim: idx_d,
                    pos0: 0,
                    kv_cap,
                    eps: 1e-6,
                    amax_floor: 1e-10,
                },
                ikp.view(),
                norm_w.view(),
                norm_b.view(),
                ik.view(),
            )
            .expect("prefill idx k");
            fp8_vec.push(fkv);
            bf16_vec.push(bkv);
            idx_vec.push(ik);
        }
    }

    let q_all_d = upload_f32(
        &backend,
        &deterministic_vec((total_rows * n_heads * head_dim) as usize, 1101, 0.3),
    );
    let k_all_d = upload_f32(
        &backend,
        &deterministic_vec((total_rows * head_dim) as usize, 1102, 0.3),
    );
    let v_all_d = upload_f32(
        &backend,
        &deterministic_vec((total_rows * head_dim) as usize, 1103, 0.3),
    );
    let ik_all_d = upload_f32(
        &backend,
        &deterministic_vec((total_rows * idx_d) as usize, 1104, 0.3),
    );
    let q_fp8_bytes: Vec<u8> = (0..(total_rows * idx_h * idx_d) as usize)
        .map(|i| ((i * 37 + 13) % 120) as u8)
        .collect();
    let q_fp8_d = upload_u8(&backend, &q_fp8_bytes);
    let w_scaled_d = upload_f32(
        &backend,
        &deterministic_vec((total_rows * idx_h) as usize, 1105, 0.5)
            .into_iter()
            .map(|v| v.abs() + 0.05)
            .collect::<Vec<_>>(),
    );

    let mut row_meta = Vec::new();
    let mut max_seq = 0u32;
    for s in 0..n_sess {
        for r in 0..step_lens[s] {
            let pos = prefill_lens[s] + r;
            max_seq = max_seq.max(pos + 1);
            row_meta.push(BatchRowMeta {
                sess_idx: s as u32,
                pos,
                kv_cap,
                row_in_sess: r,
            });
        }
    }
    let row_meta_bytes: Vec<u8> = row_meta
        .iter()
        .flat_map(|m| {
            [
                m.sess_idx.to_le_bytes(),
                m.pos.to_le_bytes(),
                m.kv_cap.to_le_bytes(),
                m.row_in_sess.to_le_bytes(),
            ]
            .concat()
        })
        .collect();
    let row_meta_d = upload_u8(&backend, &row_meta_bytes);
    let fp8_ptrs_d = shiso_core::alloc(&backend, (n_sess * 8) as u64).expect("fp");
    let bf16_ptrs_d = shiso_core::alloc(&backend, (n_sess * 8) as u64).expect("bp");
    let idx_ptrs_d = shiso_core::alloc(&backend, (n_sess * 8) as u64).expect("ip");
    pack.pack_pointers(
        fp8_ptrs_d.view(),
        &fp8_kv_b.iter().map(|b| b.view()).collect::<Vec<_>>(),
    )
    .expect("pack fp8");
    pack.pack_pointers(
        bf16_ptrs_d.view(),
        &bf16_kv_b.iter().map(|b| b.view()).collect::<Vec<_>>(),
    )
    .expect("pack bf16");
    pack.pack_pointers(
        idx_ptrs_d.view(),
        &idx_k_b.iter().map(|b| b.view()).collect::<Vec<_>>(),
    )
    .expect("pack idx");

    ops::mqa_fp8_kv_write_batch(
        backend.as_ref(),
        KvWriteBatchArgs {
            rows: total_rows,
            head_dim,
            eps: 0.0,
            amax_floor: 0.0,
        },
        row_meta_d.view(),
        k_all_d.view(),
        v_all_d.view(),
        fp8_ptrs_d.view(),
    )
    .expect("batch fp8 kv write");
    ops::mqa_bf16_kv_write_batch(
        backend.as_ref(),
        KvWriteBatchArgs {
            rows: total_rows,
            head_dim,
            eps: 0.0,
            amax_floor: 0.0,
        },
        row_meta_d.view(),
        k_all_d.view(),
        v_all_d.view(),
        bf16_ptrs_d.view(),
    )
    .expect("batch bf16 kv write");
    ops::idx_k_cache_write_batch(
        backend.as_ref(),
        KvWriteBatchArgs {
            rows: total_rows,
            head_dim: idx_d,
            eps: 1e-6,
            amax_floor: 1e-10,
        },
        row_meta_d.view(),
        ik_all_d.view(),
        norm_w.view(),
        norm_b.view(),
        idx_ptrs_d.view(),
    )
    .expect("batch idx k write");

    let scores_b =
        shiso_core::alloc(&backend, u64::from(total_rows * max_seq) * 4).expect("scores_b");
    let topk_b = shiso_core::alloc(&backend, u64::from(total_rows * topk) * 4).expect("topk_b");
    ops::idx_scores_batch(
        backend.as_ref(),
        IdxScoresBatchArgs {
            rows: total_rows,
            n_heads: idx_h,
            head_dim: idx_d,
            topk,
            score_stride: max_seq,
        },
        row_meta_d.view(),
        q_fp8_d.view(),
        w_scaled_d.view(),
        idx_ptrs_d.view(),
        scores_b.view(),
    )
    .expect("idx_scores_batch");
    ops::idx_topk_select_batch(
        backend.as_ref(),
        IdxTopkBatchArgs {
            rows: total_rows,
            score_stride: max_seq,
            topk,
        },
        row_meta_d.view(),
        scores_b.view(),
        topk_b.view(),
    )
    .expect("idx_topk_select_batch");

    let out_fp8_b =
        shiso_core::alloc(&backend, u64::from(total_rows * n_heads * head_dim) * 4).expect("ofb");
    let out_bf16_b =
        shiso_core::alloc(&backend, u64::from(total_rows * n_heads * head_dim) * 4).expect("obb");
    ops::mqa_fp8_attn_sharedkv_batch(
        backend.as_ref(),
        MqaAttnBatchArgs {
            rows: total_rows,
            n_heads,
            head_dim,
            topk,
            scale,
        },
        row_meta_d.view(),
        q_all_d.view(),
        fp8_ptrs_d.view(),
        topk_b.view(),
        out_fp8_b.view(),
    )
    .expect("batch fp8 attn");
    ops::mqa_bf16_attn_sharedkv_batch(
        backend.as_ref(),
        MqaAttnBatchArgs {
            rows: total_rows,
            n_heads,
            head_dim,
            topk,
            scale,
        },
        row_meta_d.view(),
        q_all_d.view(),
        bf16_ptrs_d.view(),
        topk_b.view(),
        out_bf16_b.view(),
    )
    .expect("batch bf16 attn");

    let got_fp8 = read_f32(
        &backend,
        &out_fp8_b,
        (total_rows * n_heads * head_dim) as usize,
    );
    let got_bf16 = read_f32(
        &backend,
        &out_bf16_b,
        (total_rows * n_heads * head_dim) as usize,
    );
    let dummy_pos = upload_u32(&backend, &[0]);

    let mut row_off = 0u32;
    for s in 0..n_sess {
        let len = step_lens[s];
        let pos0 = prefill_lens[s];
        let r0 = u64::from(row_off);
        ops::mqa_fp8_kv_write(
            backend.as_ref(),
            MqaKvWriteArgs {
                rows: len,
                head_dim,
                pos0,
                kv_cap,
                amax_floor: 0.0,
            },
            k_all_d
                .slice(r0 * u64::from(head_dim) * 4, u64::from(len * head_dim) * 4)
                .expect("ks"),
            v_all_d
                .slice(r0 * u64::from(head_dim) * 4, u64::from(len * head_dim) * 4)
                .expect("vs"),
            fp8_kv_ref[s].view(),
        )
        .expect("ref fp8 kv");
        ops::mqa_bf16_kv_write(
            backend.as_ref(),
            MqaKvWriteArgs {
                rows: len,
                head_dim,
                pos0,
                kv_cap,
                amax_floor: 0.0,
            },
            k_all_d
                .slice(r0 * u64::from(head_dim) * 4, u64::from(len * head_dim) * 4)
                .expect("ks"),
            v_all_d
                .slice(r0 * u64::from(head_dim) * 4, u64::from(len * head_dim) * 4)
                .expect("vs"),
            bf16_kv_ref[s].view(),
        )
        .expect("ref bf16 kv");
        ops::idx_k_cache_write(
            backend.as_ref(),
            IdxKCacheArgs {
                rows: len,
                head_dim: idx_d,
                pos0,
                kv_cap,
                eps: 1e-6,
                amax_floor: 1e-10,
            },
            ik_all_d
                .slice(r0 * u64::from(idx_d) * 4, u64::from(len * idx_d) * 4)
                .expect("iks"),
            norm_w.view(),
            norm_b.view(),
            idx_k_ref[s].view(),
        )
        .expect("ref idx k");

        let s_stride = pos0 + len;
        let sc_ref = shiso_core::alloc(&backend, u64::from(len * s_stride) * 4).expect("scr");
        let tk_ref = shiso_core::alloc(&backend, u64::from(len * topk) * 4).expect("tkr");
        if s_stride > topk {
            ops::idx_scores(
                backend.as_ref(),
                IdxScoresArgs {
                    rows: len,
                    n_heads: idx_h,
                    head_dim: idx_d,
                    pos0,
                    score_stride: s_stride,
                },
                q_fp8_d
                    .slice(
                        r0 * u64::from(idx_h * idx_d),
                        u64::from(len * idx_h * idx_d),
                    )
                    .expect("qfs"),
                w_scaled_d
                    .slice(r0 * u64::from(idx_h) * 4, u64::from(len * idx_h) * 4)
                    .expect("ws"),
                idx_k_ref[s].view(),
                sc_ref.view(),
            )
            .expect("ref idx scores");
            ops::idx_topk_select(
                backend.as_ref(),
                IdxTopkArgs {
                    rows: len,
                    pos0,
                    score_stride: s_stride,
                    topk,
                },
                sc_ref.view(),
                tk_ref.view(),
            )
            .expect("ref topk");
        }

        let of_ref =
            shiso_core::alloc(&backend, u64::from(len * n_heads * head_dim) * 4).expect("ofr");
        let ob_ref =
            shiso_core::alloc(&backend, u64::from(len * n_heads * head_dim) * 4).expect("obr");
        let q_slice = q_all_d
            .slice(
                r0 * u64::from(n_heads * head_dim) * 4,
                u64::from(len * n_heads * head_dim) * 4,
            )
            .expect("qs");
        let shared_args = MqaSharedKvArgs {
            rows: len,
            n_heads,
            head_dim,
            pos0,
            topk,
            use_pos_dev: 0,
            pos_offset: 0,
            scale,
        };
        ops::mqa_fp8_attn_sharedkv(
            backend.as_ref(),
            shared_args,
            q_slice,
            fp8_kv_ref[s].view(),
            tk_ref.view(),
            dummy_pos.view(),
            of_ref.view(),
        )
        .expect("ref fp8 attn");
        ops::mqa_bf16_attn_sharedkv(
            backend.as_ref(),
            shared_args,
            q_slice,
            bf16_kv_ref[s].view(),
            tk_ref.view(),
            dummy_pos.view(),
            ob_ref.view(),
        )
        .expect("ref bf16 attn");

        let span = (len * n_heads * head_dim) as usize;
        let off = (row_off * n_heads * head_dim) as usize;
        assert_eq!(
            max_abs_diff(
                &got_fp8[off..off + span],
                &read_f32(&backend, &of_ref, span)
            ),
            0.0,
            "batched FP8 MQA diverged for session {s}"
        );
        assert_eq!(
            max_abs_diff(
                &got_bf16[off..off + span],
                &read_f32(&backend, &ob_ref, span)
            ),
            0.0,
            "batched BF16 MQA diverged for session {s}"
        );
        row_off += len;
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn batched_lm_head_q4_and_q1_match_oracle() {
    use shiso_models::nemochonk::ops::{
        self, ARGMAX_STAGE1_BLOCKS, ArgmaxArgs, DRAFT_Q2_SCREEN_BLOCKS, FastCaps,
        LM_XPACK_STRIDE_U32, LinearArgs, LmHeadPackViews, LmHeadQ1DraftBatchViews,
        LmHeadQ2DraftViews, LmHeadQ4GreedyViews, LmPackArgs, LmScreenArgs, SuppressArgs,
        TARGET_Q4_SURVIVOR_CAP,
    };

    let Some(gpu) = open_gpu() else { return };
    let backend = Arc::clone(gpu.device());
    let caps = FastCaps::probe(backend.as_ref());
    assert!(caps.lm_head_screen && caps.batched_sessions);

    let vocab = 2048u32;
    let dim = 256u32;
    let w_host: Vec<u16> = deterministic_vec((vocab * dim) as usize, 1501, 0.35)
        .into_iter()
        .map(bf16_from_f32)
        .collect();
    let w_d = upload_u16(&backend, &w_host);

    let q4 = shiso_core::alloc(&backend, u64::from(vocab * (dim / 2))).expect("q4");
    let s4 = shiso_core::alloc(&backend, u64::from(vocab * (dim / 64) * 2)).expect("s4");
    let err_norm = shiso_core::alloc(&backend, u64::from(vocab * 8)).expect("err");
    let q1 = shiso_core::alloc(&backend, u64::from(vocab * (dim / 8))).expect("q1");
    let s1 = shiso_core::alloc(&backend, u64::from(vocab * 2)).expect("s1");
    ops::lm_head_pack_shadows(
        backend.as_ref(),
        LmPackArgs { vocab, in_dim: dim },
        &LmHeadPackViews {
            w_bf16: w_d.view(),
            q4_out: q4.view(),
            s4_out: s4.view(),
            err_norm_out: err_norm.view(),
            q2_out: q1.view(),
            s2_out: s1.view(),
        },
    )
    .expect("pack shadows");

    let sup_ids = vec![3u32, 17, 129, 511, 1023];
    let sup_d = upload_u32(&backend, &sup_ids);
    let mut mask_host = vec![0u32; vocab.div_ceil(32) as usize];
    for &id in &sup_ids {
        mask_host[(id >> 5) as usize] |= 1u32 << (id & 31);
    }
    let mask_d = upload_u32(&backend, &mask_host);

    // 1. Verify `lm_head_q4_greedy_batch` for rows = 8 and rows = 16 against exact BF16 argmax.
    for rows in [8u32, 16] {
        let x_d = upload_f32(
            &backend,
            &deterministic_vec((rows * dim) as usize, 1600 + u64::from(rows), 0.8),
        );
        let logits_ref = shiso_core::alloc(&backend, u64::from(rows * vocab) * 4).expect("lref");
        let picks_ref = shiso_core::alloc(&backend, u64::from(rows) * 4).expect("pref");
        ops::linear_bf16_direct(
            backend.as_ref(),
            LinearArgs {
                rows,
                in_dim: dim,
                out_dim: vocab,
            },
            x_d.view(),
            w_d.view(),
            logits_ref.view(),
        )
        .expect("ref linear");
        ops::suppress_logits_f32(
            backend.as_ref(),
            SuppressArgs {
                rows,
                vocab,
                n_suppressed: sup_ids.len() as u32,
            },
            sup_d.view(),
            logits_ref.view(),
        )
        .expect("ref suppress");
        ops::argmax_f32(
            backend.as_ref(),
            ArgmaxArgs { rows, vocab },
            logits_ref.view(),
            picks_ref.view(),
        )
        .expect("ref argmax");

        let norm_x =
            shiso_core::alloc(&backend, u64::from(rows * LM_XPACK_STRIDE_U32) * 4).expect("nx");
        let best_lb = shiso_core::alloc(&backend, u64::from(rows) * 4).expect("lb");
        let best_ap = shiso_core::alloc(&backend, u64::from(rows) * 8).expect("ap");
        let ub = shiso_core::alloc(&backend, u64::from(rows * vocab) * 4).expect("ub");
        let surv =
            shiso_core::alloc(&backend, u64::from(rows * TARGET_Q4_SURVIVOR_CAP) * 4).expect("sv");
        let scnt = shiso_core::alloc(&backend, u64::from(rows) * 4).expect("sc");
        let pval =
            shiso_core::alloc(&backend, u64::from(rows * ARGMAX_STAGE1_BLOCKS) * 4).expect("pv");
        let pidx =
            shiso_core::alloc(&backend, u64::from(rows * ARGMAX_STAGE1_BLOCKS) * 4).expect("pi");
        let picks_got = shiso_core::alloc(&backend, u64::from(rows) * 4).expect("pg");

        ops::lm_head_q4_greedy_batch(
            backend.as_ref(),
            LmScreenArgs {
                rows,
                vocab,
                in_dim: dim,
                has_suppressed: 1,
            },
            TARGET_Q4_SURVIVOR_CAP,
            &LmHeadQ4GreedyViews {
                x: x_d.view(),
                w_bf16: w_d.view(),
                q4: q4.view(),
                s4: s4.view(),
                err_norm: err_norm.view(),
                suppressed_mask: mask_d.view(),
                norm_x: norm_x.view(),
                best_lb_ord: best_lb.view(),
                best_approx_pair: best_ap.view(),
                ub: ub.view(),
                survivors: surv.view(),
                surv_count: scnt.view(),
                part_val: pval.view(),
                part_idx: pidx.view(),
                picks: picks_got.view(),
            },
        )
        .expect("q4_greedy_batch");

        let want = read_i32(&backend, &picks_ref, rows as usize);
        let got = read_i32(&backend, &picks_got, rows as usize);
        assert_eq!(
            got, want,
            "lm_head_q4_greedy_batch diverged from exact BF16 oracle at rows={rows}"
        );
    }

    // 2. Verify `lm_head_q1_draft_batch` for rows = 2 and rows = 4 matches single-row `lm_head_q2_draft`.
    for rows in [2u32, 4] {
        let x_d = upload_f32(
            &backend,
            &deterministic_vec((rows * dim) as usize, 1700 + u64::from(rows), 0.8),
        );
        let cands_b =
            shiso_core::alloc(&backend, u64::from(rows * DRAFT_Q2_SCREEN_BLOCKS) * 4).expect("cb");
        let pval_b =
            shiso_core::alloc(&backend, u64::from(rows * ARGMAX_STAGE1_BLOCKS) * 4).expect("pvb");
        let pidx_b =
            shiso_core::alloc(&backend, u64::from(rows * ARGMAX_STAGE1_BLOCKS) * 4).expect("pib");
        let toks_b = shiso_core::alloc(&backend, u64::from(rows * 2) * 4).expect("tb");
        let mut hints = [0u32; 16];
        for (i, row) in hints.chunks_exact_mut(4).enumerate().skip(1) {
            row.copy_from_slice(&[42, 0, 200 + i as u32, 1.0f32.to_bits()]);
        }
        let noise = upload_u32(&backend, &hints);
        ops::lm_head_q1_draft_batch(
            backend.as_ref(),
            LmScreenArgs {
                rows,
                vocab,
                in_dim: dim,
                has_suppressed: 1,
            },
            rows,
            &LmHeadQ1DraftBatchViews {
                noise: noise.view(),
                x: x_d.view(),
                w_bf16: w_d.view(),
                q1: q1.view(),
                s1_row: s1.view(),
                suppressed_mask: mask_d.view(),
                cand_ids: cands_b.view(),
                part_val: pval_b.view(),
                part_idx: pidx_b.view(),
                step_tokens: toks_b.view(),
            },
        )
        .expect("q1_draft_batch");

        let mut got_bytes = vec![0u8; (rows as usize) * 4];
        backend.sync().expect("sync");
        backend
            .copy_d2h(
                toks_b
                    .slice(u64::from(rows) * 4, u64::from(rows) * 4)
                    .expect("sl"),
                &mut got_bytes,
            )
            .expect("d2h");
        let got_ids: Vec<u32> = got_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().expect("4b")))
            .collect();

        let cands_1 =
            shiso_core::alloc(&backend, u64::from(DRAFT_Q2_SCREEN_BLOCKS) * 4).expect("c1");
        let pval_1 = shiso_core::alloc(&backend, u64::from(ARGMAX_STAGE1_BLOCKS) * 4).expect("pv1");
        let pidx_1 = shiso_core::alloc(&backend, u64::from(ARGMAX_STAGE1_BLOCKS) * 4).expect("pi1");
        let toks_1 = shiso_core::alloc(&backend, 8).expect("t1");
        for r in 0..rows {
            ops::lm_head_q2_draft(
                backend.as_ref(),
                LmScreenArgs {
                    rows: 1,
                    vocab,
                    in_dim: dim,
                    has_suppressed: 1,
                },
                1,
                &LmHeadQ2DraftViews {
                    noise: noise.slice(u64::from(r) * 16, 16).expect("noise row"),
                    x: x_d
                        .slice(u64::from(r * dim) * 4, u64::from(dim) * 4)
                        .expect("xr"),
                    w_bf16: w_d.view(),
                    q2: q1.view(),
                    s2: s1.view(),
                    suppressed_mask: mask_d.view(),
                    cand_ids: cands_1.view(),
                    part_val: pval_1.view(),
                    part_idx: pidx_1.view(),
                    step_tokens: toks_1.view(),
                },
            )
            .expect("single q1 draft");
            let mut wb = [0u8; 4];
            backend.sync().expect("sync");
            backend
                .copy_d2h(toks_1.slice(4, 4).expect("t1s"), &mut wb)
                .expect("d2h 1");
            let want_id = u32::from_le_bytes(wb);
            assert_eq!(
                got_ids[r as usize], want_id,
                "lm_head_q1_draft_batch row {r} diverged from single-row q1 draft (rows={rows})"
            );
        }
    }
}

/// Builds a self-contained synthetic `NemoChonk` checkpoint directory (`M-M*E`, `dim=128`,
/// `head_dim=256`, `n_heads=4`, `topk=8`, `vocab=256`, `moe=8 experts/top_k=2`,
/// embedded `mtp` depth=3) and verifies cross-session `decode_batch`, `speculate_batch`,
/// and `verify_blocks`/`settle_blocks` (`C=2` and `C=4`) against single-session execution.
#[test]
#[ignore = "requires a CUDA device"]
fn batched_model_decode_and_verify_blocks_match_single_session() {
    use shiso_core::model::{BlockStep, KeptDrafts, SamplingParams};
    use shiso_core::{CoreError, DecodeStep, DraftHint, Model, Speculating, TokenId};
    use shiso_models::nemochonk::NemoChonkModel;

    let Some(gpu) = open_gpu() else { return };
    let backend = Arc::clone(gpu.device());

    // Write a minimal valid synthetic checkpoint (`params.json` + `consolidated.safetensors`).
    let dir = std::env::temp_dir().join(format!("shiso_nc_batch_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir temp checkpoint");

    let dim = 128usize;
    let hidden_dim = 256usize;
    let head_dim = 256usize;
    let n_heads = 4usize;
    let n_kv_heads = 1usize;
    let vocab = 256usize;
    let n_streams = 3usize;
    let gdp_heads = 2usize;
    let gdp_qk = 32usize;
    let gdp_v = 16usize;
    let gdp_hh = 3usize;
    let conv_k = 4usize;
    let idx_h = 4usize;
    let idx_d = 128usize;
    let ne = 8usize;
    let top_k = 2usize;
    let ld = 64usize;
    let eh = 64usize;

    let params_json = format!(
        r#"{{
            "dim": {dim},
            "n_layers": 5,
            "head_dim": {head_dim},
            "hidden_dim": {hidden_dim},
            "n_heads": {n_heads},
            "n_kv_heads": {n_kv_heads},
            "norm_eps": 1e-5,
            "vocab_size": {vocab},
            "tied_embeddings": false,
            "max_position_embeddings": 1024,
            "nope": "nope",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "unemb_logits_in_fp32": true,
            "hybrid_layer_pattern": "M-M*E",
            "gdp": {{
                "n_qk_heads": {gdp_heads},
                "n_v_heads": {gdp_heads},
                "qk_head_dim": {gdp_qk},
                "v_head_dim": {gdp_v},
                "conv_kernel_size": {conv_k},
                "output_gate": "mamba2",
                "decay": {{ "activation": "softplus", "lower_bound": null }},
                "num_householder": {gdp_hh}
            }},
            "dsa": {{
                "topk": 8,
                "n_heads": {idx_h},
                "head_dim": {idx_d},
                "rope_head_dim": 0,
                "ssmax_scaling": false,
                "norm_eps": 1e-6,
                "sharing": "off,off,off,full,off",
                "fp8_indexer": true,
                "fp8_kv_cache": true
            }},
            "moe": {{
                "num_experts": {ne},
                "num_experts_per_tok": {top_k},
                "routed_scale": 3.16,
                "expert_hidden_dim": {eh},
                "num_shared_experts": 1,
                "expert_latent_dim": {ld},
                "expert_latent_rms_norm": true,
                "shortcut_moe_pos1": true,
                "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": true,
                "router_bias_space": "score"
            }},
            "residual": {{
                "residual_discount": null,
                "wide_residual": {{
                    "num_residuals": {n_streams},
                    "wide_embedding": false,
                    "retention": {{ "max_forget": 0.1 }}
                }}
            }},
            "mtp": {{
                "n_layers": 1,
                "depth": 3,
                "is_moe": true,
                "shortcut_moe": true,
                "norm_strategy": "megatron",
                "target_activation_layers": "-1",
                "nope": "nope",
                "dsa": {{
                    "topk": 8,
                    "n_heads": {idx_h},
                    "head_dim": {idx_d},
                    "rope_head_dim": 0,
                    "ssmax_scaling": false,
                    "norm_eps": 1e-6,
                    "sharing": "full",
                    "fp8_indexer": true,
                    "fp8_kv_cache": false
                }}
            }}
        }}"#
    );
    std::fs::write(dir.join("params.json"), params_json).expect("write params.json");

    struct TensorBuilder {
        entries: Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
        seed: u64,
    }
    impl TensorBuilder {
        fn new() -> Self {
            Self {
                entries: Vec::new(),
                seed: 0x1234_5678_9abc_def0,
            }
        }
        fn add_bf16(&mut self, name: impl Into<String>, shape: Vec<usize>, scale: f32) {
            let n: usize = shape.iter().product();
            self.seed = self.seed.wrapping_add(1);
            let vals = deterministic_vec(n, self.seed, scale);
            let mut bytes = Vec::with_capacity(n * 2);
            for v in vals {
                bytes.extend_from_slice(&bf16_from_f32(v).to_le_bytes());
            }
            self.entries.push((name.into(), "BF16", shape, bytes));
        }
        fn add_bf16_ones(&mut self, name: impl Into<String>, shape: Vec<usize>) {
            let n: usize = shape.iter().product();
            let one = bf16_from_f32(1.0).to_le_bytes();
            let mut bytes = Vec::with_capacity(n * 2);
            for _ in 0..n {
                bytes.extend_from_slice(&one);
            }
            self.entries.push((name.into(), "BF16", shape, bytes));
        }
        fn add_f32(&mut self, name: impl Into<String>, shape: Vec<usize>, scale: f32) {
            let n: usize = shape.iter().product();
            self.seed = self.seed.wrapping_add(1);
            let vals = deterministic_vec(n, self.seed, scale);
            let mut bytes = Vec::with_capacity(n * 4);
            for v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            self.entries.push((name.into(), "F32", shape, bytes));
        }
        fn add_u8(&mut self, name: impl Into<String>, shape: Vec<usize>, base: u8, span: u8) {
            let n: usize = shape.iter().product();
            self.seed = self.seed.wrapping_add(1);
            let mut s = self.seed;
            let mut bytes = Vec::with_capacity(n);
            for _ in 0..n {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let v = base.wrapping_add(((s >> 56) as u8) % span);
                bytes.push(v);
            }
            self.entries.push((name.into(), "U8", shape, bytes));
        }
        fn add_conn(&mut self, prefix: &str, s: usize) {
            self.add_bf16(format!("{prefix}.reader.read_logit"), vec![s], 0.2);
            self.add_bf16(format!("{prefix}.writer.write_logit"), vec![s], 0.2);
            self.add_bf16(
                format!("{prefix}.writer.discount.retention_logit"),
                vec![s],
                0.2,
            );
        }
        fn add_gdp(&mut self, p: &str, cfg: &(usize, usize, usize, usize, usize, usize)) {
            let &(d, nh, qk, vd, hh, ck) = cfg;
            let qd = nh * qk;
            let kd = qd * hh;
            let vo = nh * vd;
            let vdim = vo * hh;
            let nb = nh * hh;
            self.add_bf16_ones(format!("{p}.attention_norm.weight"), vec![d]);
            self.add_bf16(format!("{p}.attention.wq.weight"), vec![qd, d], 0.08);
            self.add_bf16(format!("{p}.attention.wk.weight"), vec![kd, d], 0.08);
            self.add_bf16(format!("{p}.attention.wv.weight"), vec![vdim, d], 0.08);
            self.add_bf16(format!("{p}.attention.wo_gate.weight"), vec![vo, d], 0.08);
            self.add_bf16(format!("{p}.attention.w_decay.weight"), vec![nh, d], 0.08);
            self.add_bf16(format!("{p}.attention.w_beta.weight"), vec![nb, d], 0.08);
            self.add_bf16(format!("{p}.attention.q_conv1d.weight"), vec![qd, ck], 0.2);
            self.add_bf16(format!("{p}.attention.k_conv1d.weight"), vec![kd, ck], 0.2);
            self.add_bf16(
                format!("{p}.attention.v_conv1d.weight"),
                vec![vdim, ck],
                0.2,
            );
            self.add_bf16(format!("{p}.attention.decay.A_log"), vec![nh], 0.3);
            self.add_bf16(format!("{p}.attention.decay.dt_bias"), vec![nh], 0.3);
            self.add_bf16_ones(format!("{p}.attention.o_norm.weight"), vec![vo]);
            self.add_bf16(format!("{p}.attention.wo.weight"), vec![d, vo], 0.08);
        }
        fn add_mqa(&mut self, p: &str, cfg: &(usize, usize, usize, usize, usize, usize)) {
            let &(d, nh, nkv, hd, ih, id) = cfg;
            let qd = nh * hd;
            let kvd = nkv * hd;
            self.add_bf16_ones(format!("{p}.attention_norm.weight"), vec![d]);
            self.add_bf16(format!("{p}.attention.wq.weight"), vec![qd, d], 0.08);
            self.add_bf16(format!("{p}.attention.wk.weight"), vec![kvd, d], 0.08);
            self.add_bf16(format!("{p}.attention.wv.weight"), vec![kvd, d], 0.08);
            self.add_bf16(format!("{p}.attention.wo.weight"), vec![d, qd], 0.08);
            self.add_bf16_ones(
                format!("{p}.attention.indexer.q_input_norm.weight"),
                vec![d],
            );
            self.add_bf16(
                format!("{p}.attention.indexer.q_input_norm.bias"),
                vec![d],
                0.05,
            );
            self.add_bf16(
                format!("{p}.attention.indexer.wq_b.weight"),
                vec![ih * id, d],
                0.08,
            );
            self.add_bf16(
                format!("{p}.attention.indexer.wk.weight"),
                vec![id, d],
                0.08,
            );
            self.add_bf16_ones(format!("{p}.attention.indexer.k_norm.weight"), vec![id]);
            self.add_bf16(format!("{p}.attention.indexer.k_norm.bias"), vec![id], 0.05);
            self.add_bf16(
                format!("{p}.attention.indexer.weights_proj.weight"),
                vec![ih, d],
                0.08,
            );
        }
        fn add_moe(&mut self, p: &str, cfg: &(usize, usize, usize, usize, usize), has_conn: bool) {
            let &(d, ne, ld, eh, s) = cfg;
            if has_conn {
                self.add_conn(&format!("{p}.ffn_connection"), s);
                self.add_bf16(format!("{p}.shortcut_moe_reader.read_logit"), vec![s], 0.2);
            }
            self.add_bf16_ones(format!("{p}.ffn_norm.weight"), vec![d]);
            self.add_bf16_ones(format!("{p}.shortcut_moe_pre_norm.weight"), vec![d]);
            self.add_bf16(format!("{p}.gate.weight"), vec![ne, d], 0.08);
            self.add_bf16(
                format!("{p}.routed_expert_down_proj.weight"),
                vec![ld, d],
                0.08,
            );
            self.add_f32(format!("{p}.router_biases"), vec![ne], 0.1);
            self.add_bf16_ones(format!("{p}.routed_expert_norm.weight"), vec![ld]);
            self.add_bf16(
                format!("{p}.routed_expert_up_proj.weight"),
                vec![d, ld],
                0.08,
            );
            self.add_bf16(format!("{p}.shared_experts.w1.weight"), vec![eh, d], 0.08);
            self.add_bf16(format!("{p}.shared_experts.w2.weight"), vec![d, eh], 0.08);
            for e in 0..ne {
                self.add_u8(
                    format!("{p}.experts.{e}.w1.weight"),
                    vec![eh, ld / 2],
                    0,
                    255,
                );
                self.add_u8(
                    format!("{p}.experts.{e}.w1.weight_scale"),
                    vec![eh, ld / 32],
                    122,
                    5,
                );
                self.add_u8(
                    format!("{p}.experts.{e}.w2.weight"),
                    vec![ld, eh / 2],
                    0,
                    255,
                );
                self.add_u8(
                    format!("{p}.experts.{e}.w2.weight_scale"),
                    vec![ld, eh / 32],
                    122,
                    5,
                );
            }
        }
        fn write_safetensors(self, path: &std::path::Path) {
            let mut header = serde_json::Map::new();
            let mut payload = Vec::new();
            for (name, dtype, shape, bytes) in self.entries {
                let start = payload.len();
                payload.extend_from_slice(&bytes);
                let end = payload.len();
                header.insert(
                    name,
                    serde_json::json!({
                        "dtype": dtype,
                        "shape": shape,
                        "data_offsets": [start, end],
                    }),
                );
            }
            let header_bytes = serde_json::to_vec(&header).expect("serialize header");
            let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
            out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
            out.extend_from_slice(&header_bytes);
            out.extend_from_slice(&payload);
            std::fs::write(path, out).expect("write consolidated.safetensors");
        }
    }

    let mut tb = TensorBuilder::new();
    tb.add_bf16("tok_embeddings.weight", vec![vocab, dim], 0.3);
    tb.add_bf16("wide_residual_readout.read_logit", vec![n_streams], 0.2);
    tb.add_bf16_ones("norm.weight", vec![dim]);
    tb.add_bf16("output.weight", vec![vocab, dim], 0.25);
    let gdp_cfg = (dim, gdp_heads, gdp_qk, gdp_v, gdp_hh, conv_k);
    let mqa_cfg = (dim, n_heads, n_kv_heads, head_dim, idx_h, idx_d);
    let moe_cfg = (dim, ne, ld, eh, n_streams);
    // Block 0: M- (layers.0 GDP + layers.1 Dense)
    tb.add_conn("layers.0.attention_connection", n_streams);
    tb.add_gdp("layers.0", &gdp_cfg);
    tb.add_conn("layers.1.ffn_connection", n_streams);
    tb.add_bf16_ones("layers.1.ffn_norm.weight", vec![dim]);
    tb.add_bf16("layers.1.ffn.ffn.w1.weight", vec![hidden_dim, dim], 0.08);
    tb.add_bf16("layers.1.ffn.ffn.w2.weight", vec![dim, hidden_dim], 0.08);
    // Block 1: M (layers.2 GDP, no FFN)
    tb.add_conn("layers.2.attention_connection", n_streams);
    tb.add_gdp("layers.2", &gdp_cfg);
    // Block 2: *E (layers.3 Sparse MQA + layers.4 ShortcutMoE)
    tb.add_conn("layers.3.attention_connection", n_streams);
    tb.add_mqa("layers.3", &mqa_cfg);
    tb.add_moe("layers.4", &moe_cfg, true);
    // Embedded MTP drafter (mtp_layers.0)
    tb.add_bf16_ones("mtp_norm_e.weight", vec![dim]);
    tb.add_bf16_ones("mtp_norm_h.weight", vec![dim]);
    tb.add_bf16("mtp_linear.weight", vec![dim, 2 * dim], 0.08);
    tb.add_bf16_ones("mtp_norm.weight", vec![dim]);
    tb.add_mqa("mtp_layers.0", &mqa_cfg);
    tb.add_moe("mtp_layers.0", &moe_cfg, false);
    tb.write_safetensors(&dir.join("consolidated.safetensors"));

    let prompts: [Vec<TokenId>; 4] = [
        vec![3, 19, 44].into_iter().map(TokenId::new).collect(),
        vec![7, 22, 81, 14, 99, 5, 110]
            .into_iter()
            .map(TokenId::new)
            .collect(),
        vec![12, 33, 54, 75, 96, 117, 138, 159, 180, 201, 222]
            .into_iter()
            .map(TokenId::new)
            .collect(),
        vec![61, 12, 88, 45, 200]
            .into_iter()
            .map(TokenId::new)
            .collect(),
    ];

    let read_logits_row =
        |backend: &Arc<dyn Backend>, logits: &shiso_core::Logits<'_>, row: u32| {
            let mut bytes = vec![0u8; vocab * 4];
            backend
                .copy_d2h(logits.row(row).expect("row"), &mut bytes)
                .expect("d2h row");
            bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().expect("4b")))
                .collect::<Vec<f32>>()
        };
    let read_picks = |backend: &Arc<dyn Backend>, logits: &shiso_core::Logits<'_>, n: usize| {
        let mut bytes = vec![0u8; n * 4];
        backend
            .copy_d2h(
                logits
                    .picks()
                    .expect("picks")
                    .slice(0, (n * 4) as u64)
                    .expect("ps"),
                &mut bytes,
            )
            .expect("d2h picks");
        bytes
            .chunks_exact(4)
            .map(|c| TokenId::new(i32::from_le_bytes(c.try_into().expect("4b")) as u32))
            .collect::<Vec<_>>()
    };

    // 1. Test `decode_batch` (MTP=0) for C=2 and C=4 across dense->sparse transition (topk=8).
    for c in [2usize, 4] {
        let mut ref_model = NemoChonkModel::load_with_options(Arc::clone(&backend), &dir, 128, 0)
            .expect("load ref");
        let mut bat_model = NemoChonkModel::load_with_options(Arc::clone(&backend), &dir, 128, 0)
            .expect("load bat");

        let mut ref_s = Vec::new();
        let mut bat_s = Vec::new();
        let mut next_ref = Vec::new();
        let mut next_bat = Vec::new();
        for p in &prompts[..c] {
            let rs = ref_model.open_session().expect("open rs");
            let bs = bat_model.open_session().expect("open bs");
            let rt = {
                let l = ref_model.prefill_last(rs, p).expect("ref prefill");
                read_picks(&backend, &l, 1)[0]
            };
            let bt = {
                let l = bat_model.prefill_last(bs, p).expect("bat prefill");
                read_picks(&backend, &l, 1)[0]
            };
            assert_eq!(bt, rt);
            ref_s.push(rs);
            bat_s.push(bs);
            next_ref.push(rt);
            next_bat.push(bt);
        }

        // Run 8 decode steps so shorter sessions cross topk=8 while longer sessions are already sparse.
        for step in 0..8 {
            let mut ref_logits = Vec::new();
            for i in 0..c {
                let l = ref_model
                    .decode_batch(&[DecodeStep {
                        session: ref_s[i],
                        token: next_ref[i],
                    }])
                    .expect("ref decode");
                ref_logits.push(read_logits_row(&backend, &l, 0));
                next_ref[i] = read_picks(&backend, &l, 1)[0];
            }
            let steps: Vec<DecodeStep> = (0..c)
                .map(|i| DecodeStep {
                    session: bat_s[i],
                    token: next_bat[i],
                })
                .collect();
            let bl = bat_model.decode_batch(&steps).expect("bat decode");
            let bpicks = read_picks(&backend, &bl, c);
            for i in 0..c {
                let got_row = read_logits_row(&backend, &bl, i as u32);
                let diff = max_abs_diff(&got_row, &ref_logits[i]);
                assert!(
                    diff < 1e-4,
                    "decode_batch C={c} step={step} sess={i} logit diff {diff}"
                );
                assert_eq!(
                    bpicks[i], next_ref[i],
                    "decode_batch C={c} step={step} sess={i} pick mismatch"
                );
            }
            next_bat = bpicks;
        }
        ref_model.teardown().expect("td ref");
        bat_model.teardown().expect("td bat");
    }

    // 2. Test `speculate_batch` and `verify_blocks`/`settle_blocks` (MTP=3) for C=2 and C=4.
    for c in [2usize, 4] {
        let mut ref_model = NemoChonkModel::load_with_options(Arc::clone(&backend), &dir, 128, 3)
            .expect("load ref3");
        let mut bat_model = NemoChonkModel::load_with_options(Arc::clone(&backend), &dir, 128, 3)
            .expect("load bat3");

        let mut ref_s = Vec::new();
        let mut bat_s = Vec::new();
        let mut cur_ref = Vec::new();
        let mut cur_bat = Vec::new();
        for p in &prompts[..c] {
            let rs = ref_model.open_session().expect("open rs");
            let bs = bat_model.open_session().expect("open bs");
            let rt = {
                let l = ref_model.prefill_last(rs, p).expect("ref prefill");
                read_picks(&backend, &l, 1)[0]
            };
            let bt = {
                let l = bat_model.prefill_last(bs, p).expect("bat prefill");
                read_picks(&backend, &l, 1)[0]
            };
            ref_s.push(rs);
            bat_s.push(bs);
            cur_ref.push(rt);
            cur_bat.push(bt);
        }

        // 2a. Multi-step `speculate_batch` vs independent `speculate`.
        for step in 0..4 {
            let mut want_spec = Vec::new();
            for i in 0..c {
                let sp = ref_model.speculate(ref_s[i], cur_ref[i]).expect("ref spec");
                cur_ref[i] = *sp.produced.last().expect("non-empty");
                want_spec.push(sp);
            }
            let pairs: Vec<(shiso_core::SessionId, TokenId)> =
                (0..c).map(|i| (bat_s[i], cur_bat[i])).collect();
            let got_spec = bat_model.speculate_batch(&pairs).expect("bat spec");
            for i in 0..c {
                assert_eq!(
                    got_spec[i].drafted, want_spec[i].drafted,
                    "speculate_batch C={c} step={step} sess={i} drafted mismatch"
                );
                assert_eq!(
                    got_spec[i].produced, want_spec[i].produced,
                    "speculate_batch C={c} step={step} sess={i} produced mismatch"
                );
                assert_eq!(
                    got_spec[i].accepted, want_spec[i].accepted,
                    "speculate_batch C={c} step={step} sess={i} accepted mismatch"
                );
                cur_bat[i] = *got_spec[i].produced.last().expect("non-empty");
            }
        }

        // 2b. All-greedy `verify_blocks` + `settle_blocks` (exercises batched Q4 `tops` path).
        let mut greedy_ref_drafts = Vec::with_capacity(c);
        for i in 0..c {
            let blk = ref_model
                .verify_block(ref_s[i], cur_ref[i], DraftHint::greedy(), &[])
                .expect("ref greedy verify_block")
                .expect("Some");
            greedy_ref_drafts.push(blk.drafts.clone());
            let acc = (i as u32) % 2;
            ref_model
                .settle_block(ref_s[i], blk, acc)
                .expect("ref greedy settle");
        }
        let greedy_steps: Vec<BlockStep<'_>> = (0..c)
            .map(|i| BlockStep {
                session: bat_s[i],
                first: cur_bat[i],
                hint: DraftHint::greedy(),
                proposal: &[],
            })
            .collect();
        let greedy_bat_blocks = bat_model
            .verify_blocks(&greedy_steps)
            .expect("bat greedy verify_blocks")
            .expect("Some");
        assert_eq!(greedy_bat_blocks.len(), c);
        for i in 0..c {
            assert_eq!(greedy_bat_blocks[i].drafts, greedy_ref_drafts[i]);
            assert_eq!(
                greedy_bat_blocks[i].tops.len(),
                1 + greedy_bat_blocks[i].drafts.len(),
                "all-greedy verify_blocks must return Q4 tops"
            );
            assert!(greedy_bat_blocks[i].logits.is_empty());
        }
        let greedy_kept: Vec<KeptDrafts> = (0..c)
            .map(|i| KeptDrafts {
                session: bat_s[i],
                accepted: (i as u32) % 2,
            })
            .collect();
        bat_model
            .settle_blocks(&greedy_kept)
            .expect("greedy settle_blocks");

        // 2c. `verify_blocks` + `settle_blocks` with mixed greedy/sampled hints,
        // custom proposal overrides, and forced heterogeneous partial acceptances (`0, 2, 1, 3`).
        let forced_kept = [0u32, 2, 1, 3];
        let custom_prop = [TokenId::new(11), TokenId::new(22)];
        let sampled_hint = DraftHint {
            key: 42,
            sampling: SamplingParams {
                temperature: 0.7,
                top_k: std::num::NonZeroU32::new(40),
                top_p: 0.9,
                min_p: 0.0,
            },
        };
        let mut ref_blocks = Vec::new();
        for i in 0..c {
            let prop: &[TokenId] = if i == 1 { &custom_prop } else { &[] };
            let blk = ref_model
                .verify_block(ref_s[i], cur_ref[i], sampled_hint, prop)
                .expect("ref verify_block")
                .expect("Some");
            let acc = forced_kept[i].min(blk.drafts.len() as u32);
            ref_blocks.push(blk.clone());
            ref_model
                .settle_block(ref_s[i], blk, acc)
                .expect("ref settle");
        }

        let block_steps: Vec<BlockStep<'_>> = (0..c)
            .map(|i| BlockStep {
                session: bat_s[i],
                first: cur_bat[i],
                hint: if i % 2 == 0 {
                    DraftHint::greedy()
                } else {
                    sampled_hint
                },
                // Pin verified draft tokens to `ref_blocks[i].drafts` (which already includes
                // `custom_prop` for session 1) so every row verifies identical tokens even if
                // 7-bit BF16 cuBLAS rounding from step 2b flips a random synthetic draft tie.
                proposal: ref_blocks[i].drafts.as_slice(),
            })
            .collect();
        let bat_blocks = bat_model
            .verify_blocks(&block_steps)
            .expect("bat verify_blocks")
            .expect("Some");
        assert_eq!(bat_blocks.len(), c);
        for i in 0..c {
            assert_eq!(
                bat_blocks[i].drafts, ref_blocks[i].drafts,
                "verify_blocks C={c} sess={i} drafts mismatch"
            );
            // Mixed batch returns full logits for every row; verify tight cosine & max_abs
            // against single-session reference (batched rows >= 5 uses cuBLAS BF16 activations).
            assert_eq!(
                bat_blocks[i].logits.len(),
                (1 + bat_blocks[i].drafts.len()) * vocab
            );
            for row in 0..=bat_blocks[i].drafts.len() {
                let got_row = bat_blocks[i].row(row);
                let want_row = ref_blocks[i].row(row);
                let diff = max_abs_diff(got_row, want_row);
                let (mut dot, mut ng, mut nw) = (0.0_f64, 0.0_f64, 0.0_f64);
                for (&g, &w) in got_row.iter().zip(want_row) {
                    assert!(g.is_finite());
                    dot += f64::from(g) * f64::from(w);
                    ng += f64::from(g) * f64::from(g);
                    nw += f64::from(w) * f64::from(w);
                }
                let cos = dot / (ng.sqrt() * nw.sqrt());
                assert!(
                    cos > 0.999 && diff < 0.05,
                    "verify_blocks C={c} sess={i} row={row} diverged: cos={cos:.6}, diff={diff:.6}"
                );
            }
        }

        let kept: Vec<KeptDrafts> = (0..c)
            .map(|i| KeptDrafts {
                session: bat_s[i],
                accepted: forced_kept[i].min(bat_blocks[i].drafts.len() as u32),
            })
            .collect();
        bat_model.settle_blocks(&kept).expect("settle_blocks");

        // Follow up with a batched `decode_batch` step to prove GDP rollback + MTP KV caches
        // remained 100% aligned with single-session reference after heterogeneous partial settles!
        let probe_tok = TokenId::new(77);
        let mut ref_after = Vec::new();
        for &sess in ref_s.iter().take(c) {
            let l = ref_model
                .decode_batch(&[DecodeStep {
                    session: sess,
                    token: probe_tok,
                }])
                .expect("ref post-settle decode");
            ref_after.push(read_logits_row(&backend, &l, 0));
        }
        let bat_steps: Vec<DecodeStep> = (0..c)
            .map(|i| DecodeStep {
                session: bat_s[i],
                token: probe_tok,
            })
            .collect();
        let bat_after = bat_model
            .decode_batch(&bat_steps)
            .expect("bat post-settle decode");
        for (i, ref_row) in ref_after.iter().enumerate().take(c) {
            let got_row = read_logits_row(&backend, &bat_after, i as u32);
            let diff = max_abs_diff(&got_row, ref_row);
            assert!(
                diff < 0.05,
                "post-settle decode_batch C={c} sess={i} diverged (diff={diff})"
            );
        }

        // Verify error contracts: `settle_blocks` without preceding `verify_blocks` returns
        // Unsupported; wrong session order returns Unsupported; `accepted > drafted` returns ShapeMismatch.
        assert!(matches!(
            bat_model.settle_blocks(&kept),
            Err(CoreError::Unsupported { .. })
        ));
        let _ = bat_model
            .verify_blocks(&greedy_steps)
            .expect("verify before order test")
            .expect("Some");
        let mut wrong_order = vec![
            KeptDrafts {
                session: bat_s[1],
                accepted: 0,
            },
            KeptDrafts {
                session: bat_s[0],
                accepted: 0,
            },
        ];
        for &sid in &bat_s[2..c] {
            wrong_order.push(KeptDrafts {
                session: sid,
                accepted: 0,
            });
        }
        assert!(matches!(
            bat_model.settle_blocks(&wrong_order),
            Err(CoreError::Unsupported { .. })
        ));
        let _ = bat_model
            .verify_blocks(&greedy_steps)
            .expect("verify before overflow test")
            .expect("Some");
        let mut over_kept = greedy_kept.clone();
        over_kept[0].accepted = 99;
        assert!(matches!(
            bat_model.settle_blocks(&over_kept),
            Err(CoreError::ShapeMismatch { .. })
        ));

        ref_model.teardown().expect("td ref3");
        bat_model.teardown().expect("td bat3");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "requires a CUDA device"]
fn prefill_fast_kernels_match_scalar_reference() {
    use shiso_models::nemochonk::ops::{
        self, BatchRowMeta, BatchSessMeta, FastCaps, GdpConvQkvPrefillViews, GdpConvQkvSnapArgs,
        GdpConvQkvSnapViews, GdpPrefillPrepArgs, GdpPrefillPrepViews, GdpPrefillScanArgs,
        GdpPrefillScanBatchArgs, GdpPrefillScanBatchViews, GdpPrefillScanViews, GdpRecSnapArgs,
        GdpRecurrenceViews, IdxKCacheArgs, IdxQQuantArgs, IdxScoresArgs, LinearArgs,
        MOE_PREFILL_GROUP_ROWS, MoePlanPrefillArgs, MoeW1Args, MoeW1TcArgs, MoeW1TcViews,
        MoeW2Args, MoeW2TcArgs, MoeW2TcViews, MqaAttnArgs, MqaAttnBatchArgs, MqaKvWriteArgs,
    };

    let Some(gpu) = open_gpu() else { return };
    let backend = Arc::clone(gpu.device());
    let caps = FastCaps::probe(backend.as_ref());
    assert!(
        caps.prefill_fast,
        "CUDA backend must expose prefill_fast kernels"
    );
    let pack = backend
        .as_pointers()
        .expect("CUDA backend must expose PointerPack");

    // 1. Exact 2-pass BF16 (hi + lo residual) GEMM vs scalar FP32 `linear_bf16_direct`.
    {
        let rows = 64u32;
        let in_dim = 512u32;
        let out_dim = 128u32;
        let x_d = upload_f32(
            &backend,
            &deterministic_vec((rows * in_dim) as usize, 1001, 0.4),
        );
        let w_d = upload_u16(
            &backend,
            &deterministic_vec((out_dim * in_dim) as usize, 1002, 0.2)
                .into_iter()
                .map(bf16_from_f32)
                .collect::<Vec<_>>(),
        );
        let x_bf16 = shiso_core::alloc(&backend, u64::from(rows * in_dim) * 2).expect("xb");
        let out_ref = shiso_core::alloc(&backend, u64::from(rows * out_dim) * 4).expect("or");
        let out_got = shiso_core::alloc(&backend, u64::from(rows * out_dim) * 4).expect("og");
        let args = LinearArgs {
            rows,
            in_dim,
            out_dim,
        };
        ops::linear_bf16_direct(
            backend.as_ref(),
            args,
            x_d.view(),
            w_d.view(),
            out_ref.view(),
        )
        .expect("direct");
        ops::f32_to_bf16(backend.as_ref(), rows * in_dim, x_d.view(), x_bf16.view()).expect("hi");
        assert!(
            ops::linear_bf16_precast(
                backend.as_ref(),
                args,
                x_bf16.view(),
                w_d.view(),
                out_got.view(),
                0.0
            )
            .expect("gemm hi")
        );
        ops::f32_to_bf16_lo(backend.as_ref(), rows * in_dim, x_d.view(), x_bf16.view())
            .expect("lo");
        assert!(
            ops::linear_bf16_precast(
                backend.as_ref(),
                args,
                x_bf16.view(),
                w_d.view(),
                out_got.view(),
                1.0
            )
            .expect("gemm lo")
        );
        let got = read_f32(&backend, &out_got, (rows * out_dim) as usize);
        let want = read_f32(&backend, &out_ref, (rows * out_dim) as usize);
        let diff = max_abs_diff(&got, &want);
        assert!(
            diff < 5e-4,
            "2-pass hi+lo BF16 GEMM diverged from FP32 linear_bf16_direct (diff={diff})"
        );
    }

    // 2. BF16 Tensor-Core grouped compacted MXFP4 W1 + W2 vs dense scalar W1 + W2.
    {
        let ne = 8usize;
        let ld = 768usize;
        let eh = 256usize;
        let n_blks = eh / 32;
        let w1_row_bytes = ld / 2;
        let s1_row_bytes = ld / 32;
        let half_eh = eh / 2;
        let clamp_scale = 16.0_f32;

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
        let mut max_live = 0u32;
        let mut rng = 0x77b1_34c9_9012_44de_u64;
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
            let dead_start = (e * 17) % (eh - 32);
            for c in dead_start..dead_start + 29 {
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
            max_live = max_live.max(live.len() as u32);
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

        let rows = 96u32;
        let top_k = 4u32;
        let total_pairs = rows * top_k;
        let max_items = total_pairs
            .min(ne as u32 + total_pairs / MOE_PREFILL_GROUP_ROWS)
            .max(1);
        let ids: Vec<u32> = (0..total_pairs)
            .map(|p| ((p * 5 + p / 7) as usize % ne) as u32)
            .collect();
        let x_host = deterministic_vec(rows as usize * ld, 1010, 0.15);
        let x_d = upload_f32(&backend, &x_host);
        let x_bf16 = shiso_core::alloc(&backend, u64::from(rows) * ld as u64 * 2).expect("xb");
        ops::f32_to_bf16(
            backend.as_ref(),
            rows * ld as u32,
            x_d.view(),
            x_bf16.view(),
        )
        .expect("cast x");
        let ids_d = upload_u32(&backend, &ids);
        let wts_d = upload_f32(
            &backend,
            &deterministic_vec(total_pairs as usize, 1011, 0.5)
                .into_iter()
                .map(|v| v.abs() + 0.1)
                .collect::<Vec<_>>(),
        );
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

        let act_ref =
            shiso_core::alloc(&backend, u64::from(total_pairs) * eh as u64 * 4).expect("ar");
        let slots_ref =
            shiso_core::alloc(&backend, u64::from(total_pairs) * ld as u64 * 4).expect("sr");
        let out_ref = shiso_core::alloc(&backend, u64::from(rows) * ld as u64 * 4).expect("or");
        let act_tc =
            shiso_core::alloc(&backend, u64::from(total_pairs) * eh as u64 * 2).expect("atc");
        let slots_tc =
            shiso_core::alloc(&backend, u64::from(total_pairs) * ld as u64 * 4).expect("stc");
        let out_tc = shiso_core::alloc(&backend, u64::from(rows) * ld as u64 * 4).expect("otc");
        let sorted = shiso_core::alloc(&backend, u64::from(total_pairs) * 4).expect("srt");
        let items = shiso_core::alloc(&backend, u64::from(max_items) * 16).expect("it");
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
        .expect("ref w1");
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
        .expect("ref w2");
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
        .expect("ref red");

        ops::moe_plan_groups_prefill(
            backend.as_ref(),
            MoePlanPrefillArgs {
                rows,
                top_k,
                n_experts: ne as u32,
                max_items,
                group_rows: MOE_PREFILL_GROUP_ROWS,
            },
            ids_d.view(),
            sorted.view(),
            items.view(),
            num_items.view(),
        )
        .expect("plan prefill");
        ops::moe_mxfp4_w1_tc_grouped(
            backend.as_ref(),
            MoeW1TcArgs {
                rows,
                top_k,
                in_dim: ld as u32,
                max_out_dim: eh as u32,
                clamp_scale,
            },
            max_live,
            max_items,
            &MoeW1TcViews {
                x_bf16: x_bf16.view(),
                w1_compact: w1_comp_d.view(),
                s1_compact: s1_comp_d.view(),
                meta: meta_d.view(),
                sorted_pairs: sorted.view(),
                items: items.view(),
                num_items: num_items.view(),
                act_bf16: act_tc.view(),
            },
        )
        .expect("w1 tc");
        ops::moe_mxfp4_w2_tc_grouped(
            backend.as_ref(),
            MoeW2TcArgs {
                rows,
                top_k,
                max_in_dim: eh as u32,
                out_dim: ld as u32,
                orig_k_blocks: n_blks as u32,
            },
            max_items,
            &MoeW2TcViews {
                act_bf16: act_tc.view(),
                w2_col: w2_col_d.view(),
                s2_blk: s2_blk_d.view(),
                live_blk_idx: blk_idx_d.view(),
                meta: meta_d.view(),
                sorted_pairs: sorted.view(),
                items: items.view(),
                num_items: num_items.view(),
                slots_out: slots_tc.view(),
            },
        )
        .expect("w2 tc");
        ops::moe_reduce_topk(
            backend.as_ref(),
            MoeW2Args {
                rows,
                top_k,
                in_dim: eh as u32,
                out_dim: ld as u32,
            },
            slots_tc.view(),
            wts_d.view(),
            out_tc.view(),
        )
        .expect("tc red");

        let got = read_f32(&backend, &out_tc, rows as usize * ld);
        let want = read_f32(&backend, &out_ref, rows as usize * ld);
        let (mut dot, mut ng, mut nw) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (&g, &w) in got.iter().zip(&want) {
            assert!(g.is_finite());
            dot += f64::from(g) * f64::from(w);
            ng += f64::from(g) * f64::from(g);
            nw += f64::from(w) * f64::from(w);
        }
        let cos = dot / (ng.sqrt() * nw.sqrt());
        assert!(
            cos > 0.9999,
            "TC MXFP4 W1+W2 cosine {cos:.6} below 0.9999 (max_abs={})",
            max_abs_diff(&got, &want)
        );
    }

    // 3. Shared-KV Tensor-Core FP8 MQA prefill (single & batched, dense & sparse).
    {
        let n_heads = 16u32;
        let head_dim = 256u32;
        let kv_cap = 128u32;
        let topk = 40u32;
        let scale = (head_dim as f32).powf(-0.5);
        let q_rows = 48u32;
        let pos0 = 24u32;
        let total_kv = pos0 + q_rows;

        let k_all = upload_f32(
            &backend,
            &deterministic_vec((total_kv * head_dim) as usize, 1020, 0.3),
        );
        let v_all = upload_f32(
            &backend,
            &deterministic_vec((total_kv * head_dim) as usize, 1021, 0.3),
        );
        let kv_cache =
            shiso_core::alloc(&backend, u64::from(kv_cap) * ops::FP8_MQA_KV_ROW_BYTES).expect("kv");
        ops::mqa_fp8_kv_write(
            backend.as_ref(),
            MqaKvWriteArgs {
                rows: total_kv,
                head_dim,
                pos0: 0,
                kv_cap,
                amax_floor: 0.0,
            },
            k_all.view(),
            v_all.view(),
            kv_cache.view(),
        )
        .expect("kv write");

        let q_d = upload_f32(
            &backend,
            &deterministic_vec((q_rows * n_heads * head_dim) as usize, 1022, 0.3),
        );
        let mut topk_host = vec![-1i32; (q_rows * topk) as usize];
        for r in 0..q_rows {
            let sl = pos0 + r + 1;
            if sl > topk {
                for j in 0..topk {
                    topk_host[(r * topk + j) as usize] = ((j * 3 + r) % sl) as i32;
                }
            }
        }
        let topk_d = upload_u32(
            &backend,
            &topk_host.iter().map(|&v| v as u32).collect::<Vec<_>>(),
        );
        let out_ref =
            shiso_core::alloc(&backend, u64::from(q_rows * n_heads * head_dim) * 4).expect("or");
        let out_tc =
            shiso_core::alloc(&backend, u64::from(q_rows * n_heads * head_dim) * 4).expect("ot");
        let out_bat =
            shiso_core::alloc(&backend, u64::from(q_rows * n_heads * head_dim) * 4).expect("ob");

        let args = MqaAttnArgs {
            rows: q_rows,
            n_heads,
            head_dim,
            pos0,
            topk,
            scale,
        };
        ops::mqa_fp8_attn(
            backend.as_ref(),
            args,
            q_d.view(),
            kv_cache.view(),
            topk_d.view(),
            out_ref.view(),
        )
        .expect("mqa ref");
        ops::mqa_fp8_attn_tc_prefill(
            backend.as_ref(),
            args,
            q_d.view(),
            kv_cache.view(),
            topk_d.view(),
            out_tc.view(),
        )
        .expect("mqa tc");

        let row_meta_host: Vec<BatchRowMeta> = (0..q_rows)
            .map(|r| BatchRowMeta {
                sess_idx: 0,
                pos: pos0 + r,
                kv_cap,
                row_in_sess: r,
            })
            .collect();
        let row_meta_bytes: Vec<u8> = row_meta_host
            .iter()
            .flat_map(|m| {
                [
                    m.sess_idx.to_le_bytes(),
                    m.pos.to_le_bytes(),
                    m.kv_cap.to_le_bytes(),
                    m.row_in_sess.to_le_bytes(),
                ]
                .concat()
            })
            .collect();
        let row_meta_d = upload_u8(&backend, &row_meta_bytes);
        let kv_ptrs_d = shiso_core::alloc(&backend, 8).expect("kvp");
        pack.pack_pointers(kv_ptrs_d.view(), &[kv_cache.view()])
            .expect("pack kv");
        ops::mqa_fp8_attn_tc_batch(
            backend.as_ref(),
            MqaAttnBatchArgs {
                rows: q_rows,
                n_heads,
                head_dim,
                topk,
                scale,
            },
            row_meta_d.view(),
            q_d.view(),
            kv_ptrs_d.view(),
            topk_d.view(),
            out_bat.view(),
        )
        .expect("mqa tc batch");

        let want = read_f32(&backend, &out_ref, (q_rows * n_heads * head_dim) as usize);
        let got_tc = read_f32(&backend, &out_tc, (q_rows * n_heads * head_dim) as usize);
        let got_bat = read_f32(&backend, &out_bat, (q_rows * n_heads * head_dim) as usize);
        let d_tc = max_abs_diff(&got_tc, &want);
        let d_bat = max_abs_diff(&got_bat, &got_tc);
        assert!(d_tc < 2e-3, "mqa_fp8_attn_tc_prefill diff {d_tc} too large");
        assert!(
            d_bat == 0.0,
            "mqa_fp8_attn_tc_batch must match single tc bit-exact ({d_bat})"
        );
    }

    // 4. Parallel GDP conv1d + Gram-staged exact FP32 GDP scan (single & batched) vs snap reference.
    {
        let rows = 80u32;
        let n_heads = 4u32;
        let qk_dim = 128u32;
        let v_dim = 64u32;
        let num_hh = 3u32;
        let conv_k = 4u32;
        let lags = conv_k - 1;
        let q_ch = n_heads * qk_dim;
        let k_ch = q_ch * num_hh;
        let v_ch = n_heads * v_dim * num_hh;
        let v_out = n_heads * v_dim;
        let st_elems = (n_heads * v_dim * qk_dim) as usize;

        let qw_d = upload_u16(
            &backend,
            &deterministic_vec((q_ch * conv_k) as usize, 1030, 0.3)
                .into_iter()
                .map(bf16_from_f32)
                .collect::<Vec<_>>(),
        );
        let kw_d = upload_u16(
            &backend,
            &deterministic_vec((k_ch * conv_k) as usize, 1031, 0.3)
                .into_iter()
                .map(bf16_from_f32)
                .collect::<Vec<_>>(),
        );
        let vw_d = upload_u16(
            &backend,
            &deterministic_vec((v_ch * conv_k) as usize, 1032, 0.3)
                .into_iter()
                .map(bf16_from_f32)
                .collect::<Vec<_>>(),
        );
        let a_log_d = upload_u16(
            &backend,
            &deterministic_vec(n_heads as usize, 1033, 0.4)
                .into_iter()
                .map(bf16_from_f32)
                .collect::<Vec<_>>(),
        );
        let dt_bias_d = upload_u16(
            &backend,
            &deterministic_vec(n_heads as usize, 1034, 0.4)
                .into_iter()
                .map(bf16_from_f32)
                .collect::<Vec<_>>(),
        );

        let q_src = upload_f32(
            &backend,
            &deterministic_vec((rows * q_ch) as usize, 1035, 0.3),
        );
        let k_src = upload_f32(
            &backend,
            &deterministic_vec((rows * k_ch) as usize, 1036, 0.3),
        );
        let v_src = upload_f32(
            &backend,
            &deterministic_vec((rows * v_ch) as usize, 1037, 0.3),
        );
        let dec = upload_f32(
            &backend,
            &deterministic_vec((rows * n_heads) as usize, 1038, 0.5),
        );
        let beta = upload_f32(
            &backend,
            &deterministic_vec((rows * n_heads * num_hh) as usize, 1039, 0.5),
        );

        let q0 = deterministic_vec((lags * q_ch) as usize, 1040, 0.2);
        let k0 = deterministic_vec((lags * k_ch) as usize, 1041, 0.2);
        let v0 = deterministic_vec((lags * v_ch) as usize, 1042, 0.2);
        let r0 = deterministic_vec(st_elems, 1043, 0.1);

        let q_st_ref = upload_f32(&backend, &q0);
        let k_st_ref = upload_f32(&backend, &k0);
        let v_st_ref = upload_f32(&backend, &v0);
        let r_st_ref = upload_f32(&backend, &r0);
        let q_st_pf = upload_f32(&backend, &q0);
        let k_st_pf = upload_f32(&backend, &k0);
        let v_st_pf = upload_f32(&backend, &v0);
        let r_st_pf = upload_f32(&backend, &r0);
        let r_st_bat = upload_f32(&backend, &r0);

        let q_ref = shiso_core::alloc(&backend, u64::from(rows * q_ch) * 4).expect("qr");
        let k_ref = shiso_core::alloc(&backend, u64::from(rows * k_ch) * 4).expect("kr");
        let v_ref = shiso_core::alloc(&backend, u64::from(rows * v_ch) * 4).expect("vr");
        let o_ref = shiso_core::alloc(&backend, u64::from(rows * v_out) * 4).expect("or");

        let q_pf = shiso_core::alloc(&backend, u64::from(rows * q_ch) * 4).expect("qp");
        let k_pf = shiso_core::alloc(&backend, u64::from(rows * k_ch) * 4).expect("kp");
        let v_pf = shiso_core::alloc(&backend, u64::from(rows * v_ch) * 4).expect("vp");
        let gram = shiso_core::alloc(&backend, u64::from(rows * n_heads * 16) * 4).expect("gr");
        let o_pf = shiso_core::alloc(&backend, u64::from(rows * v_out) * 4).expect("op");
        let o_bat = shiso_core::alloc(&backend, u64::from(rows * v_out) * 4).expect("ob");

        let conv_args = GdpConvQkvSnapArgs {
            rows,
            q_channels: q_ch,
            k_channels: k_ch,
            v_channels: v_ch,
            kernel_size: conv_k,
            save_snaps: 0,
        };
        ops::gdp_conv1d_silu_qkv_snap(
            backend.as_ref(),
            conv_args,
            &GdpConvQkvSnapViews {
                q_src: q_src.view(),
                k_src: k_src.view(),
                v_src: v_src.view(),
                q_w: qw_d.view(),
                k_w: kw_d.view(),
                v_w: vw_d.view(),
                q_state: q_st_ref.view(),
                k_state: k_st_ref.view(),
                v_state: v_st_ref.view(),
                q_dst: q_ref.view(),
                k_dst: k_ref.view(),
                v_dst: v_ref.view(),
                q_snaps: q_st_ref.view(),
                k_snaps: k_st_ref.view(),
                v_snaps: v_st_ref.view(),
            },
        )
        .expect("conv snap");
        ops::gdp_recurrence_snap(
            backend.as_ref(),
            GdpRecSnapArgs {
                rows,
                n_heads,
                qk_dim,
                v_dim,
                num_householder: num_hh,
                save_snaps: 0,
                eps: 1e-6,
                q_scale: (qk_dim as f32).powf(-0.5),
            },
            &GdpRecurrenceViews {
                q: q_ref.view(),
                k: k_ref.view(),
                v: v_ref.view(),
                decay_in: dec.view(),
                beta_in: beta.view(),
                a_log: a_log_d.view(),
                dt_bias: dt_bias_d.view(),
                state: r_st_ref.view(),
                out: o_ref.view(),
            },
            r_st_ref.view(),
        )
        .expect("rec snap");

        ops::gdp_conv1d_silu_qkv_prefill(
            backend.as_ref(),
            conv_args,
            &GdpConvQkvPrefillViews {
                q_src: q_src.view(),
                k_src: k_src.view(),
                v_src: v_src.view(),
                q_w: qw_d.view(),
                k_w: kw_d.view(),
                v_w: vw_d.view(),
                q_state: q_st_pf.view(),
                k_state: k_st_pf.view(),
                v_state: v_st_pf.view(),
                q_dst: q_pf.view(),
                k_dst: k_pf.view(),
                v_dst: v_pf.view(),
            },
        )
        .expect("conv prefill");

        assert!(
            max_abs_diff(
                &read_f32(&backend, &q_pf, (rows * q_ch) as usize),
                &read_f32(&backend, &q_ref, (rows * q_ch) as usize),
            ) < 1e-6,
            "gdp_conv1d_silu_qkv_prefill Q output mismatch"
        );
        assert!(
            max_abs_diff(
                &read_f32(&backend, &q_st_pf, (lags * q_ch) as usize),
                &read_f32(&backend, &q_st_ref, (lags * q_ch) as usize),
            ) == 0.0,
            "gdp_conv1d_qkv_state_update Q state mismatch"
        );

        ops::gdp_prefill_prep(
            backend.as_ref(),
            GdpPrefillPrepArgs {
                rows,
                n_heads,
                eps: 1e-6,
                q_scale: (qk_dim as f32).powf(-0.5),
            },
            &GdpPrefillPrepViews {
                q: q_pf.view(),
                k: k_pf.view(),
                decay_in: dec.view(),
                beta_in: beta.view(),
                a_log: a_log_d.view(),
                dt_bias: dt_bias_d.view(),
                gram_out: gram.view(),
            },
        )
        .expect("gdp prep");
        ops::gdp_prefill_scan(
            backend.as_ref(),
            GdpPrefillScanArgs {
                rows,
                n_heads,
                v_dim,
            },
            &GdpPrefillScanViews {
                q: q_pf.view(),
                k: k_pf.view(),
                v: v_pf.view(),
                gram: gram.view(),
                state: r_st_pf.view(),
                out: o_pf.view(),
            },
        )
        .expect("gdp scan");

        let sm = [BatchSessMeta {
            row_start: 0,
            row_len: rows,
            pos0: 0,
            kv_cap: rows,
        }];
        let sm_bytes: Vec<u8> = sm
            .iter()
            .flat_map(|m| {
                [
                    m.row_start.to_le_bytes(),
                    m.row_len.to_le_bytes(),
                    m.pos0.to_le_bytes(),
                    m.kv_cap.to_le_bytes(),
                ]
                .concat()
            })
            .collect();
        let sm_d = upload_u8(&backend, &sm_bytes);
        let st_ptrs = shiso_core::alloc(&backend, 8).expect("stp");
        pack.pack_pointers(st_ptrs.view(), &[r_st_bat.view()])
            .expect("pack st");
        ops::gdp_prefill_scan_batch(
            backend.as_ref(),
            GdpPrefillScanBatchArgs {
                n_sessions: 1,
                n_heads,
                v_dim,
            },
            &GdpPrefillScanBatchViews {
                sess_meta: sm_d.view(),
                q: q_pf.view(),
                k: k_pf.view(),
                v: v_pf.view(),
                gram: gram.view(),
                state_ptrs: st_ptrs.view(),
                out: o_bat.view(),
            },
        )
        .expect("gdp scan batch");

        let d_out = max_abs_diff(
            &read_f32(&backend, &o_pf, (rows * v_out) as usize),
            &read_f32(&backend, &o_ref, (rows * v_out) as usize),
        );
        let d_st = max_abs_diff(
            &read_f32(&backend, &r_st_pf, st_elems),
            &read_f32(&backend, &r_st_ref, st_elems),
        );
        let d_bat = max_abs_diff(
            &read_f32(&backend, &o_bat, (rows * v_out) as usize),
            &read_f32(&backend, &o_pf, (rows * v_out) as usize),
        );
        assert!(d_out < 5e-5, "gdp_prefill_scan output diff {d_out}");
        assert!(d_st < 5e-5, "gdp_prefill_scan state diff {d_st}");
        assert!(d_bat == 0.0, "gdp_prefill_scan_batch diff {d_bat}");
    }

    // 5. Tensor-Core tiled exact E4M3 DSA indexer scoring vs scalar `idx_scores`.
    {
        let rows = 32u32;
        let pos0 = 48u32;
        let total_k = pos0 + rows;
        let n_heads = 8u32;
        let head_dim = 128u32;
        let k_raw = upload_f32(
            &backend,
            &deterministic_vec((total_k * head_dim) as usize, 1050, 0.3),
        );
        let nw = upload_u16(&backend, &vec![bf16_from_f32(1.0); head_dim as usize]);
        let nb = upload_u16(&backend, &vec![bf16_from_f32(0.0); head_dim as usize]);
        let k_cache = shiso_core::alloc(&backend, u64::from(total_k) * 132).expect("kc");
        ops::idx_k_cache_write(
            backend.as_ref(),
            IdxKCacheArgs {
                rows: total_k,
                head_dim,
                pos0: 0,
                kv_cap: total_k,
                eps: 1e-6,
                amax_floor: 1e-10,
            },
            k_raw.view(),
            nw.view(),
            nb.view(),
            k_cache.view(),
        )
        .expect("idx k write");

        let q_raw = upload_f32(
            &backend,
            &deterministic_vec((rows * n_heads * head_dim) as usize, 1051, 0.3),
        );
        let w_raw = upload_f32(
            &backend,
            &deterministic_vec((rows * n_heads) as usize, 1052, 0.5),
        );
        let q_fp8 = shiso_core::alloc(&backend, u64::from(rows * n_heads * head_dim)).expect("qf");
        let w_sc = shiso_core::alloc(&backend, u64::from(rows * n_heads) * 4).expect("ws");
        ops::idx_q_quant(
            backend.as_ref(),
            IdxQQuantArgs {
                rows,
                n_heads,
                head_dim,
                weights_scale: (head_dim as f32).powf(-0.5) * (n_heads as f32).powf(-0.5),
                amax_floor: 1e-10,
            },
            q_raw.view(),
            w_raw.view(),
            q_fp8.view(),
            w_sc.view(),
        )
        .expect("idx q quant");

        let sc_ref = shiso_core::alloc(&backend, u64::from(rows * total_k) * 4).expect("scr");
        let sc_tc = shiso_core::alloc(&backend, u64::from(rows * total_k) * 4).expect("sct");
        backend.fill_zero(sc_ref.view()).expect("z1");
        backend.fill_zero(sc_tc.view()).expect("z2");
        let args = IdxScoresArgs {
            rows,
            n_heads,
            head_dim,
            pos0,
            score_stride: total_k,
        };
        ops::idx_scores(
            backend.as_ref(),
            args,
            q_fp8.view(),
            w_sc.view(),
            k_cache.view(),
            sc_ref.view(),
        )
        .expect("idx ref");
        ops::idx_scores_tc(
            backend.as_ref(),
            args,
            q_fp8.view(),
            w_sc.view(),
            k_cache.view(),
            sc_tc.view(),
        )
        .expect("idx tc");

        let want = read_f32(&backend, &sc_ref, (rows * total_k) as usize);
        let got = read_f32(&backend, &sc_tc, (rows * total_k) as usize);
        let diff = max_abs_diff(&got, &want);
        assert!(
            diff < 1e-4,
            "idx_scores_tc diverged from scalar idx_scores (diff={diff})"
        );
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn batched_prefill_model_matches_solo_prefill() {
    use shiso_core::model::PromptRun;
    use shiso_core::{DecodeStep, Model, Speculating, TokenId};
    use shiso_models::nemochonk::NemoChonkModel;

    let Some(gpu) = open_gpu() else { return };
    let backend = Arc::clone(gpu.device());

    let dir = std::env::temp_dir().join(format!(
        "shiso_nemochonk_batched_prefill_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");

    // Realistic head dimensions so every Section 10 prefill kernel executes
    // (MQA 16x256, GDP qk=128/v=64/hh=3, MoE ld=768, topk=32).
    let dim = 256usize;
    let hidden_dim = 512usize;
    let vocab = 128usize;
    let n_streams = 3usize;
    let gdp_heads = 2usize;
    let gdp_qk = 128usize;
    let gdp_v = 64usize;
    let gdp_hh = 3usize;
    let conv_k = 4usize;
    let n_heads = 16usize;
    let n_kv_heads = 1usize;
    let head_dim = 256usize;
    let idx_h = 4usize;
    let idx_d = 128usize;
    let idx_topk = 32usize;
    let ne = 8usize;
    let top_k = 2usize;
    let ld = 128usize;
    let eh = 128usize;

    let params_json = format!(
        r#"{{
            "dim": {dim},
            "n_layers": 5,
            "head_dim": {head_dim},
            "hidden_dim": {hidden_dim},
            "n_heads": {n_heads},
            "n_kv_heads": {n_kv_heads},
            "norm_eps": 1e-5,
            "vocab_size": {vocab},
            "tied_embeddings": false,
            "max_position_embeddings": 256,
            "nope": "nope",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "unemb_logits_in_fp32": true,
            "hybrid_layer_pattern": "M-M*E",
            "gdp": {{
                "n_qk_heads": {gdp_heads},
                "n_v_heads": {gdp_heads},
                "qk_head_dim": {gdp_qk},
                "v_head_dim": {gdp_v},
                "conv_kernel_size": {conv_k},
                "output_gate": "mamba2",
                "decay": {{ "activation": "softplus", "lower_bound": null }},
                "num_householder": {gdp_hh}
            }},
            "dsa": {{
                "topk": {idx_topk},
                "n_heads": {idx_h},
                "head_dim": {idx_d},
                "rope_head_dim": 0,
                "ssmax_scaling": false,
                "norm_eps": 1e-6,
                "sharing": "off,off,off,full,off",
                "fp8_indexer": true,
                "fp8_kv_cache": true
            }},
            "moe": {{
                "num_experts": {ne},
                "num_experts_per_tok": {top_k},
                "routed_scale": 3.16,
                "expert_hidden_dim": {eh},
                "num_shared_experts": 1,
                "expert_latent_dim": {ld},
                "expert_latent_rms_norm": true,
                "shortcut_moe_pos1": true,
                "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": true,
                "router_bias_space": "score"
            }},
            "residual": {{
                "residual_discount": null,
                "wide_residual": {{
                    "num_residuals": {n_streams},
                    "wide_embedding": false,
                    "retention": {{ "max_forget": 0.1 }}
                }}
            }},
            "mtp": {{
                "n_layers": 1,
                "depth": 3,
                "is_moe": true,
                "shortcut_moe": true,
                "norm_strategy": "megatron",
                "target_activation_layers": "-1",
                "nope": "nope",
                "dsa": {{
                    "topk": {idx_topk},
                    "n_heads": {idx_h},
                    "head_dim": {idx_d},
                    "rope_head_dim": 0,
                    "ssmax_scaling": false,
                    "norm_eps": 1e-6,
                    "sharing": "full",
                    "fp8_indexer": true,
                    "fp8_kv_cache": false
                }}
            }}
        }}"#
    );
    std::fs::write(dir.join("params.json"), params_json).expect("write params");

    struct Tb {
        seed: u64,
        entries: Vec<(String, String, Vec<usize>, Vec<u8>)>,
    }
    impl Tb {
        fn new() -> Self {
            Self {
                seed: 0x3311_2299_8877_6655,
                entries: Vec::new(),
            }
        }
        fn next_u32(&mut self) -> u32 {
            self.seed = self
                .seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.seed >> 32) as u32
        }
        fn add_bf16(&mut self, name: impl Into<String>, shape: Vec<usize>, scale: f32) {
            let n: usize = shape.iter().product();
            let mut bytes = Vec::with_capacity(n * 2);
            for _ in 0..n {
                let u = (self.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0;
                bytes.extend_from_slice(&bf16_from_f32(u * scale).to_le_bytes());
            }
            self.entries
                .push((name.into(), "BF16".to_owned(), shape, bytes));
        }
        fn add_bf16_ones(&mut self, name: impl Into<String>, shape: Vec<usize>) {
            let n: usize = shape.iter().product();
            let one = bf16_from_f32(1.0).to_le_bytes();
            let mut bytes = Vec::with_capacity(n * 2);
            for _ in 0..n {
                bytes.extend_from_slice(&one);
            }
            self.entries
                .push((name.into(), "BF16".to_owned(), shape, bytes));
        }
        fn add_u8(&mut self, name: impl Into<String>, shape: Vec<usize>, lo: u8, span: u8) {
            let n: usize = shape.iter().product();
            let mut bytes = Vec::with_capacity(n);
            for _ in 0..n {
                let v = if span == 255 {
                    (self.next_u32() & 0xFF) as u8
                } else {
                    lo.wrapping_add((self.next_u32() % u32::from(span)) as u8)
                };
                bytes.push(v);
            }
            self.entries
                .push((name.into(), "U8".to_owned(), shape, bytes));
        }
        fn add_conn(&mut self, p: &str, ns: usize) {
            self.add_bf16(format!("{p}.reader.read_logit"), vec![ns], 0.2);
            self.add_bf16(format!("{p}.writer.write_logit"), vec![ns], 0.2);
            self.add_bf16(
                format!("{p}.writer.discount.retention_logit"),
                vec![ns],
                0.2,
            );
        }
        fn write_safetensors(self, path: &std::path::Path) {
            let mut header = serde_json::Map::new();
            let mut payload = Vec::new();
            for (name, dtype, shape, bytes) in self.entries {
                let start = payload.len();
                payload.extend_from_slice(&bytes);
                let end = payload.len();
                header.insert(
                    name,
                    serde_json::json!({
                        "dtype": dtype,
                        "shape": shape,
                        "data_offsets": [start, end],
                    }),
                );
            }
            let header_bytes = serde_json::to_vec(&header).expect("hdr");
            let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
            out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
            out.extend_from_slice(&header_bytes);
            out.extend_from_slice(&payload);
            std::fs::write(path, out).expect("write st");
        }
    }

    let mut tb = Tb::new();
    tb.add_bf16("tok_embeddings.weight", vec![vocab, dim], 0.3);
    tb.add_bf16("wide_residual_readout.read_logit", vec![n_streams], 0.2);
    tb.add_bf16_ones("norm.weight", vec![dim]);
    tb.add_bf16("output.weight", vec![vocab, dim], 0.25);

    let add_gdp = |tb: &mut Tb, p: &str| {
        let qd = gdp_heads * gdp_qk;
        let kd = qd * gdp_hh;
        let vo = gdp_heads * gdp_v;
        let vd = vo * gdp_hh;
        tb.add_bf16_ones(format!("{p}.attention_norm.weight"), vec![dim]);
        tb.add_bf16(format!("{p}.attention.wq.weight"), vec![qd, dim], 0.08);
        tb.add_bf16(format!("{p}.attention.wk.weight"), vec![kd, dim], 0.08);
        tb.add_bf16(format!("{p}.attention.wv.weight"), vec![vd, dim], 0.08);
        tb.add_bf16(format!("{p}.attention.wo_gate.weight"), vec![vo, dim], 0.08);
        tb.add_bf16(
            format!("{p}.attention.w_decay.weight"),
            vec![gdp_heads, dim],
            0.08,
        );
        tb.add_bf16(
            format!("{p}.attention.w_beta.weight"),
            vec![gdp_heads * gdp_hh, dim],
            0.08,
        );
        tb.add_bf16(
            format!("{p}.attention.q_conv1d.weight"),
            vec![qd, conv_k],
            0.2,
        );
        tb.add_bf16(
            format!("{p}.attention.k_conv1d.weight"),
            vec![kd, conv_k],
            0.2,
        );
        tb.add_bf16(
            format!("{p}.attention.v_conv1d.weight"),
            vec![vd, conv_k],
            0.2,
        );
        tb.add_bf16(format!("{p}.attention.decay.A_log"), vec![gdp_heads], 0.3);
        tb.add_bf16(format!("{p}.attention.decay.dt_bias"), vec![gdp_heads], 0.3);
        tb.add_bf16_ones(format!("{p}.attention.o_norm.weight"), vec![vo]);
        tb.add_bf16(format!("{p}.attention.wo.weight"), vec![dim, vo], 0.08);
    };
    let add_mqa = |tb: &mut Tb, p: &str| {
        let qd = n_heads * head_dim;
        let kvd = n_kv_heads * head_dim;
        tb.add_bf16_ones(format!("{p}.attention_norm.weight"), vec![dim]);
        tb.add_bf16(format!("{p}.attention.wq.weight"), vec![qd, dim], 0.06);
        tb.add_bf16(format!("{p}.attention.wk.weight"), vec![kvd, dim], 0.06);
        tb.add_bf16(format!("{p}.attention.wv.weight"), vec![kvd, dim], 0.06);
        tb.add_bf16(format!("{p}.attention.wo.weight"), vec![dim, qd], 0.06);
        tb.add_bf16_ones(
            format!("{p}.attention.indexer.q_input_norm.weight"),
            vec![dim],
        );
        tb.add_bf16(
            format!("{p}.attention.indexer.q_input_norm.bias"),
            vec![dim],
            0.05,
        );
        tb.add_bf16(
            format!("{p}.attention.indexer.wq_b.weight"),
            vec![idx_h * idx_d, dim],
            0.08,
        );
        tb.add_bf16(
            format!("{p}.attention.indexer.wk.weight"),
            vec![idx_d, dim],
            0.08,
        );
        tb.add_bf16_ones(format!("{p}.attention.indexer.k_norm.weight"), vec![idx_d]);
        tb.add_bf16(
            format!("{p}.attention.indexer.k_norm.bias"),
            vec![idx_d],
            0.05,
        );
        tb.add_bf16(
            format!("{p}.attention.indexer.weights_proj.weight"),
            vec![idx_h, dim],
            0.08,
        );
    };
    let add_moe = |tb: &mut Tb, p: &str, wide: bool| {
        if wide {
            tb.add_conn(&format!("{p}.ffn_connection"), n_streams);
            tb.add_bf16(
                format!("{p}.shortcut_moe_reader.read_logit"),
                vec![n_streams],
                0.2,
            );
        }
        tb.add_bf16_ones(format!("{p}.ffn_norm.weight"), vec![dim]);
        tb.add_bf16_ones(format!("{p}.shortcut_moe_pre_norm.weight"), vec![dim]);
        tb.add_bf16(format!("{p}.gate.weight"), vec![ne, dim], 0.08);
        // Use well-separated router biases so 1e-5 cuBLAS tile-order rounding
        // between N=52 and N=148 does not flip a random synthetic top-2 tie.
        {
            let mut b = Vec::with_capacity(ne * 4);
            for e in 0..ne {
                b.extend_from_slice(&((e as f32) * 0.25).to_le_bytes());
            }
            tb.entries
                .push((format!("{p}.router_biases"), "F32".to_owned(), vec![ne], b));
        }
        tb.add_bf16(
            format!("{p}.routed_expert_down_proj.weight"),
            vec![ld, dim],
            0.08,
        );
        tb.add_bf16_ones(format!("{p}.routed_expert_norm.weight"), vec![ld]);
        tb.add_bf16(
            format!("{p}.routed_expert_up_proj.weight"),
            vec![dim, ld],
            0.08,
        );
        tb.add_bf16(format!("{p}.shared_experts.w1.weight"), vec![eh, dim], 0.08);
        tb.add_bf16(format!("{p}.shared_experts.w2.weight"), vec![dim, eh], 0.08);
        for e in 0..ne {
            tb.add_u8(
                format!("{p}.experts.{e}.w1.weight"),
                vec![eh, ld / 2],
                0,
                255,
            );
            tb.add_u8(
                format!("{p}.experts.{e}.w1.weight_scale"),
                vec![eh, ld / 32],
                122,
                5,
            );
            tb.add_u8(
                format!("{p}.experts.{e}.w2.weight"),
                vec![ld, eh / 2],
                0,
                255,
            );
            tb.add_u8(
                format!("{p}.experts.{e}.w2.weight_scale"),
                vec![ld, eh / 32],
                122,
                5,
            );
        }
    };

    tb.add_conn("layers.0.attention_connection", n_streams);
    add_gdp(&mut tb, "layers.0");
    tb.add_conn("layers.1.ffn_connection", n_streams);
    tb.add_bf16_ones("layers.1.ffn_norm.weight", vec![dim]);
    tb.add_bf16("layers.1.ffn.ffn.w1.weight", vec![hidden_dim, dim], 0.08);
    tb.add_bf16("layers.1.ffn.ffn.w2.weight", vec![dim, hidden_dim], 0.08);
    tb.add_conn("layers.2.attention_connection", n_streams);
    add_gdp(&mut tb, "layers.2");
    tb.add_conn("layers.3.attention_connection", n_streams);
    add_mqa(&mut tb, "layers.3");
    add_moe(&mut tb, "layers.4", true);

    tb.add_bf16_ones("mtp_norm_e.weight", vec![dim]);
    tb.add_bf16_ones("mtp_norm_h.weight", vec![dim]);
    tb.add_bf16("mtp_linear.weight", vec![dim, 2 * dim], 0.08);
    tb.add_bf16_ones("mtp_norm.weight", vec![dim]);
    add_mqa(&mut tb, "mtp_layers.0");
    add_moe(&mut tb, "mtp_layers.0", false);
    tb.write_safetensors(&dir.join("consolidated.safetensors"));

    let prompt_sets: [(&str, [Vec<TokenId>; 4], f32); 2] = [
        (
            "all_above_v8_threshold",
            [
                (0..40u32)
                    .map(|i| TokenId::new((i * 7 + 3) % vocab as u32))
                    .collect(),
                (0..56u32)
                    .map(|i| TokenId::new((i * 11 + 5) % vocab as u32))
                    .collect(),
                (0..72u32)
                    .map(|i| TokenId::new((i * 13 + 9) % vocab as u32))
                    .collect(),
                (0..60u32)
                    .map(|i| TokenId::new((i * 17 + 1) % vocab as u32))
                    .collect(),
            ],
            2e-2,
        ),
        (
            "mixed_short_tail_across_v8_boundary",
            [
                (0..24u32)
                    .map(|i| TokenId::new((i * 7 + 3) % vocab as u32))
                    .collect(),
                (0..44u32)
                    .map(|i| TokenId::new((i * 11 + 5) % vocab as u32))
                    .collect(),
                (0..68u32)
                    .map(|i| TokenId::new((i * 13 + 9) % vocab as u32))
                    .collect(),
                (0..52u32)
                    .map(|i| TokenId::new((i * 17 + 1) % vocab as u32))
                    .collect(),
            ],
            5e-2,
        ),
    ];

    let read_row = |backend: &Arc<dyn Backend>, logits: &shiso_core::Logits<'_>, row: u32| {
        let mut bytes = vec![0u8; vocab * 4];
        backend
            .copy_d2h(logits.row(row).expect("row"), &mut bytes)
            .expect("d2h");
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().expect("4b")))
            .collect::<Vec<f32>>()
    };
    let read_picks = |backend: &Arc<dyn Backend>, logits: &shiso_core::Logits<'_>, n: usize| {
        let mut bytes = vec![0u8; n * 4];
        backend
            .copy_d2h(
                logits
                    .picks()
                    .expect("picks")
                    .slice(0, (n * 4) as u64)
                    .expect("ps"),
                &mut bytes,
            )
            .expect("d2h picks");
        bytes
            .chunks_exact(4)
            .map(|c| TokenId::new(i32::from_le_bytes(c.try_into().expect("4b")) as u32))
            .collect::<Vec<_>>()
    };

    for (case_name, prompts, tol) in &prompt_sets {
        for spec_k in [0u32, 3u32] {
            let mut ref_model =
                NemoChonkModel::load_with_options(Arc::clone(&backend), &dir, 256, spec_k)
                    .expect("load ref");
            let mut bat_model =
                NemoChonkModel::load_with_options(Arc::clone(&backend), &dir, 256, spec_k)
                    .expect("load bat");
            assert!(bat_model.supports_batched_gen_prefill());

            let mut ref_s = Vec::new();
            let mut bat_s = Vec::new();
            let mut ref_logits = Vec::new();
            let mut ref_picks = Vec::new();
            for p in prompts {
                let rs = ref_model.open_session().expect("rs");
                let bs = bat_model.open_session().expect("bs");
                // Split each solo prompt across a chunk boundary (first 20 tokens, then remainder).
                ref_model.prefill_chunk(rs, &p[..20]).expect("ref chunk");
                let l = ref_model.prefill_last(rs, &p[20..]).expect("ref last");
                ref_logits.push(read_row(&backend, &l, 0));
                ref_picks.push(read_picks(&backend, &l, 1)[0]);
                ref_s.push(rs);
                bat_s.push(bs);
            }

            // Batched chunk + batched last across all 4 sessions (mixed lengths, crossing topk=32!).
            let chunk_runs: Vec<PromptRun<'_>> = (0..4)
                .map(|i| PromptRun {
                    session: bat_s[i],
                    tokens: &prompts[i][..20],
                })
                .collect();
            bat_model
                .prefill_chunk_many(&chunk_runs)
                .expect("prefill_chunk_many");
            let last_runs: Vec<PromptRun<'_>> = (0..4)
                .map(|i| PromptRun {
                    session: bat_s[i],
                    tokens: &prompts[i][20..],
                })
                .collect();
            let bat_l = bat_model
                .prefill_last_many(&last_runs)
                .expect("prefill_last_many");
            let bat_picks = read_picks(&backend, &bat_l, 4);
            for i in 0..4 {
                let got = read_row(&backend, &bat_l, i as u32);
                let diff = max_abs_diff(&got, &ref_logits[i]);
                let (mut dot, mut ng, mut nw) = (0.0_f64, 0.0_f64, 0.0_f64);
                for (&g, &w) in got.iter().zip(&ref_logits[i]) {
                    assert!(g.is_finite());
                    dot += f64::from(g) * f64::from(w);
                    ng += f64::from(g) * f64::from(g);
                    nw += f64::from(w) * f64::from(w);
                }
                let cos = dot / (ng.sqrt() * nw.sqrt());
                assert!(
                    cos > 0.998 && diff < (*tol).max(0.35),
                    "prefill_last_many ({case_name}, spec_k={spec_k}) sess={i} logits diverged (cos={cos:.6}, diff={diff})"
                );
                assert_eq!(
                    bat_picks[i], ref_picks[i],
                    "prefill_last_many ({case_name}, spec_k={spec_k}) sess={i} greedy pick mismatch"
                );
            }

            // Verify subsequent decode / speculate_batch matches solo sessions (no cross-session leak!).
            if spec_k == 0 {
                let steps: Vec<DecodeStep> = (0..4)
                    .map(|i| DecodeStep {
                        session: bat_s[i],
                        token: bat_picks[i],
                    })
                    .collect();
                let dl = bat_model.decode_batch(&steps).expect("bat decode");
                for i in 0..4 {
                    let rl = ref_model
                        .decode_batch(&[DecodeStep {
                            session: ref_s[i],
                            token: ref_picks[i],
                        }])
                        .expect("ref decode");
                    let got_d = read_row(&backend, &dl, i as u32);
                    let want_d = read_row(&backend, &rl, 0);
                    let d = max_abs_diff(&got_d, &want_d);
                    let (mut dot, mut ng, mut nw) = (0.0_f64, 0.0_f64, 0.0_f64);
                    for (&g, &w) in got_d.iter().zip(&want_d) {
                        dot += f64::from(g) * f64::from(w);
                        ng += f64::from(g) * f64::from(g);
                        nw += f64::from(w) * f64::from(w);
                    }
                    let cos_d = dot / (ng.sqrt() * nw.sqrt());
                    assert!(
                        cos_d > 0.998 && d < (*tol).max(0.35),
                        "post-batched-prefill decode ({case_name}) sess={i} diverged (cos={cos_d:.6}, diff={d})"
                    );
                }
            } else {
                let pairs: Vec<(shiso_core::SessionId, TokenId)> =
                    (0..4).map(|i| (bat_s[i], bat_picks[i])).collect();
                let bspec = bat_model.speculate_batch(&pairs).expect("bat spec");
                for i in 0..4 {
                    let rspec = ref_model
                        .speculate(ref_s[i], ref_picks[i])
                        .expect("ref spec");
                    assert_eq!(
                        bspec[i].produced, rspec.produced,
                        "post-batched-prefill speculate ({case_name}) sess={i} diverged"
                    );
                }
            }

            ref_model.teardown().expect("td ref");
            bat_model.teardown().expect("td bat");
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Real-checkpoint CUDA smoke test covering 1M-context loading, embedded MTP
/// depth-3 greedy parity against `spec_k = 0`, optional provenance sidecar
/// validation, and native vision-tower + `MediaModel::prefill_media` execution.
///
/// Run with:
/// `SHISO_CUDA_COMPILE=1 SHISO_CUDA_IMPL=nvidia SHISO_CUDA_ARCH=compute_121a SHISO_TEST_MODEL_NEMOCHONK=<dir> cargo test --release --locked -p shiso-cuda --test nemochonk_kernels real_checkpoint_cuda_text_mtp_and_vision_smoke -- --ignored --nocapture`
#[test]
#[ignore = "requires a CUDA device and SHISO_TEST_MODEL_NEMOCHONK"]
#[expect(
    clippy::print_stderr,
    reason = "real-checkpoint GPU test reports skip reason and diagnostic metrics on stderr"
)]
fn real_checkpoint_cuda_text_mtp_and_vision_smoke() {
    use std::path::PathBuf;

    use shiso_core::{
        DecodeStep, MediaModel, Model, PadTokens, Speculating, TokenId, VisionPrefill,
    };
    use shiso_models::nemochonk::{NemoChonkConfig, NemoChonkModel, NemoChonkVisionTower};
    use shiso_vision::{VisionTower, pack_rgb};

    let Ok(dir_str) = std::env::var("SHISO_TEST_MODEL_NEMOCHONK") else {
        eprintln!(
            "skipping real_checkpoint_cuda_text_mtp_and_vision_smoke: SHISO_TEST_MODEL_NEMOCHONK unset"
        );
        return;
    };
    let dir = PathBuf::from(&dir_str);
    if !dir.join("params.json").is_file() {
        eprintln!(
            "skipping real_checkpoint_cuda_text_mtp_and_vision_smoke: params.json missing in {dir_str}"
        );
        return;
    }
    let Some(gpu) = open_gpu() else { return };
    let backend = Arc::clone(gpu.device());

    let cfg = NemoChonkConfig::from_dir(&dir).expect("parse real params.json");
    let has_vision = cfg.vision.is_some();

    let mut model = NemoChonkModel::load_with_options(Arc::clone(&backend), &dir, 1_048_576, 3)
        .expect("load real NemoChonk checkpoint with 1M ctx and spec_k=3");
    assert_eq!(model.info().context_capacity, 1_048_576);
    assert!(model.spec_mut().is_some());

    let read_pick = |backend: &Arc<dyn Backend>, logits: shiso_core::Logits<'_>| -> TokenId {
        let mut pb = [0u8; 4];
        backend
            .copy_d2h(logits.picks().expect("picks"), &mut pb)
            .expect("d2h pick");
        let id = i32::from_le_bytes(pb);
        assert!(id >= 0 && (id as u32) < cfg.vocab_size, "invalid pick {id}");
        TokenId::new(id as u32)
    };

    // Tekken v15 minimal prompt: <s> [INST] "Hi" [/INST]
    let prompt: Vec<TokenId> = [1u32, 3, 21164, 4].into_iter().map(TokenId::new).collect();

    // 1. Greedy decode via embedded MTP depth-3 `speculate`.
    let s_spec = model.open_session().expect("open s_spec");
    let first_spec = {
        let logits = model
            .prefill_last(s_spec, &prompt)
            .expect("prefill_last s_spec");
        read_pick(&backend, logits)
    };
    let mut spec_tokens = vec![first_spec];
    let mut cur = first_spec;
    while spec_tokens.len() < 12 {
        let out = model.speculate(s_spec, cur).expect("speculate");
        assert_eq!(out.drafted, 3);
        assert!(!out.produced.is_empty());
        for &tok in &out.produced {
            assert!(tok.get() < cfg.vocab_size);
            spec_tokens.push(tok);
            cur = tok;
            if spec_tokens.len() >= 12 {
                break;
            }
        }
    }
    model.close_session(s_spec).expect("close s_spec");

    // 2. Greedy decode step-by-step via `decode_batch` on the same loaded model.
    let s_base = model.open_session().expect("open s_base");
    let first_base = {
        let logits = model
            .prefill_last(s_base, &prompt)
            .expect("prefill_last s_base");
        read_pick(&backend, logits)
    };
    let mut base_tokens = vec![first_base];
    let mut tok = first_base;
    while base_tokens.len() < 12 {
        let logits = model
            .decode_batch(&[DecodeStep {
                session: s_base,
                token: tok,
            }])
            .expect("decode_batch");
        tok = read_pick(&backend, logits);
        base_tokens.push(tok);
    }
    model.close_session(s_base).expect("close s_base");
    assert_eq!(
        spec_tokens, base_tokens,
        "MTP spec_k=3 greedy sequence must match non-speculative decode_batch bit-for-bit"
    );
    eprintln!("real checkpoint greedy tokens (12, spec_k=3 == base): {spec_tokens:?}");

    // Compare the accelerated pure-temperature path with drawing from the
    // full, unfiltered logits. Include different keys and temperatures in
    // the same batch, a suppressed likely token, and a graph replay.
    use shiso_core::model::{BlockStep, DraftHint, KeptDrafts, SamplingParams};
    let suppressed = [base_tokens[1]];
    model.suppress_tokens(&suppressed).expect("suppress");
    for count in [1usize, 4] {
        let mut full = Vec::new();
        let mut compact = Vec::new();
        for i in 0..count {
            let hint = DraftHint {
                key: 0xf123_4567_89ab_cdef + i as u64,
                sampling: SamplingParams {
                    temperature: [1.0, 0.5, 0.8, 1.25][i],
                    ..SamplingParams::neutral()
                },
            };
            for steps in [&mut full, &mut compact] {
                let session = model.open_session().expect("open sampling session");
                let first = read_pick(&backend, model.prefill_last(session, &prompt).expect("prefill"));
                steps.push(BlockStep { session, first, hint, proposal: &[] });
            }
        }
        let mut positions = vec![prompt.len() as u32 + 1; count];
        let mut saw_subset = false;
        for _ in 0..4 {
            let mut reference = model.verify_blocks(&full).expect("verify").expect("full rows");
            let mut kept = Vec::new();
            for (i, step) in full.iter().enumerate() {
                kept.push(KeptDrafts { session: step.session, accepted: i as u32 });
            }
            model.settle_blocks(&kept).expect("settle full");
            let mut actual = model.verify_keyed_blocks(&compact, &positions)
                .expect("verify keyed").expect("keyed blocks");
            for i in 0..count {
                assert_eq!(reference[i].drafts, actual[i].drafts);
                let hint = full[i].hint;
                for r in 0..=reference[i].drafts.len() {
                    let position = positions[i] + r as u32;
                    let row = reference[i].row_mut(r);
                    shiso_engine::suppress(row, &suppressed);
                    let expected = shiso_engine::keyed_sample(row, &hint.sampling, hint.key, position);
                    let got = if let Some(top) = actual[i].tops.get(r) {
                        saw_subset = true;
                        let ids: Vec<_> = top.ids.iter().map(|id| id.get()).collect();
                        assert!(ids.windows(2).all(|w| w[0] < w[1]));
                        for (&id, &value) in ids.iter().zip(&top.values) {
                            assert_eq!(value.to_bits(), row[id as usize].to_bits());
                        }
                        shiso_engine::keyed_sample_ids(&top.values, &ids, &hint.sampling, hint.key, position)
                    } else {
                        let row = actual[i].row_mut(r);
                        shiso_engine::suppress(row, &suppressed);
                        shiso_engine::keyed_sample(row, &hint.sampling, hint.key, position)
                    };
                    assert_eq!(got, expected, "keyed draw session {i}, position {position}");
                    if r == i {
                        full[i].first = got;
                        compact[i].first = got;
                    }
                }
                positions[i] += 1 + kept[i].accepted;
                kept[i].session = compact[i].session;
            }
            model.settle_blocks(&kept).expect("settle compact");
        }
        assert!(saw_subset, "must exercise compact draws at C={count}");
        for step in full.iter().chain(&compact) {
            model.close_session(step.session).expect("close");
        }
    }
    model.suppress_tokens(&[]).expect("clear suppression");

    // 3. Native vision tower + multimodal prefill if checkpoint declares vision_encoder.
    if has_vision {
        let tower = NemoChonkVisionTower::load_from_dir(&backend, &dir).expect("load vision tower");
        let w = 224u32;
        let h = 224u32;
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 3) as usize;
                if (64..160).contains(&x) && (64..160).contains(&y) {
                    rgb[idx] = 240;
                    rgb[idx + 1] = 20;
                    rgb[idx + 2] = 20;
                } else {
                    rgb[idx] = 20;
                    rgb[idx + 1] = 60;
                    rgb[idx + 2] = 230;
                }
            }
        }
        let item = pack_rgb(&rgb, w, h, tower.preprocess()).expect("pack_rgb 224x224");
        let encoded = tower.encode(&backend, &[item]).expect("vision encode");
        assert_eq!(encoded.pad_total(), 64);
        let dim = tower.out_hidden();
        let mut sample_bytes = vec![0u8; (dim * 4) as usize];
        backend
            .copy_d2h(
                encoded
                    .rows
                    .view()
                    .slice(0, u64::from(dim) * 4)
                    .expect("row0"),
                &mut sample_bytes,
            )
            .expect("d2h vision row 0");
        for chunk in sample_bytes.chunks_exact(4) {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            assert!(v.is_finite(), "non-finite vision embedding value {v}");
        }

        // 224x224 -> 16x16 patches -> 8x8 merged grid: 8 rows of (8 [IMG] + 1 [IMG_BREAK]) - last break + [IMG_END]
        let mut mm_toks: Vec<TokenId> = vec![TokenId::new(1), TokenId::new(3)];
        for r in 0..8 {
            for _ in 0..8 {
                mm_toks.push(TokenId::new(10));
            }
            if r < 7 {
                mm_toks.push(TokenId::new(12));
            }
        }
        mm_toks.push(TokenId::new(13));
        mm_toks.push(TokenId::new(4));

        let s_mm = model.open_session().expect("open s_mm");
        let pads = PadTokens::new(Some(TokenId::new(10)), None);
        let prefill = VisionPrefill::new(encoded.rows.view(), &encoded.grids, pads, dim)
            .expect("VisionPrefill");
        let mm_first = {
            let logits = model
                .prefill_media(s_mm, &mm_toks, &prefill)
                .expect("prefill_media");
            read_pick(&backend, logits)
        };
        let mm_spec = model
            .speculate(s_mm, mm_first)
            .expect("speculate after prefill_media");
        assert_eq!(mm_spec.drafted, 3);
        assert!(!mm_spec.produced.is_empty());
        model.close_session(s_mm).expect("close s_mm");
        eprintln!(
            "real checkpoint vision+MTP smoke ok: mm_first={mm_first:?}, mm_spec={:?}",
            mm_spec.produced
        );
    }

    model.teardown().expect("teardown");
}

/// GPU oracle test for `kernel_nemochonk_abliterate_project_f32`: verifies
/// unmasked projection, fused `y + extra` projection, and per-row masked
/// mixed-batch projection against an exact plain-Rust `f64` reference.
#[test]
#[ignore = "requires a CUDA device"]
fn abliterate_project_f32_matches_f64_oracle() {
    use shiso_core::{MemTag, alloc_tagged};
    use shiso_models::nemochonk::ops::{
        AbliterateProjectArgs, AbliterateProjectViews, abliterate_project_f32,
    };

    let Some(gpu) = open_gpu() else { return };
    let backend = Arc::clone(gpu.device());

    let f32s_to_bytes =
        |vals: &[f32]| -> Vec<u8> { vals.iter().copied().flat_map(f32::to_le_bytes).collect() };

    let rows = 5usize;
    let dim = 3072usize;
    let rank = 3usize;

    // Construct an exact orthonormal [dim, rank] basis via Gram-Schmidt in f64.
    let mut cols = vec![vec![0.0_f64; dim]; rank];
    for k in 0..rank {
        for (d, slot) in cols[k].iter_mut().enumerate() {
            *slot = (((d * (k + 3) + k * 17) as f64) * 0.013).sin();
        }
        for prev in 0..k {
            let dot: f64 = (0..dim).map(|d| cols[k][d] * cols[prev][d]).sum();
            for d in 0..dim {
                cols[k][d] -= dot * cols[prev][d];
            }
        }
        let norm: f64 = cols[k].iter().map(|v| v * v).sum::<f64>().sqrt();
        for v in &mut cols[k] {
            *v /= norm;
        }
    }
    let mut basis_f32 = vec![0.0_f32; dim * rank];
    for d in 0..dim {
        for k in 0..rank {
            basis_f32[d * rank + k] = cols[k][d] as f32;
        }
    }
    let strength_f32 = [1.15_f32, 0.85_f32, 1.30_f32];
    let y_init: Vec<f32> = (0..rows * dim)
        .map(|i| ((i as f32) * 0.017).sin() * 1.3)
        .collect();
    let extra_init: Vec<f32> = (0..rows * dim)
        .map(|i| ((i as f32) * 0.023 + 0.5).cos() * 0.9)
        .collect();
    let mask_u8: Vec<u8> = vec![1, 0, 1, 0, 1];

    let b_dev = alloc_tagged(&backend, MemTag::WeightsOther, (basis_f32.len() * 4) as u64)
        .expect("alloc basis");
    backend
        .copy_h2d(b_dev.view(), &f32s_to_bytes(&basis_f32))
        .expect("h2d basis");
    let s_dev = alloc_tagged(&backend, MemTag::WeightsOther, 16).expect("alloc s");
    backend
        .copy_h2d(
            s_dev.slice(0, 12).expect("s"),
            &f32s_to_bytes(&strength_f32),
        )
        .expect("h2d s");
    let y_dev =
        alloc_tagged(&backend, MemTag::Activations, (y_init.len() * 4) as u64).expect("alloc y");
    let e_dev = alloc_tagged(&backend, MemTag::Activations, (extra_init.len() * 4) as u64)
        .expect("alloc extra");
    backend
        .copy_h2d(e_dev.view(), &f32s_to_bytes(&extra_init))
        .expect("h2d extra");
    let m_dev = alloc_tagged(&backend, MemTag::Activations, 8).expect("alloc mask");
    backend
        .copy_h2d(m_dev.slice(0, rows as u64).expect("mask"), &mask_u8)
        .expect("h2d mask");

    let y_init_bytes = f32s_to_bytes(&y_init);
    for (has_extra, has_mask) in [(false, false), (true, false), (true, true)] {
        backend
            .copy_h2d(y_dev.view(), &y_init_bytes)
            .expect("reset y");
        abliterate_project_f32(
            backend.as_ref(),
            AbliterateProjectArgs {
                rows: rows as u32,
                dim: dim as u32,
                rank: rank as u32,
                has_extra: u32::from(has_extra),
                has_mask: u32::from(has_mask),
            },
            &AbliterateProjectViews {
                y: y_dev.view(),
                extra: has_extra.then(|| e_dev.view()),
                basis: b_dev.view(),
                strength: s_dev.view(),
                row_mask: has_mask.then(|| m_dev.view()),
            },
        )
        .expect("launch abliterate_project_f32");

        let mut got_bytes = vec![0u8; y_init.len() * 4];
        backend
            .copy_d2h(y_dev.view(), &mut got_bytes)
            .expect("d2h y");
        let got: Vec<f32> = got_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let mut max_abs = 0.0_f64;
        for r in 0..rows {
            let apply = !has_mask || mask_u8[r] != 0;
            let mut row_vals = vec![0.0_f64; dim];
            for d in 0..dim {
                let mut v = f64::from(y_init[r * dim + d]);
                if has_extra {
                    v += f64::from(extra_init[r * dim + d]);
                }
                row_vals[d] = v;
            }
            if apply {
                let mut dots = vec![0.0_f64; rank];
                for d in 0..dim {
                    for k in 0..rank {
                        dots[k] += row_vals[d] * f64::from(basis_f32[d * rank + k]);
                    }
                }
                for d in 0..dim {
                    for k in 0..rank {
                        row_vals[d] -= f64::from(strength_f32[k])
                            * dots[k]
                            * f64::from(basis_f32[d * rank + k]);
                    }
                }
            }
            for d in 0..dim {
                let diff = (f64::from(got[r * dim + d]) - row_vals[d]).abs();
                max_abs = max_abs.max(diff);
            }
        }
        assert!(
            max_abs < 1e-5,
            "abliterate_project_f32 (extra={has_extra}, mask={has_mask}) max_abs={max_abs}"
        );
    }
}

/// End-to-end synthetic CUDA parity test verifying:
/// 1. Base model + `load_runtime_abliteration(..., always=false)` + `set_session_abliteration(s, true)`
///    matches a checkpoint with `W' = W - B diag(s) B^T W` baked directly into the BF16 weights.
/// 2. Mixed batches (`prefill_last_many` and `decode_batch`) with one normal session and one
///    abliterated session match their respective solo references with zero cross-session bleed.
/// 3. `always=true` applies abliteration to newly opened sessions without calling `set_session_abliteration`.
/// 4. A model without a loaded edit ignores `set_session_abliteration(s, true)` without error.
#[test]
#[ignore = "requires a CUDA device"]
fn runtime_abliteration_matches_baked_weights_and_mixed_batch_synthetic() {
    use half::bf16;
    use shiso_core::{DecodeStep, Model, TokenId, model::PromptRun};
    use shiso_models::nemochonk::NemoChonkModel;

    let Some(gpu) = open_gpu() else { return };
    let backend = Arc::clone(gpu.device());

    let dim = 128usize;
    let hidden_dim = 256usize;
    let vocab = 128usize;
    let n_streams = 3usize;
    let n_qk = 2usize;
    let qk_d = 64usize;
    let v_d = 32usize;
    let num_hh = 2usize;
    let conv_k = 4usize;
    let n_heads = 16usize;
    let head_dim = 256usize;
    let idx_h = 4usize;
    let idx_d = 128usize;
    let ne = 8usize;
    let ld = 64usize;
    let eh = 128usize;
    let rank = 3usize;

    let params_json = r#"{
        "dim": 128, "n_layers": 5, "head_dim": 256, "hidden_dim": 256,
        "n_heads": 16, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 128,
        "tied_embeddings": false, "max_position_embeddings": 256,
        "nope": "nope", "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": true,
        "hybrid_layer_pattern": "M-M*E",
        "gdp": {
            "n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 64, "v_head_dim": 32,
            "conv_kernel_size": 4, "output_gate": "mamba2",
            "decay": { "activation": "softplus", "lower_bound": null },
            "num_householder": 2
        },
        "dsa": {
            "topk": 64, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0,
            "ssmax_scaling": false, "norm_eps": 1e-6,
            "sharing": "off,off,off,full,off",
            "fp8_indexer": true, "fp8_kv_cache": true
        },
        "moe": {
            "num_experts": 8, "num_experts_per_tok": 2, "routed_scale": 3.16,
            "expert_hidden_dim": 128, "num_shared_experts": 1, "expert_latent_dim": 64,
            "expert_latent_rms_norm": true, "shortcut_moe_pos1": true,
            "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": true, "router_bias_space": "score"
        },
        "residual": {
            "residual_discount": null,
            "wide_residual": { "num_residuals": 3, "wide_embedding": false, "retention": { "max_forget": 0.1 } }
        }
    }"#;

    // Build orthonormal bases B.0, B.1, B.2 ([dim, rank]) and strengths s.0, s.1, s.2 ([rank])
    // covering Dense block 0, GDP-only block 1, and SparseMQA+MoE block 2!
    let make_basis = |seed: usize| -> Vec<f32> {
        let mut cols = vec![vec![0.0_f64; dim]; rank];
        for k in 0..rank {
            for (d, slot) in cols[k].iter_mut().enumerate() {
                *slot = (((d * (k + 2) + seed * 31 + k * 7) as f64) * 0.19).sin();
            }
            for prev in 0..k {
                let dot: f64 = (0..dim).map(|d| cols[k][d] * cols[prev][d]).sum();
                for d in 0..dim {
                    cols[k][d] -= dot * cols[prev][d];
                }
            }
            let norm = cols[k].iter().map(|v| v * v).sum::<f64>().sqrt();
            for v in &mut cols[k] {
                *v /= norm;
            }
        }
        let mut out = vec![0.0_f32; dim * rank];
        for d in 0..dim {
            for k in 0..rank {
                out[d * rank + k] = cols[k][d] as f32;
            }
        }
        out
    };
    let bases = [make_basis(1), make_basis(2), make_basis(3)];
    let strengths = [[1.15_f32; 3], [1.15_f32; 3], [1.15_f32; 3]];

    let ablate_matrix = |w_bf16: &[u8], cols: usize, blk: usize| -> Vec<u8> {
        let mut w = vec![0.0_f64; dim * cols];
        for i in 0..dim * cols {
            let bits = u16::from_le_bytes([w_bf16[2 * i], w_bf16[2 * i + 1]]);
            w[i] = f64::from(bf16::from_bits(bits).to_f32());
        }
        let b = &bases[blk];
        let s = &strengths[blk];
        let mut proj = vec![0.0_f64; rank * cols];
        for r in 0..dim {
            for k in 0..rank {
                let brk = f64::from(b[r * rank + k]);
                for c in 0..cols {
                    proj[k * cols + c] += brk * w[r * cols + c];
                }
            }
        }
        let mut out = Vec::with_capacity(dim * cols * 2);
        for r in 0..dim {
            for c in 0..cols {
                let mut v = w[r * cols + c];
                for k in 0..rank {
                    v -= f64::from(s[k]) * f64::from(b[r * rank + k]) * proj[k * cols + c];
                }
                out.extend_from_slice(&bf16::from_f32(v as f32).to_bits().to_le_bytes());
            }
        }
        out
    };

    let build_checkpoint = |dir: &std::path::Path, baked: bool| {
        std::fs::create_dir_all(dir).expect("mkdir");
        std::fs::write(dir.join("params.json"), params_json).expect("write params");
        let mut entries: Vec<(String, String, Vec<u64>, Vec<u8>)> = Vec::new();
        let mut seed_counter = 1u64;
        let mut gen_bf16 = |rows: usize, cols: usize, scale: f32| -> Vec<u8> {
            let mut st = seed_counter.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            seed_counter += 1;
            let mut out = Vec::with_capacity(rows * cols * 2);
            for _ in 0..(rows * cols) {
                st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let u = ((st >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                out.extend_from_slice(&bf16::from_f32(u * scale).to_bits().to_le_bytes());
            }
            out
        };
        let gen_ones_bf16 = |n: usize| -> Vec<u8> {
            let one = bf16::from_f32(1.0).to_bits().to_le_bytes();
            let mut out = Vec::with_capacity(n * 2);
            for _ in 0..n {
                out.extend_from_slice(&one);
            }
            out
        };
        let gen_zeros_bf16 = |n: usize| vec![0u8; n * 2];

        entries.push((
            "tok_embeddings.weight".into(),
            "BF16".into(),
            vec![vocab as u64, dim as u64],
            gen_bf16(vocab, dim, 0.4),
        ));
        entries.push((
            "wide_residual_readout.read_logit".into(),
            "BF16".into(),
            vec![n_streams as u64],
            gen_zeros_bf16(n_streams),
        ));
        entries.push((
            "norm.weight".into(),
            "BF16".into(),
            vec![dim as u64],
            gen_ones_bf16(dim),
        ));
        entries.push((
            "output.weight".into(),
            "BF16".into(),
            vec![vocab as u64, dim as u64],
            gen_bf16(vocab, dim, 0.25),
        ));

        let add_conn = |entries: &mut Vec<(String, String, Vec<u64>, Vec<u8>)>, p: &str| {
            entries.push((
                format!("{p}.reader.read_logit"),
                "BF16".into(),
                vec![n_streams as u64],
                gen_zeros_bf16(n_streams),
            ));
            entries.push((
                format!("{p}.writer.write_logit"),
                "BF16".into(),
                vec![n_streams as u64],
                gen_zeros_bf16(n_streams),
            ));
            entries.push((
                format!("{p}.writer.discount.retention_logit"),
                "BF16".into(),
                vec![n_streams as u64],
                gen_zeros_bf16(n_streams),
            ));
        };

        // Block 0 (sublayer 0: GDP, sublayer 1: Dense) and Block 1 (sublayer 2: GDP)
        for &(sub, blk) in &[(0usize, 0usize), (2usize, 1usize)] {
            let p = format!("layers.{sub}");
            add_conn(&mut entries, &format!("{p}.attention_connection"));
            entries.push((
                format!("{p}.attention_norm.weight"),
                "BF16".into(),
                vec![dim as u64],
                gen_ones_bf16(dim),
            ));
            let q_dim = n_qk * qk_d;
            let k_dim = q_dim * num_hh;
            let v_out = n_qk * v_d;
            let v_dim = v_out * num_hh;
            let nb = n_qk * num_hh;
            entries.push((
                format!("{p}.attention.wq.weight"),
                "BF16".into(),
                vec![q_dim as u64, dim as u64],
                gen_bf16(q_dim, dim, 0.12),
            ));
            entries.push((
                format!("{p}.attention.wk.weight"),
                "BF16".into(),
                vec![k_dim as u64, dim as u64],
                gen_bf16(k_dim, dim, 0.12),
            ));
            entries.push((
                format!("{p}.attention.wv.weight"),
                "BF16".into(),
                vec![v_dim as u64, dim as u64],
                gen_bf16(v_dim, dim, 0.12),
            ));
            entries.push((
                format!("{p}.attention.wo_gate.weight"),
                "BF16".into(),
                vec![v_out as u64, dim as u64],
                gen_bf16(v_out, dim, 0.12),
            ));
            entries.push((
                format!("{p}.attention.w_decay.weight"),
                "BF16".into(),
                vec![n_qk as u64, dim as u64],
                gen_bf16(n_qk, dim, 0.1),
            ));
            entries.push((
                format!("{p}.attention.w_beta.weight"),
                "BF16".into(),
                vec![nb as u64, dim as u64],
                gen_bf16(nb, dim, 0.1),
            ));
            entries.push((
                format!("{p}.attention.q_conv1d.weight"),
                "BF16".into(),
                vec![q_dim as u64, conv_k as u64],
                gen_bf16(q_dim, conv_k, 0.2),
            ));
            entries.push((
                format!("{p}.attention.k_conv1d.weight"),
                "BF16".into(),
                vec![k_dim as u64, conv_k as u64],
                gen_bf16(k_dim, conv_k, 0.2),
            ));
            entries.push((
                format!("{p}.attention.v_conv1d.weight"),
                "BF16".into(),
                vec![v_dim as u64, conv_k as u64],
                gen_bf16(v_dim, conv_k, 0.2),
            ));
            entries.push((
                format!("{p}.attention.decay.A_log"),
                "BF16".into(),
                vec![n_qk as u64],
                gen_zeros_bf16(n_qk),
            ));
            entries.push((
                format!("{p}.attention.decay.dt_bias"),
                "BF16".into(),
                vec![n_qk as u64],
                gen_zeros_bf16(n_qk),
            ));
            entries.push((
                format!("{p}.attention.o_norm.weight"),
                "BF16".into(),
                vec![v_out as u64],
                gen_ones_bf16(v_out),
            ));
            let mut wo = gen_bf16(dim, v_out, 0.18);
            if baked {
                wo = ablate_matrix(&wo, v_out, blk);
            }
            entries.push((
                format!("{p}.attention.wo.weight"),
                "BF16".into(),
                vec![dim as u64, v_out as u64],
                wo,
            ));
        }

        // Dense FFN sublayer 1 (belongs to block 0)
        add_conn(&mut entries, "layers.1.ffn_connection");
        entries.push((
            "layers.1.ffn_norm.weight".into(),
            "BF16".into(),
            vec![dim as u64],
            gen_ones_bf16(dim),
        ));
        entries.push((
            "layers.1.ffn.ffn.w1.weight".into(),
            "BF16".into(),
            vec![hidden_dim as u64, dim as u64],
            gen_bf16(hidden_dim, dim, 0.15),
        ));
        let mut dense_w2 = gen_bf16(dim, hidden_dim, 0.15);
        if baked {
            dense_w2 = ablate_matrix(&dense_w2, hidden_dim, 0);
        }
        entries.push((
            "layers.1.ffn.ffn.w2.weight".into(),
            "BF16".into(),
            vec![dim as u64, hidden_dim as u64],
            dense_w2,
        ));

        // Block 2 (sublayer 3: Sparse MQA + MoE)
        let q_dim = n_heads * head_dim;
        let kv_dim = head_dim;
        add_conn(&mut entries, "layers.3.attention_connection");
        entries.push((
            "layers.3.attention_norm.weight".into(),
            "BF16".into(),
            vec![dim as u64],
            gen_ones_bf16(dim),
        ));
        entries.push((
            "layers.3.attention.wq.weight".into(),
            "BF16".into(),
            vec![q_dim as u64, dim as u64],
            gen_bf16(q_dim, dim, 0.08),
        ));
        entries.push((
            "layers.3.attention.wk.weight".into(),
            "BF16".into(),
            vec![kv_dim as u64, dim as u64],
            gen_bf16(kv_dim, dim, 0.1),
        ));
        entries.push((
            "layers.3.attention.wv.weight".into(),
            "BF16".into(),
            vec![kv_dim as u64, dim as u64],
            gen_bf16(kv_dim, dim, 0.1),
        ));
        let mut mqa_wo = gen_bf16(dim, q_dim, 0.08);
        if baked {
            mqa_wo = ablate_matrix(&mqa_wo, q_dim, 2);
        }
        entries.push((
            "layers.3.attention.wo.weight".into(),
            "BF16".into(),
            vec![dim as u64, q_dim as u64],
            mqa_wo,
        ));
        entries.push((
            "layers.3.attention.indexer.q_input_norm.weight".into(),
            "BF16".into(),
            vec![dim as u64],
            gen_ones_bf16(dim),
        ));
        entries.push((
            "layers.3.attention.indexer.q_input_norm.bias".into(),
            "BF16".into(),
            vec![dim as u64],
            gen_zeros_bf16(dim),
        ));
        entries.push((
            "layers.3.attention.indexer.wq_b.weight".into(),
            "BF16".into(),
            vec![(idx_h * idx_d) as u64, dim as u64],
            gen_bf16(idx_h * idx_d, dim, 0.1),
        ));
        entries.push((
            "layers.3.attention.indexer.wk.weight".into(),
            "BF16".into(),
            vec![idx_d as u64, dim as u64],
            gen_bf16(idx_d, dim, 0.1),
        ));
        entries.push((
            "layers.3.attention.indexer.k_norm.weight".into(),
            "BF16".into(),
            vec![idx_d as u64],
            gen_ones_bf16(idx_d),
        ));
        entries.push((
            "layers.3.attention.indexer.k_norm.bias".into(),
            "BF16".into(),
            vec![idx_d as u64],
            gen_zeros_bf16(idx_d),
        ));
        entries.push((
            "layers.3.attention.indexer.weights_proj.weight".into(),
            "BF16".into(),
            vec![idx_h as u64, dim as u64],
            gen_bf16(idx_h, dim, 0.1),
        ));

        add_conn(&mut entries, "layers.3.ffn_connection");
        entries.push((
            "layers.3.ffn_norm.weight".into(),
            "BF16".into(),
            vec![dim as u64],
            gen_ones_bf16(dim),
        ));
        entries.push((
            "layers.3.shortcut_moe_reader.read_logit".into(),
            "BF16".into(),
            vec![n_streams as u64],
            gen_zeros_bf16(n_streams),
        ));
        entries.push((
            "layers.3.shortcut_moe_pre_norm.weight".into(),
            "BF16".into(),
            vec![dim as u64],
            gen_ones_bf16(dim),
        ));
        entries.push((
            "layers.3.gate.weight".into(),
            "BF16".into(),
            vec![ne as u64, dim as u64],
            gen_bf16(ne, dim, 0.15),
        ));
        entries.push((
            "layers.3.router_biases".into(),
            "F32".into(),
            vec![ne as u64],
            vec![0u8; ne * 4],
        ));
        entries.push((
            "layers.3.routed_expert_down_proj.weight".into(),
            "BF16".into(),
            vec![ld as u64, dim as u64],
            gen_bf16(ld, dim, 0.15),
        ));
        entries.push((
            "layers.3.routed_expert_norm.weight".into(),
            "BF16".into(),
            vec![ld as u64],
            gen_ones_bf16(ld),
        ));
        let mut up_proj = gen_bf16(dim, ld, 0.18);
        if baked {
            up_proj = ablate_matrix(&up_proj, ld, 2);
        }
        entries.push((
            "layers.3.routed_expert_up_proj.weight".into(),
            "BF16".into(),
            vec![dim as u64, ld as u64],
            up_proj,
        ));
        entries.push((
            "layers.3.shared_experts.w1.weight".into(),
            "BF16".into(),
            vec![eh as u64, dim as u64],
            gen_bf16(eh, dim, 0.15),
        ));
        let mut shared_w2 = gen_bf16(dim, eh, 0.18);
        if baked {
            shared_w2 = ablate_matrix(&shared_w2, eh, 2);
        }
        entries.push((
            "layers.3.shared_experts.w2.weight".into(),
            "BF16".into(),
            vec![dim as u64, eh as u64],
            shared_w2,
        ));

        for e in 0..ne {
            let w1_pack = vec![0x21u8; eh * (ld / 2)];
            let w1_scale = vec![125u8; eh * (ld / 32)];
            let w2_pack = vec![0x13u8; ld * (eh / 2)];
            let w2_scale = vec![125u8; ld * (eh / 32)];
            entries.push((
                format!("layers.3.experts.{e}.w1.weight"),
                "U8".into(),
                vec![eh as u64, (ld / 2) as u64],
                w1_pack,
            ));
            entries.push((
                format!("layers.3.experts.{e}.w1.weight_scale"),
                "U8".into(),
                vec![eh as u64, (ld / 32) as u64],
                w1_scale,
            ));
            entries.push((
                format!("layers.3.experts.{e}.w2.weight"),
                "U8".into(),
                vec![ld as u64, (eh / 2) as u64],
                w2_pack,
            ));
            entries.push((
                format!("layers.3.experts.{e}.w2.weight_scale"),
                "U8".into(),
                vec![ld as u64, (eh / 32) as u64],
                w2_scale,
            ));
        }

        let mut hdr = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, dtype, shape, bytes) in entries {
            let s0 = payload.len();
            payload.extend_from_slice(&bytes);
            let s1 = payload.len();
            hdr.insert(
                name,
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [s0, s1]}),
            );
        }
        let hb = serde_json::to_vec(&hdr).expect("hdr");
        let mut out = Vec::with_capacity(8 + hb.len() + payload.len());
        out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        out.extend_from_slice(&hb);
        out.extend_from_slice(&payload);
        std::fs::write(dir.join("consolidated.safetensors"), out).expect("write st");
    };

    let root = std::env::temp_dir().join(format!(
        "shiso_nemochonk_ablat_parity_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    let base_dir = root.join("base");
    let baked_dir = root.join("baked");
    let edit_path = root.join("abliteration_edit.safetensors");
    build_checkpoint(&base_dir, false);
    build_checkpoint(&baked_dir, true);

    // Write edit safetensors
    {
        let mut hdr = serde_json::Map::new();
        let mut payload = Vec::new();
        for blk in 0..3 {
            let b_bytes: Vec<u8> = bases[blk].iter().flat_map(|f| f.to_le_bytes()).collect();
            let s0 = payload.len();
            payload.extend_from_slice(&b_bytes);
            let s1 = payload.len();
            hdr.insert(
                format!("B.{blk}"),
                serde_json::json!({"dtype": "F32", "shape": [dim, rank], "data_offsets": [s0, s1]}),
            );
            let s_bytes: Vec<u8> = strengths[blk]
                .iter()
                .flat_map(|f| f.to_le_bytes())
                .collect();
            let o0 = payload.len();
            payload.extend_from_slice(&s_bytes);
            let o1 = payload.len();
            hdr.insert(
                format!("s.{blk}"),
                serde_json::json!({"dtype": "F32", "shape": [rank], "data_offsets": [o0, o1]}),
            );
        }
        let hb = serde_json::to_vec(&hdr).expect("edit hdr");
        let mut out = Vec::with_capacity(8 + hb.len() + payload.len());
        out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        out.extend_from_slice(&hb);
        out.extend_from_slice(&payload);
        std::fs::write(&edit_path, out).expect("write edit");
    }

    let read_row =
        |backend: &Arc<dyn Backend>, logits: &shiso_core::Logits<'_>, row: u32| -> Vec<f32> {
            let mut bytes = vec![0u8; vocab * 4];
            backend
                .copy_d2h(logits.row(row).expect("row"), &mut bytes)
                .expect("d2h row");
            bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
    let cosine = |a: &[f32], b: &[f32]| -> f64 {
        let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (&x, &y) in a.iter().zip(b) {
            dot += f64::from(x) * f64::from(y);
            na += f64::from(x) * f64::from(x);
            nb += f64::from(y) * f64::from(y);
        }
        dot / (na.sqrt() * nb.sqrt())
    };

    let prompt: Vec<TokenId> = [3u32, 11, 27, 42, 5, 19]
        .into_iter()
        .map(TokenId::new)
        .collect();
    let next_tok = TokenId::new(7);

    // 1. Baked model reference (prefill + 1 decode step).
    let mut baked_model =
        NemoChonkModel::load(Arc::clone(&backend), &baked_dir, 64).expect("load baked");
    let sb = baked_model.open_session().expect("sb");
    let baked_prefill = {
        let l = baked_model
            .prefill_last(sb, &prompt)
            .expect("baked prefill");
        read_row(&backend, &l, 0)
    };
    let baked_decode = {
        let l = baked_model
            .decode_batch(&[DecodeStep {
                session: sb,
                token: next_tok,
            }])
            .expect("baked decode");
        read_row(&backend, &l, 0)
    };
    baked_model.teardown().expect("td baked");

    // 2. Unedited base model without edit loaded: `set_session_abliteration(true)` must be a no-op!
    let mut plain_model =
        NemoChonkModel::load(Arc::clone(&backend), &base_dir, 64).expect("load base");
    let sp0 = plain_model.open_session().expect("sp0");
    let plain_prefill = {
        let l = plain_model
            .prefill_last(sp0, &prompt)
            .expect("plain prefill");
        read_row(&backend, &l, 0)
    };
    let plain_decode = {
        let l = plain_model
            .decode_batch(&[DecodeStep {
                session: sp0,
                token: next_tok,
            }])
            .expect("plain decode");
        read_row(&backend, &l, 0)
    };
    let sp1 = plain_model.open_session().expect("sp1");
    plain_model
        .set_session_abliteration(sp1, true)
        .expect("no edit loaded must not error");
    let noop_prefill = {
        let l = plain_model
            .prefill_last(sp1, &prompt)
            .expect("noop prefill");
        read_row(&backend, &l, 0)
    };
    assert_eq!(
        noop_prefill, plain_prefill,
        "no edit loaded must leave logits identical"
    );
    // Confirm baked weights actually moved logits meaningfully away from plain base.
    let cos_plain_vs_baked = cosine(&plain_decode, &baked_decode);
    assert!(
        cos_plain_vs_baked < 0.99,
        "synthetic edit did not move logits enough (cos={cos_plain_vs_baked})"
    );

    // 3. Base model + runtime edit (`always = false`): test solo abliterated, solo normal,
    //    AND mixed concurrent batch (session A normal, session B abliterated)!
    plain_model
        .load_runtime_abliteration(&edit_path, false)
        .expect("load runtime abliteration");
    let sa_norm = plain_model.open_session().expect("sa_norm");
    let sb_ablat = plain_model.open_session().expect("sb_ablat");
    plain_model
        .set_session_abliteration(sb_ablat, true)
        .expect("enable sb_ablat");

    // Mixed prefill_last_many
    let (mix_pre_norm, mix_pre_ablat) = {
        let l = plain_model
            .prefill_last_many(&[
                PromptRun {
                    session: sa_norm,
                    tokens: &prompt,
                },
                PromptRun {
                    session: sb_ablat,
                    tokens: &prompt,
                },
            ])
            .expect("mixed prefill_last_many");
        (read_row(&backend, &l, 0), read_row(&backend, &l, 1))
    };
    // Mixed decode_batch
    let (mix_dec_norm, mix_dec_ablat) = {
        let l = plain_model
            .decode_batch(&[
                DecodeStep {
                    session: sa_norm,
                    token: next_tok,
                },
                DecodeStep {
                    session: sb_ablat,
                    token: next_tok,
                },
            ])
            .expect("mixed decode_batch");
        (read_row(&backend, &l, 0), read_row(&backend, &l, 1))
    };
    assert!(
        cosine(&mix_pre_norm, &plain_prefill) > 0.9999,
        "mixed-batch normal prefill drifted: cos={}",
        cosine(&mix_pre_norm, &plain_prefill)
    );
    assert!(
        cosine(&mix_dec_norm, &plain_decode) > 0.9999,
        "mixed-batch normal decode drifted: cos={}",
        cosine(&mix_dec_norm, &plain_decode)
    );
    assert!(
        cosine(&mix_pre_ablat, &baked_prefill) > 0.999,
        "mixed-batch abliterated prefill did not match baked weights: cos={}",
        cosine(&mix_pre_ablat, &baked_prefill)
    );
    assert!(
        cosine(&mix_dec_ablat, &baked_decode) > 0.999,
        "mixed-batch abliterated decode did not match baked weights: cos={}",
        cosine(&mix_dec_ablat, &baked_decode)
    );

    // 4. `always = true`: newly opened session gets abliterated automatically without header!
    plain_model
        .load_runtime_abliteration(&edit_path, true)
        .expect("load runtime abliteration always");
    let s_always = plain_model.open_session().expect("s_always");
    let always_prefill = {
        let l = plain_model
            .prefill_last(s_always, &prompt)
            .expect("always prefill");
        read_row(&backend, &l, 0)
    };
    let always_decode = {
        let l = plain_model
            .decode_batch(&[DecodeStep {
                session: s_always,
                token: next_tok,
            }])
            .expect("always decode");
        read_row(&backend, &l, 0)
    };
    assert!(
        cosine(&always_prefill, &baked_prefill) > 0.999,
        "always-on prefill did not match baked weights: cos={}",
        cosine(&always_prefill, &baked_prefill)
    );
    assert!(
        cosine(&always_decode, &baked_decode) > 0.999,
        "always-on decode did not match baked weights: cos={}",
        cosine(&always_decode, &baked_decode)
    );

    plain_model.teardown().expect("td plain");
    let _ = std::fs::remove_dir_all(&root);
}

/// Comprehensive end-to-end CUDA test of NemoChonk prefix & disk checkpoint reuse:
/// covers exact hits, shared prefixes + divergent suffixes, `C=1/C=2/C=4` batched
/// prefill/decode/verify_blocks, `spec_k=0` and `spec_k=3` (MTP + rollback state),
/// per-session abliteration off/on + two distinct edits, disk persistence across
/// reload, eviction, corrupt entry fallback, and configuration isolation.
#[test]
#[ignore = "requires a CUDA device"]
fn nemochonk_checkpoint_reuse_full_matrix() {
    use shiso_core::model::{BlockStep, KeptDrafts, PromptRun};
    use shiso_core::{DecodeStep, DraftHint, Model, Speculating, TokenId};
    use shiso_engine::Reason;
    use shiso_engine::ckpt::{Checkpointed, CkptConfig, CkptOptions, ResumeSource};
    use shiso_models::nemochonk::{NemoChonkCacheOpts, NemoChonkConfig, NemoChonkModel, Residency};
    use std::time::Duration;

    let Some(gpu) = open_gpu() else { return };
    let backend = Arc::clone(gpu.device());

    let root = std::env::temp_dir().join(format!("shiso_nc_ckpt_matrix_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let ckpt_dir = root.join("model");
    let kv_dir = root.join("kv");
    std::fs::create_dir_all(&ckpt_dir).expect("mkdir model");
    std::fs::create_dir_all(&kv_dir).expect("mkdir kv");

    let dim = 128usize;
    let hidden_dim = 256usize;
    let head_dim = 256usize;
    let n_heads = 4usize;
    let n_kv_heads = 1usize;
    let vocab = 256usize;
    let n_streams = 3usize;
    let gdp_heads = 2usize;
    let gdp_qk = 32usize;
    let gdp_v = 16usize;
    let gdp_hh = 3usize;
    let conv_k = 4usize;
    let idx_h = 4usize;
    let idx_d = 128usize;
    let ne = 8usize;
    let top_k = 2usize;
    let ld = 64usize;
    let eh = 64usize;

    let params_json = format!(
        r#"{{
            "dim": {dim}, "n_layers": 5, "head_dim": {head_dim}, "hidden_dim": {hidden_dim},
            "n_heads": {n_heads}, "n_kv_heads": {n_kv_heads}, "norm_eps": 1e-5,
            "vocab_size": {vocab}, "tied_embeddings": false, "max_position_embeddings": 1024,
            "nope": "nope", "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": true,
            "hybrid_layer_pattern": "M-M*E",
            "gdp": {{
                "n_qk_heads": {gdp_heads}, "n_v_heads": {gdp_heads},
                "qk_head_dim": {gdp_qk}, "v_head_dim": {gdp_v},
                "conv_kernel_size": {conv_k}, "output_gate": "mamba2",
                "decay": {{ "activation": "softplus", "lower_bound": null }},
                "num_householder": {gdp_hh}
            }},
            "dsa": {{
                "topk": 8, "n_heads": {idx_h}, "head_dim": {idx_d},
                "rope_head_dim": 0, "ssmax_scaling": false, "norm_eps": 1e-6,
                "sharing": "off,off,off,full,off",
                "fp8_indexer": true, "fp8_kv_cache": true
            }},
            "moe": {{
                "num_experts": {ne}, "num_experts_per_tok": {top_k}, "routed_scale": 3.16,
                "expert_hidden_dim": {eh}, "num_shared_experts": 1, "expert_latent_dim": {ld},
                "expert_latent_rms_norm": true, "shortcut_moe_pos1": true,
                "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": true, "router_bias_space": "score"
            }},
            "residual": {{
                "residual_discount": null,
                "wide_residual": {{ "num_residuals": {n_streams}, "wide_embedding": false, "retention": {{ "max_forget": 0.1 }} }}
            }},
            "mtp": {{
                "n_layers": 1, "depth": 3, "is_moe": true, "shortcut_moe": true,
                "norm_strategy": "megatron", "target_activation_layers": "-1", "nope": "nope",
                "dsa": {{
                    "topk": 8, "n_heads": {idx_h}, "head_dim": {idx_d},
                    "rope_head_dim": 0, "ssmax_scaling": false, "norm_eps": 1e-6,
                    "sharing": "full", "fp8_indexer": true, "fp8_kv_cache": false
                }}
            }}
        }}"#
    );
    std::fs::write(ckpt_dir.join("params.json"), &params_json).expect("write params.json");

    struct Tb {
        entries: Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
        seed: u64,
    }
    impl Tb {
        fn new() -> Self {
            Self {
                entries: Vec::new(),
                seed: 0x0A1B_2C3D_4E5F_6071,
            }
        }
        fn bf16(&mut self, name: impl Into<String>, shape: Vec<usize>, scale: f32) {
            let n: usize = shape.iter().product();
            self.seed = self.seed.wrapping_add(1);
            let vals = deterministic_vec(n, self.seed, scale);
            let mut b = Vec::with_capacity(n * 2);
            for v in vals {
                b.extend_from_slice(&bf16_from_f32(v).to_le_bytes());
            }
            self.entries.push((name.into(), "BF16", shape, b));
        }
        fn ones(&mut self, name: impl Into<String>, shape: Vec<usize>) {
            let n: usize = shape.iter().product();
            let one = bf16_from_f32(1.0).to_le_bytes();
            let mut b = Vec::with_capacity(n * 2);
            for _ in 0..n {
                b.extend_from_slice(&one);
            }
            self.entries.push((name.into(), "BF16", shape, b));
        }
        fn f32(&mut self, name: impl Into<String>, shape: Vec<usize>, scale: f32) {
            let n: usize = shape.iter().product();
            self.seed = self.seed.wrapping_add(1);
            let vals = deterministic_vec(n, self.seed, scale);
            let mut b = Vec::with_capacity(n * 4);
            for v in vals {
                b.extend_from_slice(&v.to_le_bytes());
            }
            self.entries.push((name.into(), "F32", shape, b));
        }
        fn u8(&mut self, name: impl Into<String>, shape: Vec<usize>, base: u8, span: u8) {
            let n: usize = shape.iter().product();
            self.seed = self.seed.wrapping_add(1);
            let mut s = self.seed;
            let mut b = Vec::with_capacity(n);
            for _ in 0..n {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                b.push(base.wrapping_add(((s >> 56) as u8) % span));
            }
            self.entries.push((name.into(), "U8", shape, b));
        }
        fn conn(&mut self, p: &str, s: usize) {
            self.bf16(format!("{p}.reader.read_logit"), vec![s], 0.2);
            self.bf16(format!("{p}.writer.write_logit"), vec![s], 0.2);
            self.bf16(format!("{p}.writer.discount.retention_logit"), vec![s], 0.2);
        }
        fn gdp(&mut self, p: &str, c: &(usize, usize, usize, usize, usize, usize)) {
            let &(d, nh, qk, vd, hh, ck) = c;
            let (qd, kd, vo, vdim, nb) = (nh * qk, nh * qk * hh, nh * vd, nh * vd * hh, nh * hh);
            self.ones(format!("{p}.attention_norm.weight"), vec![d]);
            self.bf16(format!("{p}.attention.wq.weight"), vec![qd, d], 0.08);
            self.bf16(format!("{p}.attention.wk.weight"), vec![kd, d], 0.08);
            self.bf16(format!("{p}.attention.wv.weight"), vec![vdim, d], 0.08);
            self.bf16(format!("{p}.attention.wo_gate.weight"), vec![vo, d], 0.08);
            self.bf16(format!("{p}.attention.w_decay.weight"), vec![nh, d], 0.08);
            self.bf16(format!("{p}.attention.w_beta.weight"), vec![nb, d], 0.08);
            self.bf16(format!("{p}.attention.q_conv1d.weight"), vec![qd, ck], 0.2);
            self.bf16(format!("{p}.attention.k_conv1d.weight"), vec![kd, ck], 0.2);
            self.bf16(
                format!("{p}.attention.v_conv1d.weight"),
                vec![vdim, ck],
                0.2,
            );
            self.bf16(format!("{p}.attention.decay.A_log"), vec![nh], 0.3);
            self.bf16(format!("{p}.attention.decay.dt_bias"), vec![nh], 0.3);
            self.ones(format!("{p}.attention.o_norm.weight"), vec![vo]);
            self.bf16(format!("{p}.attention.wo.weight"), vec![d, vo], 0.08);
        }
        fn mqa(&mut self, p: &str, c: &(usize, usize, usize, usize, usize, usize)) {
            let &(d, nh, nkv, hd, ih, id) = c;
            let (qd, kvd) = (nh * hd, nkv * hd);
            self.ones(format!("{p}.attention_norm.weight"), vec![d]);
            self.bf16(format!("{p}.attention.wq.weight"), vec![qd, d], 0.08);
            self.bf16(format!("{p}.attention.wk.weight"), vec![kvd, d], 0.08);
            self.bf16(format!("{p}.attention.wv.weight"), vec![kvd, d], 0.08);
            self.bf16(format!("{p}.attention.wo.weight"), vec![d, qd], 0.08);
            self.ones(
                format!("{p}.attention.indexer.q_input_norm.weight"),
                vec![d],
            );
            self.bf16(
                format!("{p}.attention.indexer.q_input_norm.bias"),
                vec![d],
                0.05,
            );
            self.bf16(
                format!("{p}.attention.indexer.wq_b.weight"),
                vec![ih * id, d],
                0.08,
            );
            self.bf16(
                format!("{p}.attention.indexer.wk.weight"),
                vec![id, d],
                0.08,
            );
            self.ones(format!("{p}.attention.indexer.k_norm.weight"), vec![id]);
            self.bf16(format!("{p}.attention.indexer.k_norm.bias"), vec![id], 0.05);
            self.bf16(
                format!("{p}.attention.indexer.weights_proj.weight"),
                vec![ih, d],
                0.08,
            );
        }
        fn moe(&mut self, p: &str, c: &(usize, usize, usize, usize, usize), has_conn: bool) {
            let &(d, ne, ld, eh, s) = c;
            if has_conn {
                self.conn(&format!("{p}.ffn_connection"), s);
                self.bf16(format!("{p}.shortcut_moe_reader.read_logit"), vec![s], 0.2);
            }
            self.ones(format!("{p}.ffn_norm.weight"), vec![d]);
            self.ones(format!("{p}.shortcut_moe_pre_norm.weight"), vec![d]);
            self.bf16(format!("{p}.gate.weight"), vec![ne, d], 0.08);
            self.bf16(
                format!("{p}.routed_expert_down_proj.weight"),
                vec![ld, d],
                0.08,
            );
            self.f32(format!("{p}.router_biases"), vec![ne], 0.1);
            self.ones(format!("{p}.routed_expert_norm.weight"), vec![ld]);
            self.bf16(
                format!("{p}.routed_expert_up_proj.weight"),
                vec![d, ld],
                0.08,
            );
            self.bf16(format!("{p}.shared_experts.w1.weight"), vec![eh, d], 0.08);
            self.bf16(format!("{p}.shared_experts.w2.weight"), vec![d, eh], 0.08);
            for e in 0..ne {
                self.u8(
                    format!("{p}.experts.{e}.w1.weight"),
                    vec![eh, ld / 2],
                    0,
                    255,
                );
                self.u8(
                    format!("{p}.experts.{e}.w1.weight_scale"),
                    vec![eh, ld / 32],
                    122,
                    5,
                );
                self.u8(
                    format!("{p}.experts.{e}.w2.weight"),
                    vec![ld, eh / 2],
                    0,
                    255,
                );
                self.u8(
                    format!("{p}.experts.{e}.w2.weight_scale"),
                    vec![ld, eh / 32],
                    122,
                    5,
                );
            }
        }
        fn write(self, path: &std::path::Path) {
            let mut header = serde_json::Map::new();
            let mut payload = Vec::new();
            for (name, dtype, shape, bytes) in self.entries {
                let start = payload.len();
                payload.extend_from_slice(&bytes);
                let end = payload.len();
                header.insert(
                    name,
                    serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, end] }),
                );
            }
            let hb = serde_json::to_vec(&header).expect("hdr");
            let mut out = Vec::with_capacity(8 + hb.len() + payload.len());
            out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
            out.extend_from_slice(&hb);
            out.extend_from_slice(&payload);
            std::fs::write(path, out).expect("write st");
        }
    }

    let mut tb = Tb::new();
    tb.bf16("tok_embeddings.weight", vec![vocab, dim], 0.3);
    tb.bf16("wide_residual_readout.read_logit", vec![n_streams], 0.2);
    tb.ones("norm.weight", vec![dim]);
    tb.bf16("output.weight", vec![vocab, dim], 0.25);
    let gdp_cfg = (dim, gdp_heads, gdp_qk, gdp_v, gdp_hh, conv_k);
    let mqa_cfg = (dim, n_heads, n_kv_heads, head_dim, idx_h, idx_d);
    let moe_cfg = (dim, ne, ld, eh, n_streams);
    tb.conn("layers.0.attention_connection", n_streams);
    tb.gdp("layers.0", &gdp_cfg);
    tb.conn("layers.1.ffn_connection", n_streams);
    tb.ones("layers.1.ffn_norm.weight", vec![dim]);
    tb.bf16("layers.1.ffn.ffn.w1.weight", vec![hidden_dim, dim], 0.08);
    tb.bf16("layers.1.ffn.ffn.w2.weight", vec![dim, hidden_dim], 0.08);
    tb.conn("layers.2.attention_connection", n_streams);
    tb.gdp("layers.2", &gdp_cfg);
    tb.conn("layers.3.attention_connection", n_streams);
    tb.mqa("layers.3", &mqa_cfg);
    tb.moe("layers.4", &moe_cfg, true);
    tb.ones("mtp_norm_e.weight", vec![dim]);
    tb.ones("mtp_norm_h.weight", vec![dim]);
    tb.bf16("mtp_linear.weight", vec![dim, 2 * dim], 0.08);
    tb.ones("mtp_norm.weight", vec![dim]);
    tb.mqa("mtp_layers.0", &mqa_cfg);
    tb.moe("mtp_layers.0", &moe_cfg, false);
    tb.write(&ckpt_dir.join("consolidated.safetensors"));

    // Write two distinct runtime abliteration edits (`edit_a` and `edit_b`).
    let write_edit = |path: &std::path::Path, strength_val: f32| {
        let mut b = Tb::new();
        let rank = 3usize;
        let mut basis = vec![0.0_f32; dim * rank];
        for k in 0..rank {
            basis[k * rank + k] = 1.0;
        }
        let b_bytes: Vec<u8> = basis.iter().flat_map(|v| v.to_le_bytes()).collect();
        let s_bytes: Vec<u8> = [strength_val; 3]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        b.entries
            .push(("B.2".into(), "F32", vec![dim, rank], b_bytes));
        b.entries.push(("s.2".into(), "F32", vec![rank], s_bytes));
        b.write(path);
    };
    let edit_a = root.join("edit_a.safetensors");
    let edit_b = root.join("edit_b.safetensors");
    write_edit(&edit_a, 1.15);
    write_edit(&edit_b, 0.45);

    let read_row = |logits: &shiso_core::Logits<'_>, row: u32| -> Vec<f32> {
        let v = logits.vocab() as usize;
        let mut bytes = vec![0u8; v * 4];
        backend
            .copy_d2h(logits.row(row).expect("row"), &mut bytes)
            .expect("d2h");
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().expect("4b")))
            .collect()
    };
    let argmax_of = |row: &[f32]| -> u32 {
        row.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .map(|(i, _)| i as u32)
            .expect("non-empty")
    };

    let make_disk_cfg = |dir: &std::path::Path, min_tokens: u32, budget_mb: u64| {
        let mut opts = CkptOptions::new();
        opts.min_tokens = min_tokens;
        opts.budget_mb = Some(budget_mb);
        CkptConfig::new(dir.to_path_buf()).with_options(opts)
    };

    let prefix: Vec<TokenId> = (10u32..34).map(TokenId::new).collect(); // 24 tokens
    let mut prompt_a = prefix.clone();
    prompt_a.extend((40u32..50).map(TokenId::new)); // 34 tokens
    let mut prompt_b = prefix.clone();
    prompt_b.extend((80u32..92).map(TokenId::new)); // 36 tokens
    let mut prompt_c = prefix.clone();
    prompt_c.extend((120u32..130).map(TokenId::new)); // 34 tokens
    let dec_toks: [TokenId; 3] = [TokenId::new(17), TokenId::new(53), TokenId::new(91)];

    // ── A. spec_k = 0: cold vs exact hit, shared-prefix continuation, C=2/C=4, abliteration off/on ──
    {
        let cfg = NemoChonkConfig::from_dir(&ckpt_dir).expect("cfg");
        let mut cold_ref = NemoChonkModel::load_with_cache_opts(
            Arc::clone(&backend),
            &ckpt_dir,
            cfg.clone(),
            512,
            0,
            Residency::Resident,
            NemoChonkCacheOpts {
                pool_pages: 16,
                ckpt_slots: 0, // disabled cache = pure cold reference
            },
        )
        .expect("load cold ref");
        cold_ref
            .load_runtime_abliteration(&edit_a, false)
            .expect("load edit_a ref");

        let run_cold =
            |m: &mut NemoChonkModel, p: &[TokenId], ablat: bool| -> (Vec<f32>, Vec<Vec<f32>>) {
                let s = m.open_session().expect("open");
                if ablat {
                    m.set_session_abliteration(s, true).expect("ablat");
                }
                let pre = {
                    let l = m.prefill_last(s, p).expect("prefill");
                    read_row(&l, 0)
                };
                let mut dec = Vec::new();
                for &t in &dec_toks {
                    let l = m
                        .decode_batch(&[DecodeStep {
                            session: s,
                            token: t,
                        }])
                        .expect("decode");
                    dec.push(read_row(&l, 0));
                }
                m.close_session(s).expect("close");
                (pre, dec)
            };
        let run_chunked =
            |m: &mut NemoChonkModel, p: &[TokenId], split: usize| -> (Vec<f32>, Vec<Vec<f32>>) {
                let s = m.open_session().expect("open chunked");
                m.prefill_chunk(s, &p[..split]).expect("prefill chunk");
                let pre = {
                    let l = m.prefill_last(s, &p[split..]).expect("prefill tail");
                    read_row(&l, 0)
                };
                let mut dec = Vec::new();
                for &t in &dec_toks {
                    let l = m
                        .decode_batch(&[DecodeStep {
                            session: s,
                            token: t,
                        }])
                        .expect("decode chunked");
                    dec.push(read_row(&l, 0));
                }
                m.close_session(s).expect("close chunked");
                (pre, dec)
            };
        let (ref_a_pre, ref_a_dec) = run_cold(&mut cold_ref, &prompt_a, false);
        let (ref_b_pre, ref_b_dec) = run_cold(&mut cold_ref, &prompt_b, false);
        let (ref_c_pre, ref_c_dec) = run_cold(&mut cold_ref, &prompt_c, false);
        let (chunk_b_pre, chunk_b_dec) = run_chunked(&mut cold_ref, &prompt_b, 24);
        let (chunk_c_pre, chunk_c_dec) = run_chunked(&mut cold_ref, &prompt_c, 24);
        let (ref_a_ablat_pre, ref_a_ablat_dec) = run_cold(&mut cold_ref, &prompt_a, true);
        assert!(
            max_abs_diff(&ref_a_pre, &ref_a_ablat_pre) > 1e-3,
            "abliteration edit must visibly change logits"
        );
        cold_ref.teardown().expect("td ref");

        // Now run with caching + disk tier enabled (`min_tokens = 16`).
        let mut model = NemoChonkModel::load_with_cache_opts(
            Arc::clone(&backend),
            &ckpt_dir,
            cfg,
            512,
            0,
            Residency::Resident,
            NemoChonkCacheOpts {
                pool_pages: 16,
                ckpt_slots: 8,
            },
        )
        .expect("load cached spec_k=0");
        model
            .load_runtime_abliteration(&edit_a, false)
            .expect("load edit_a");
        model
            .kv_enable(&make_disk_cfg(&kv_dir, 16, 64))
            .expect("kv_enable");
        assert!(model.kv_checkpoint_enabled());

        // 1. Cold prefill prompt_a with hint at prefix boundary (24) -> creates checkpoints at 24 and 34.
        let s1 = model.open_session().expect("s1");
        model.kv_set_hints(s1, &[24]).expect("hints");
        assert!(
            model
                .kv_resume(s1, &prompt_a)
                .expect("resume cold")
                .is_none()
        );
        let p1 = {
            let l = model.prefill_last(s1, &prompt_a).expect("prefill a");
            read_row(&l, 0)
        };
        assert_eq!(argmax_of(&p1), argmax_of(&ref_a_pre));
        assert!(max_abs_diff(&p1, &ref_a_pre) < 5e-2);
        let mut s1_dec = Vec::new();
        for &t in &dec_toks {
            let l = model
                .decode_batch(&[DecodeStep {
                    session: s1,
                    token: t,
                }])
                .expect("decode s1");
            s1_dec.push(read_row(&l, 0));
        }
        model.close_session(s1).expect("close s1");

        // 2. Exact repeat of prompt_a -> full hit from Memory, BIT-EXACT frontier logits & decode!
        let s2 = model.open_session().expect("s2");
        let hit_pre = {
            let info = model
                .kv_resume(s2, &prompt_a)
                .expect("resume a")
                .expect("must hit exact a");
            assert_eq!(info.tokens_reused, prompt_a.len() as u32);
            assert_eq!(info.source, ResumeSource::Memory);
            read_row(info.frontier_logits.as_ref().expect("frontier logits"), 0)
        };
        assert_eq!(hit_pre, p1, "exact hit frontier logits must be bit-exact");
        for (i, &t) in dec_toks.iter().enumerate() {
            let l = model
                .decode_batch(&[DecodeStep {
                    session: s2,
                    token: t,
                }])
                .expect("decode s2");
            let r = read_row(&l, 0);
            assert_eq!(
                r, s1_dec[i],
                "resumed decode step {i} must be bit-exact to s1"
            );
            assert_eq!(argmax_of(&r), argmax_of(&ref_a_dec[i]));
            assert!(max_abs_diff(&r, &ref_a_dec[i]) < 5e-2);
        }
        model.close_session(s2).expect("close s2");

        // 3. Shared prefix + divergent suffix (prompt_b & prompt_c) -> hit at 24, prefill suffix only!
        for (prompt, chunk_pre, chunk_dec, ref_pre, ref_dec) in [
            (
                &prompt_b,
                &chunk_b_pre,
                &chunk_b_dec,
                &ref_b_pre,
                &ref_b_dec,
            ),
            (
                &prompt_c,
                &chunk_c_pre,
                &chunk_c_dec,
                &ref_c_pre,
                &ref_c_dec,
            ),
        ] {
            let s = model.open_session().expect("s suffix");
            let info = model
                .kv_resume(s, prompt)
                .expect("resume suffix")
                .expect("must hit shared prefix at 24");
            assert_eq!(info.tokens_reused, 24);
            assert!(info.frontier_logits.is_none());
            let got_pre = {
                let l = model
                    .prefill_last(s, &prompt[24..])
                    .expect("prefill suffix");
                read_row(&l, 0)
            };
            assert_eq!(
                &got_pre, chunk_pre,
                "resumed suffix prefill must be bit-exact to cold chunked prefill"
            );
            assert_eq!(argmax_of(&got_pre), argmax_of(ref_pre));
            assert!(max_abs_diff(&got_pre, ref_pre) < 5e-2);
            for (i, &t) in dec_toks.iter().enumerate() {
                let l = model
                    .decode_batch(&[DecodeStep {
                        session: s,
                        token: t,
                    }])
                    .expect("decode suffix");
                let r = read_row(&l, 0);
                assert_eq!(
                    r, chunk_dec[i],
                    "resumed suffix decode must be bit-exact to cold chunked decode"
                );
                assert_eq!(argmax_of(&r), argmax_of(&ref_dec[i]));
            }
            model.close_session(s).expect("close suffix");
        }

        // 4. Abliteration isolation: ablat=on session MUST NOT hit ablat=off cache,
        //    then repeating ablat=on MUST hit its OWN ablat=on cache bit-exact!
        let sa1 = model.open_session().expect("sa1");
        model.set_session_abliteration(sa1, true).expect("ablat on");
        assert!(
            model
                .kv_resume(sa1, &prompt_a)
                .expect("resume ablat cold")
                .is_none(),
            "ablat=on must never hit ablat=off entry"
        );
        let ablat_p1 = {
            let l = model.prefill_last(sa1, &prompt_a).expect("prefill ablat");
            read_row(&l, 0)
        };
        assert_eq!(argmax_of(&ablat_p1), argmax_of(&ref_a_ablat_pre));
        assert!(max_abs_diff(&ablat_p1, &ref_a_ablat_pre) < 1e-4);
        model.close_session(sa1).expect("close sa1");

        let sa2 = model.open_session().expect("sa2");
        model
            .set_session_abliteration(sa2, true)
            .expect("ablat on 2");
        let ablat_hit = {
            let info = model
                .kv_resume(sa2, &prompt_a)
                .expect("resume ablat hit")
                .expect("ablat=on repeat must hit");
            assert_eq!(info.tokens_reused, prompt_a.len() as u32);
            read_row(info.frontier_logits.as_ref().expect("logits"), 0)
        };
        assert_eq!(ablat_hit, ablat_p1, "ablat=on exact hit must be bit-exact");
        for (i, &t) in dec_toks.iter().enumerate() {
            let l = model
                .decode_batch(&[DecodeStep {
                    session: sa2,
                    token: t,
                }])
                .expect("decode sa2");
            assert_eq!(argmax_of(&read_row(&l, 0)), argmax_of(&ref_a_ablat_dec[i]));
        }
        model.close_session(sa2).expect("close sa2");

        // 5. Concurrent C=4 batched prefill + decode mixing resumed and cold sessions.
        let mut sids = Vec::new();
        for _ in 0..4 {
            sids.push(model.open_session().expect("c4 open"));
        }
        let c4_prompts = [&prompt_b, &prompt_c, &prompt_b, &prompt_c];
        let mut tails = Vec::new();
        for (idx, &sid) in sids.iter().enumerate() {
            let info = model
                .kv_resume(sid, c4_prompts[idx])
                .expect("c4 resume")
                .expect("c4 must hit");
            assert!(info.tokens_reused >= 24);
            tails.push(if (info.tokens_reused as usize) < c4_prompts[idx].len() {
                &c4_prompts[idx][info.tokens_reused as usize..]
            } else {
                &[][..]
            });
        }
        // Create 4 fresh divergent prompts sharing `prefix` (24) so all 4 run `prefill_last_many`!
        for &sid in &sids {
            model.close_session(sid).expect("close");
        }
        sids.clear();
        let c4_div: Vec<Vec<TokenId>> = (0u32..4)
            .map(|k| {
                let mut p = prefix.clone();
                p.extend((150 + k * 10..156 + k * 10).map(TokenId::new));
                p
            })
            .collect();
        for p in &c4_div {
            let s = model.open_session().expect("c4 div open");
            let info = model
                .kv_resume(s, p)
                .expect("c4 div resume")
                .expect("hit 24");
            assert_eq!(info.tokens_reused, 24);
            sids.push(s);
        }
        let runs: Vec<PromptRun<'_>> = sids
            .iter()
            .zip(&c4_div)
            .map(|(&session, p)| PromptRun {
                session,
                tokens: &p[24..],
            })
            .collect();
        let c4_logits = model
            .prefill_last_many(&runs)
            .expect("prefill_last_many C=4");
        assert_eq!(c4_logits.rows(), 4);
        let c4_steps: Vec<DecodeStep> = sids
            .iter()
            .map(|&session| DecodeStep {
                session,
                token: dec_toks[0],
            })
            .collect();
        let _ = model.decode_batch(&c4_steps).expect("decode_batch C=4");
        for &sid in &sids {
            let _ = model.kv_save(sid, Reason::Continued).expect("kv_save");
            model.close_session(sid).expect("close c4");
        }

        // Pump & drain to disk, then close model.
        let _ = model.kv_pump(u64::MAX).expect("pump");
        assert!(model.kv_drain(Duration::from_secs(5)), "drain must finish");
        let stats = model.kv_cache_stats().expect("stats");
        assert!(stats.resumes_tree >= 5);
        assert!(stats.disk.as_ref().expect("disk").entries >= 2);
        model.teardown().expect("td spec_k=0");

        // 6. Process restart: reload model pointing at SAME `kv_dir` -> must hit DISK!
        let cfg2 = NemoChonkConfig::from_dir(&ckpt_dir).expect("cfg2");
        let mut reloaded = NemoChonkModel::load_with_cache_opts(
            Arc::clone(&backend),
            &ckpt_dir,
            cfg2,
            512,
            0,
            Residency::Resident,
            NemoChonkCacheOpts {
                pool_pages: 16,
                ckpt_slots: 8,
            },
        )
        .expect("reload");
        reloaded
            .load_runtime_abliteration(&edit_a, false)
            .expect("load edit_a reload");
        reloaded
            .kv_enable(&make_disk_cfg(&kv_dir, 16, 64))
            .expect("kv_enable reload");

        let sr = reloaded.open_session().expect("sr");
        let disk_pre = {
            let info = reloaded
                .kv_resume(sr, &prompt_a)
                .expect("disk resume a")
                .expect("must hit disk after reload");
            assert_eq!(info.source, ResumeSource::Disk);
            assert_eq!(info.tokens_reused, prompt_a.len() as u32);
            read_row(info.frontier_logits.as_ref().expect("disk logits"), 0)
        };
        assert_eq!(
            disk_pre, p1,
            "disk resume logits must be bit-exact across restart"
        );
        reloaded.close_session(sr).expect("close sr");

        // Verify edit_b does NOT hit edit_a's disk entry!
        reloaded
            .load_runtime_abliteration(&edit_b, false)
            .expect("swap to edit_b");
        let seb = reloaded.open_session().expect("seb");
        reloaded
            .set_session_abliteration(seb, true)
            .expect("ablat edit_b");
        assert!(
            reloaded
                .kv_resume(seb, &prompt_a)
                .expect("resume edit_b")
                .is_none(),
            "distinct abliteration edit_b must never reuse edit_a's disk checkpoint"
        );
        reloaded.close_session(seb).expect("close seb");
        reloaded.teardown().expect("td reload");
    }

    // ── B. spec_k = 3: MTP KV + indexer + pending_h + speculative verify/settle rollback across resume & disk restart ──
    {
        let kv_mtp_dir = root.join("kv_mtp");
        std::fs::create_dir_all(&kv_mtp_dir).expect("mkdir kv_mtp");
        let cfg = NemoChonkConfig::from_dir(&ckpt_dir).expect("cfg mtp");

        // Pure cold spec_k=3 reference (prompt_a + verify_block + settle_block + second verify_block).
        let mut ref_m = NemoChonkModel::load_with_cache_opts(
            Arc::clone(&backend),
            &ckpt_dir,
            cfg.clone(),
            512,
            3,
            Residency::Resident,
            NemoChonkCacheOpts {
                pool_pages: 16,
                ckpt_slots: 0,
            },
        )
        .expect("load ref spec_k=3");
        let s_ref = ref_m.open_session().expect("s_ref");
        let ref_pre = {
            let l = ref_m.prefill_last(s_ref, &prompt_a).expect("ref prefill");
            read_row(&l, 0)
        };
        let first_tok = TokenId::new(argmax_of(&ref_pre));
        let hint = DraftHint::greedy();
        let vb1_ref = ref_m
            .verify_block(s_ref, first_tok, hint, &[])
            .expect("ref vb1")
            .expect("some vb1");
        let drafts1_ref = vb1_ref.drafts.clone();
        // Settle with partial acceptance (accepted = 1 out of 3 -> exercises GDP rollback!).
        ref_m.settle_block(s_ref, vb1_ref, 1).expect("ref settle 1");
        let next_first = drafts1_ref[1];
        let vb2_ref = ref_m
            .verify_block(s_ref, next_first, hint, &[])
            .expect("ref vb2")
            .expect("some vb2");
        let drafts2_ref = vb2_ref.drafts.clone();
        ref_m.settle_block(s_ref, vb2_ref, 0).expect("ref settle 2");
        ref_m.close_session(s_ref).expect("close ref");
        ref_m.teardown().expect("td ref");

        // Now run with spec_k=3 + disk tier -> verify exact resume preserves MTP drafts & rollback bit-exact!
        let mut m = NemoChonkModel::load_with_cache_opts(
            Arc::clone(&backend),
            &ckpt_dir,
            cfg.clone(),
            512,
            3,
            Residency::Resident,
            NemoChonkCacheOpts {
                pool_pages: 16,
                ckpt_slots: 8,
            },
        )
        .expect("load cached spec_k=3");
        // Verify spec_k=3 does NOT reuse spec_k=0's directory (`kv_dir`)!
        m.kv_enable(&make_disk_cfg(&kv_dir, 16, 64))
            .expect("enable on spec_k=0 dir");
        let s_cross = m.open_session().expect("s_cross");
        assert!(
            m.kv_resume(s_cross, &prompt_a)
                .expect("cross spec_k")
                .is_none(),
            "spec_k=3 must never reuse a spec_k=0 checkpoint from the same directory"
        );
        m.close_session(s_cross).expect("close cross");
        m.teardown().expect("td cross");

        // Fresh spec_k=3 instance on `kv_mtp_dir`.
        let mut m = NemoChonkModel::load_with_cache_opts(
            Arc::clone(&backend),
            &ckpt_dir,
            cfg.clone(),
            512,
            3,
            Residency::Resident,
            NemoChonkCacheOpts {
                pool_pages: 16,
                ckpt_slots: 8,
            },
        )
        .expect("load spec_k=3");
        m.kv_enable(&make_disk_cfg(&kv_mtp_dir, 16, 64))
            .expect("kv_enable mtp");
        let s1 = m.open_session().expect("mtp s1");
        let _ = m.prefill_last(s1, &prompt_a).expect("mtp prefill");
        let vb1 = m
            .verify_block(s1, first_tok, hint, &[])
            .expect("vb1")
            .expect("some");
        assert_eq!(vb1.drafts, drafts1_ref);
        m.settle_block(s1, vb1, 1).expect("settle 1");
        // Save post-settle (after partial-acceptance GDP rollback!) to disk!
        let saved = m
            .kv_save(s1, Reason::Continued)
            .expect("kv_save post-settle");
        assert!(saved.stored().is_some());
        m.close_session(s1).expect("close mtp s1");
        let _ = m.kv_pump(u64::MAX).expect("pump mtp");
        assert!(m.kv_drain(Duration::from_secs(5)), "drain mtp");
        m.teardown().expect("td mtp 1");

        // Reload spec_k=3 and resume BOTH `prompt_a` (exact prefill hit) AND
        // `prompt_a + [first_tok, drafts1_ref[0]]` (post-rollback settled hit from disk)!
        let mut m2 = NemoChonkModel::load_with_cache_opts(
            Arc::clone(&backend),
            &ckpt_dir,
            cfg,
            512,
            3,
            Residency::Resident,
            NemoChonkCacheOpts {
                pool_pages: 16,
                ckpt_slots: 8,
            },
        )
        .expect("reload spec_k=3");
        m2.kv_enable(&make_disk_cfg(&kv_mtp_dir, 16, 64))
            .expect("enable mtp 2");

        // 1. Exact prompt_a disk hit -> MTP drafts must match cold ref BIT-EXACT!
        let s_hit = m2.open_session().expect("s_hit");
        let info = m2
            .kv_resume(s_hit, &prompt_a)
            .expect("resume mtp a")
            .expect("hit mtp a");
        assert_eq!(info.source, ResumeSource::Disk);
        assert_eq!(info.tokens_reused, prompt_a.len() as u32);
        let vb_hit = m2
            .verify_block(s_hit, first_tok, hint, &[])
            .expect("vb hit")
            .expect("some");
        assert_eq!(
            vb_hit.drafts, drafts1_ref,
            "resumed MTP drafts must match cold reference bit-exact"
        );
        m2.settle_block(s_hit, vb_hit, 1).expect("settle hit");
        m2.close_session(s_hit).expect("close s_hit");

        // 2. Post-rollback settled disk hit -> next speculative round drafts must match cold ref!
        let mut post_settle_path = prompt_a.clone();
        post_settle_path.push(first_tok);
        post_settle_path.push(drafts1_ref[0]);
        let mut extended = post_settle_path.clone();
        extended.push(next_first);
        let s_roll = m2.open_session().expect("s_roll");
        let info_r = m2
            .kv_resume(s_roll, &extended)
            .expect("resume post-rollback")
            .expect("hit post-rollback");
        assert_eq!(info_r.tokens_reused, post_settle_path.len() as u32);
        let vb2_hit = m2
            .verify_block(s_roll, next_first, hint, &[])
            .expect("vb2 hit")
            .expect("some");
        assert_eq!(
            vb2_hit.drafts, drafts2_ref,
            "post-rollback resumed MTP drafts must match cold reference bit-exact"
        );
        m2.settle_block(s_roll, vb2_hit, 0).expect("settle vb2");
        m2.close_session(s_roll).expect("close s_roll");

        // 3. C=2 batched `verify_blocks` / `settle_blocks` after resume!
        let sb1 = m2.open_session().expect("sb1");
        let sb2 = m2.open_session().expect("sb2");
        assert!(m2.kv_resume(sb1, &prompt_a).expect("sb1").is_some());
        assert!(m2.kv_resume(sb2, &prompt_a).expect("sb2").is_some());
        let vbs = m2
            .verify_blocks(&[
                BlockStep {
                    session: sb1,
                    first: first_tok,
                    hint,
                    proposal: &[],
                },
                BlockStep {
                    session: sb2,
                    first: first_tok,
                    hint,
                    proposal: &[],
                },
            ])
            .expect("verify_blocks C=2")
            .expect("some");
        assert_eq!(vbs[0].drafts, drafts1_ref);
        assert_eq!(vbs[1].drafts, drafts1_ref);
        m2.settle_blocks(&[
            KeptDrafts {
                session: sb1,
                accepted: 1,
            },
            KeptDrafts {
                session: sb2,
                accepted: 2,
            },
        ])
        .expect("settle_blocks C=2");
        m2.close_session(sb1).expect("close sb1");
        m2.close_session(sb2).expect("close sb2");
        m2.teardown().expect("td mtp 2");
    }

    // ── F. 2D grid-broken media prefix caching: exact hit, same-image new-question, diff-image isolation ──
    {
        use shiso_core::media::{
            MediaDigest, MediaKey, MediaModel as _, MediaSpan, PadTokens, VisionGrid, VisionPrefill,
        };
        use shiso_engine::SaveOutcome;

        let cfg = NemoChonkConfig::from_dir(&ckpt_dir).expect("cfg");
        let mut cold_ref = NemoChonkModel::load_with_cache_opts(
            Arc::clone(&backend),
            &ckpt_dir,
            cfg.clone(),
            512,
            0,
            Residency::Resident,
            NemoChonkCacheOpts {
                pool_pages: 16,
                ckpt_slots: 0,
            },
        )
        .expect("load cold media ref");

        let media_disk_dir = root.join("disk_media");
        let mut cached = NemoChonkModel::load_with_cache_opts(
            Arc::clone(&backend),
            &ckpt_dir,
            cfg,
            512,
            0,
            Residency::Resident,
            NemoChonkCacheOpts {
                pool_pages: 32,
                ckpt_slots: 8,
            },
        )
        .expect("load cached media model");
        cached
            .kv_enable(&make_disk_cfg(&media_disk_dir, 8, 64))
            .expect("kv_enable media");

        // 2x3 image rendered with NemoChonk 2D grid breaks:
        // [IMG, IMG, IMG, IMG_BREAK, IMG, IMG, IMG, IMG_END] = 8 tokens for 6 image rows.
        let img_pad = TokenId::new(10);
        let img_break = TokenId::new(12);
        let img_end = TokenId::new(13);
        let grid = VisionGrid::new(1, 2, 3);
        let pads = PadTokens::new(Some(img_pad), None);
        let sys_lead: Vec<TokenId> = (20u32..32).map(TokenId::new).collect(); // 12 tokens
        let img_tokens = [
            img_pad, img_pad, img_pad, img_break, img_pad, img_pad, img_pad, img_end,
        ];
        let q1: Vec<TokenId> = (40u32..48).map(TokenId::new).collect(); // 8 tokens
        let q2: Vec<TokenId> = (60u32..68).map(TokenId::new).collect(); // 8 tokens

        let build_prompt = |tail: &[TokenId]| -> Vec<TokenId> {
            let mut p = sys_lead.clone();
            p.extend_from_slice(&img_tokens);
            p.extend_from_slice(tail);
            p
        };
        let build_key_path = |prompt: &[TokenId], digest: MediaDigest| -> Vec<TokenId> {
            let mut path = prompt.to_vec();
            let start = sys_lead.len();
            let end = start + img_tokens.len();
            for (k, slot) in path[start..end].iter_mut().enumerate() {
                *slot = digest.key_id(k as u32);
            }
            path
        };

        let span = MediaSpan::with_len(sys_lead.len() as u32, grid, img_tokens.len() as u32);
        let digest_a = MediaDigest::new([0xAA; 32]);
        let digest_b = MediaDigest::new([0xBB; 32]);

        let make_vis_buf = |seed: f32| {
            let vals: Vec<f32> = (0..(6 * dim))
                .map(|i| seed + ((i % 17) as f32) * 0.02)
                .collect();
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            let buf = shiso_core::alloc(&backend, bytes.len() as u64).expect("alloc vis");
            backend.copy_h2d(buf.view(), &bytes).expect("h2d vis");
            buf
        };
        let vis_a = make_vis_buf(0.15);
        let vis_b = make_vis_buf(-0.35);
        let grids = [grid];

        let p_a1 = build_prompt(&q1);
        let p_a2 = build_prompt(&q2);
        let key_a1 = build_key_path(&p_a1, digest_a);
        let key_a2 = build_key_path(&p_a2, digest_a);
        let key_b1 = build_key_path(&p_a1, digest_b);

        // Cold references for (img_a, q1), (img_a, q2), and (img_b, q1).
        let run_cold = |m: &mut NemoChonkModel, prompt: &[TokenId], vis: &shiso_core::DeviceBuffer| {
            let s = m.open_session().expect("cold open");
            let prefill =
                VisionPrefill::new(vis.view(), &grids, pads, dim as u32).expect("prefill");
            let logits = m.prefill_media(s, prompt, &prefill).expect("cold pm");
            let row = read_row(&logits, 0);
            m.close_session(s).expect("cold close");
            row
        };
        let ref_a1 = run_cold(&mut cold_ref, &p_a1, &vis_a);
        let ref_a2 = run_cold(&mut cold_ref, &p_a2, &vis_a);
        let ref_b1 = run_cold(&mut cold_ref, &p_a1, &vis_b);

        // 1. Cold cached prefill_media with keyed 2D grid-broken image A + q1.
        let s1 = cached.open_session().expect("s1");
        cached
            .kv_set_media_key(s1, &p_a1, MediaKey::new(&key_a1, &[span]).expect("key_a1"))
            .expect("set key_a1");
        assert!(cached.kv_resume(s1, &p_a1).expect("cold res").is_none());
        let prefill_a = VisionPrefill::new(vis_a.view(), &grids, pads, dim as u32).expect("pa");
        let l1 = cached.prefill_media(s1, &p_a1, &prefill_a).expect("pm s1");
        let row_s1 = read_row(&l1, 0);
        assert_eq!(argmax_of(&row_s1), argmax_of(&ref_a1));
        let save_out = cached.kv_save(s1, Reason::Cold).expect("kv_save s1");
        assert!(
            !matches!(save_out, SaveOutcome::CarriesMedia),
            "keyed grid-broken media session must persist: {save_out:?}"
        );
        cached.close_session(s1).expect("close s1");

        // 2. Exact repeat of (img_a, q1) -> 100% cache hit with matching logits!
        let s2 = cached.open_session().expect("s2");
        cached
            .kv_set_media_key(s2, &p_a1, MediaKey::new(&key_a1, &[span]).expect("key_a1"))
            .expect("set key_a1 s2");
        let info2 = cached
            .kv_resume(s2, &p_a1)
            .expect("res s2")
            .expect("exact hit s2");
        assert_eq!(info2.tokens_reused, p_a1.len() as u32);
        let row_s2 = read_row(info2.frontier_logits.as_ref().expect("logits s2"), 0);
        assert_eq!(row_s2, row_s1, "exact media cache hit must match bit-exact");
        cached.close_session(s2).expect("close s2");

        // 3. Same image A + DIFFERENT question q2 -> resumes right at span.end() (skips vision + image prefill!)
        let s3 = cached.open_session().expect("s3");
        cached
            .kv_set_media_key(s3, &p_a2, MediaKey::new(&key_a2, &[span]).expect("key_a2"))
            .expect("set key_a2 s3");
        let reused3 = cached
            .kv_resume(s3, &p_a2)
            .expect("res s3")
            .expect("same-image hit s3")
            .tokens_reused;
        assert_eq!(
            reused3,
            span.end(),
            "same image + new question must resume at span.end()"
        );
        let l3 = cached
            .prefill_last(s3, &p_a2[reused3 as usize..])
            .expect("tail q2");
        let row_s3 = read_row(&l3, 0);
        let max_diff_a2 = max_abs_diff(&row_s3, &ref_a2);
        assert_eq!(argmax_of(&row_s3), argmax_of(&ref_a2));
        assert!(
            max_diff_a2 < 6e-2,
            "resumed same-image + new-question logits must match cold ref (max_diff={max_diff_a2})"
        );
        cached.close_session(s3).expect("close s3");

        // 4. DIFFERENT image B + same system prompt -> stops at span.start(), NEVER reuses image A!
        let s4 = cached.open_session().expect("s4");
        cached
            .kv_set_media_key(s4, &p_a1, MediaKey::new(&key_b1, &[span]).expect("key_b1"))
            .expect("set key_b1 s4");
        let reused4 = cached
            .kv_resume(s4, &p_a1)
            .expect("res s4")
            .expect("system prefix hit s4")
            .tokens_reused;
        assert_eq!(
            reused4,
            span.start(),
            "different image must stop at span.start(), never past image A"
        );
        let prefill_b = VisionPrefill::new(vis_b.view(), &grids, pads, dim as u32).expect("pb");
        let l4 = cached
            .prefill_media(s4, &p_a1[reused4 as usize..], &prefill_b)
            .expect("pm tail b");
        let row_s4 = read_row(&l4, 0);
        let max_diff_b1 = max_abs_diff(&row_s4, &ref_b1);
        assert_eq!(argmax_of(&row_s4), argmax_of(&ref_b1));
        assert!(
            max_diff_b1 < 6e-2,
            "resumed system + different-image logits must match cold ref (max_diff={max_diff_b1})"
        );
        assert!(
            max_abs_diff(&row_s4, &ref_a1) > 1e-2,
            "different image B must not produce image A logits"
        );
        cached.close_session(s4).expect("close s4");

        // 5. Unkeyed media prompt must NEVER be persisted.
        let s5 = cached.open_session().expect("s5");
        cached
            .prefill_media(s5, &p_a1, &prefill_a)
            .expect("unkeyed pm");
        let unkeyed_save = cached.kv_save(s5, Reason::Cold).expect("unkeyed save");
        assert!(matches!(unkeyed_save, SaveOutcome::CarriesMedia));
        cached.close_session(s5).expect("close s5");

        cached.teardown().expect("td media cached");
        cold_ref.teardown().expect("td media cold");
    }

    let _ = std::fs::remove_dir_all(&root);
}
