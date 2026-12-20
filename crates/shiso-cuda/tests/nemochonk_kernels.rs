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
    // matching the FP32 PyTorch reference) and verify tight FP32 parity on every step.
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
