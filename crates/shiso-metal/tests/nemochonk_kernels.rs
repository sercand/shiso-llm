//! Metal's run of the shared `nemochonk` module cases.

use std::sync::Arc;

use shiso_core::{Backend, KernelRef};
use shiso_kerneltest::Gpu;
use shiso_kerneltest::nemochonk;
use shiso_metal::MetalBackend;

fn open_gpu() -> Gpu {
    let metal = MetalBackend::new().expect("Metal device and kernel library required");
    let device: Arc<dyn Backend> = metal.clone();
    Gpu::new(device, Box::new(metal))
}

#[test]
#[ignore = "requires a Metal device"]
fn every_nemochonk_entry_resolves_as_a_pipeline() {
    let gpu = open_gpu();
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
            #[ignore = "requires a Metal device"]
            fn $name() {
                let gpu = open_gpu();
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
