# Test vectors

Fixtures the engine is held to. This directory is **gitignored** - nothing here
is committed. It is kept on a working machine because several of these files
cannot be regenerated without hardware or an upstream build that is not always
at hand, and the smoke tests want them.

## Layout

| Directory | What lives there |
|---|---|
| `goldens/` | **Regression locks.** Captured on this machine by the implementation that replays them. They prove today's build answers what yesterday's did; they prove nothing about correctness. |
| `references/` | **Independent references.** Captured from an implementation that shares no kernel with this one - llama.cpp, `mlx-lm`, `transformers`. These are the only fixtures here that can show this port is *wrong*. |
| `vision/` | Vision-tower references and the end-to-end media regression locks. |
| `loader/` | Checkpoint documents read verbatim: `config.json`, quant configs, layouts, manifests. No model behaviour in them. |
| `prompts/` | The prompt corpus. Plain user text, model-agnostic, shared by every `.vec`. |
| `grammar-samples/` | **Parser conformance only.** Synthetic numbers, no model behind them, never replayed. |

A `.vec` names its prompt file relative to its own directory, so fixtures under
a subdirectory spell it `../prompts/<name>`. The recorded `prompts_digest` is
taken over the prompt *contents*, not the path, so moving a fixture between
directories does not invalidate it.

## The files

| File | What it is |
|---|---|
| `goldens/qwen35-local-golden.vec` | **Regression lock.** Top-64 logits at five frontiers, captured on this machine by the implementation that replays it. |
| `goldens/qwen35-local-golden.skeleton.vec` | The capture request the golden was filled from: the five cases, no recorded entries. |
| `goldens/qwen35-greedy-64.json` | The greedy token-sequence lock. Owned by the decode test; the parity lane reads it, never writes it. |
| `references/qwen35-reference-golden.vec` | **Independent reference.** Top-64 log-probabilities at the same five frontiers, captured from upstream llama.cpp commit `c6824a9` on the GB10. This family declares no `bos_token`, so there is no leading token and a replay prepends none. Replayed at `FLOOR` with top-1 asserted exactly; `REFERENCE` is printed and not asserted, and the reason and the numbers are on the case in `crates/shiso-bench/tests/parity.rs`. |
| `references/qwen35-reference-greedy-64.json` | The greedy token-sequence lock for Qwen 3.5, captured from llama.cpp. Sixty-four argmaxes after the first prompt. This port agrees with all sixty-four. |
| `references/gemma4-reference-golden.vec` | **Independent reference.** Top-64 log-probabilities at five frontiers, captured from upstream llama.cpp commit `c6824a9` on this machine's own Metal device, with the model's own leading `<bos>`. |
| `references/gemma4-greedy-64.json` | The greedy token-sequence lock for Gemma 4, also captured from llama.cpp. Sixty-four argmaxes after the first prompt, same leading token. |
| `references/gemma4-mlx-golden.vec` | **Independent reference.** Top-64 log-probabilities at five frontiers, captured from `mlx-lm` on this machine's own Metal device. Graded at the `MLX_REFERENCE` budget, not `REFERENCE`: `mlx-lm` carries its activations in `bfloat16` and this port carries them in `f32`, which costs about 0.18 nats over forty-two layers whatever the kernels do. The same container against llama.cpp meets `REFERENCE` at 0.011. |
| `references/gemma4-mlx-greedy-64.json` | The greedy token-sequence lock for Gemma 4 MLX, captured from `mlx-lm`. |
| `references/qwen38-27b-mlx-f32-golden.vec` | **Independent reference.** Top-64 log-probabilities at the five frontiers the 4B references use, from `mlx-lm` 0.31.3 / MLX 0.31.2 over `Vontra/Qwen3.8-27B-MLX-4bit` (rev `70ae7fa`) with its activations cast to `float32`, captured by `scripts/reference/mlx_logit_vectors.py --f32` on an M1 Max. Replayed by `crates/shiso-bench/tests/parity_qwen38.rs`: the three short frontiers at `REFERENCE` (measured 0.013-0.037 nats), the two long ones at `FLOOR` with `REFERENCE` printed (measured 0.092 and 0.158). |
| `references/qwen38-27b-mlx-f32-greedy-64.json` | The greedy lock of the same capture: 64 argmaxes after the first prompt. This port agrees with all 64. |
| `references/qwen38-27b-mlx-golden.vec`, `references/qwen38-27b-mlx-greedy-64.json` | **Independent reference.** The same capture at `mlx-lm`'s default `bfloat16` activations. Graded at `FLOOR` only: `mlx-lm` in `bfloat16` sits 0.59 nats from itself in `float32` on `long_code_audit`, which is this port's whole distance from it there. |
| `references/qwen38-27b-dflash2-block.json` | **Independent reference.** The DFlash2 block drafter (`z-lab/Qwen3.8-27B-DFlash2` rev `50307d4`, quantized to 4-bit groups of 64 by MLX) over mlx-lm's 27B target, both in `float32`: per prompt, the target's first pick, the drafter's first block and its greedy acceptance over 64 tokens (4.85 and 4.60 tokens a round). Captured by `scripts/reference/block_draft_reference.py`. Replayed by `crates/shiso-models/tests/qwen38_block_draft.rs`, which also holds speculative decoding to serial decoding id for id. |
| `references/bonsai27b-pq2_0-llama-golden.vec`, `references/bonsai27b-ptq1_0-llama-golden.vec` | **Independent reference.** Top-64 log-probabilities at the same five frontiers over `prism-ml/Ternary-Bonsai-2-27B-gguf` (rev `b072e1d`), PQ2_0 and PTQ1_0, from the vendor's own llama.cpp fork (PrismML-Eng/llama.cpp `prism` commit `2459f68`) built for Metal on an M1 Max, captured by `scripts/reference/llama_server_vec.py`, which sends the ids this tokenizer produces (identical to the Qwen3.8-27B references' ids, digests checked). The two captures agree with each other to about 5e-6 nats. Replayed by `crates/shiso-bench/tests/parity_bonsai.rs` against both GGUFs and the MLX re-encoding. |
| `references/saluki27b-iq2_mix-llama-golden.vec` | **Independent reference.** Top-64 log-probabilities at the same five frontiers over `ConwayResearch/Underdog-Saluki-27B-1.0` (rev `1336c0b`) `Underdog-Saluki-27B-1.0-IQ2-mix.gguf` (sha256 `4a673518b11b1c4445f9b9a9d3c40356f5ba39f6a6260dcb25f3fbfd475d9efb`), the GSQ-RCO mixed i-quant export of the Qwen3.8-27B geometry (nine block formats, IQ1_M embeddings, IQ3_S output head), from upstream llama.cpp (`main` commit `3d65c90`) built for Metal on an M1 Max, captured by `scripts/reference/llama_server_vec.py` with the `Qwen/Qwen3.8-27B` tokenizer (the Bonsai captures' file, digest `ce3f4653fe1911fb`; ids identical to the Qwen3.8-27B references', digests checked). Replayed by `crates/shiso-bench/tests/parity_saluki.rs`: all five frontiers at `FLOOR` with top-1 asserted, the three short ones also at `REFERENCE` (measured 0.003-0.019 nats, the two long ones 0.006-0.012 and inside it too). |
| `references/nemotron-h-30b-mlx-f32-golden.vec` | **Independent reference.** Top-64 log-probabilities at the same five prompts, at the frontiers this family's tokenizer gives them (17, 18, 23, 3420 and 3956 tokens), from `mlx-lm` 0.31.3 / MLX 0.31.2 over `Vontra/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit` (rev `8bbcb5b`) with its activations cast to `float32`, captured by `scripts/reference/mlx_logit_vectors.py --f32` on an M1 Max. Replayed by `crates/shiso-bench/tests/parity_nemotron_h.rs`: the three short frontiers at `REFERENCE` (measured 0.001-0.009 nats), the two long ones at `FLOOR` with `REFERENCE` printed (measured 0.044 and 0.014, both inside it). |
| `references/nemotron-h-30b-mlx-f32-greedy-64.json` | The greedy lock of the same capture: 64 argmaxes after the first prompt. This port agrees with all 64. |
| `references/nemotron-h-30b-mlx-golden.vec` | **Independent reference.** The same capture at `mlx-lm`'s default `bfloat16` activations. Graded at `FLOOR` on the short frontiers only: on `long_memory_archive` `mlx-lm` in `bfloat16` answers token 13 where `mlx-lm` in `float32` and this port both answer 11. |
| `references/qwen35moe-reference-logits.json` | **Independent reference.** The last row's logit bounds, argmax and top-16, from `transformers` 5.16.1's own `qwen3_5_moe` forward over eight token ids, captured by `scripts/qwen35moe_reference.py`. It reads the checkpoint's *native* head layout where the engine permutes the weights at load and indexes them the other way, so an agreement is evidence about both. Replayed by `crates/shiso-cuda/tests/q35moe_load.rs` at a budget of 0.1 of a logit; measured worst divergence 0.0786. |
| `references/chat/qwen4exp/*` | **Independent reference.** Chat-template renders for the sparse family: each `<case>.request.json` holds a wire body (OpenAI or Anthropic) and, in its `hf` block, the conversation the official serving path would hand the template. `<case>.txt` and `<case>.ids` are what `transformers` 5.16.1's own `apply_chat_template` and tokenizer produced for it from the checkpoint's sidecar, written by `scripts/reference/render_chat_fixtures.py`, which refuses to overwrite. A case with `expected_from` shares another case's output. Replayed byte for byte by `crates/shiso-server/tests/chat_parity_qwen4exp.rs` when `SHISO_TEST_SIDECAR_QWEN4EXP` names the sidecar. |
| `references/audio/clips/*.wav`, `references/audio/clips/manifest.json` | Public speech clips (source URL and sha256 in the manifest), cut to 30 s and converted once to 16 kHz mono PCM16, plus `speech-en-odd` (the first 176641 samples of `speech-en`), whose length is not a multiple of the 128-sample padding unit so the left-padded valid-frame mask meets a boundary, and `two-speakers` (spans of `speech-en` and `weather-es` joined in the order the manifest lists), two real voices with a known turn order. Inputs to every audio reference. |
| `references/audio/mel-<clip>-{centred,left-padded}.{json,f32}` | **Independent reference.** Log-mel features from `transformers` 5.18.0.dev0's own feature extractors (the Nemotron 3.5 ASR checkpoint's and Gemma 4's), captured by `scripts/reference/audio_reference.py mel`. Replayed by `crates/shiso-audio/tests/mel_reference.rs` at the budgets recorded there; measured worst 4.6e-4 (centred) and 2.8e-5 (left-padded) log units. |
| `references/audio/asr-<clip>-r<R>-<lang>.json`, `asr-<clip>-r<R>-encoder.f32`, `asr-<clip>-r<R>-<lang>-projected.f32` | **Independent reference.** The Nemotron 3.5 ASR checkpoint run by `transformers` 5.18.0.dev0 in f32 (`get_audio_features` and `generate`) at lookahead R in {13, 3}, with the auto prompt and the clip's own language: greedy token ids, their encoder frames, the decoded text (special tokens kept), the full encoder output `[frames][1024]` and the prompt-fused projection `[frames][640]`. Captured by `scripts/reference/audio_reference.py asr`. |
| `references/audio/gemma-<clip>.json`, `gemma-<clip>-tower.f32`, `gemma-<clip>-embedded.f32` | **Independent reference.** `transformers` 5.18.0.dev0's own `Gemma4AudioModel` (sdpa attention; the eager path inverts its mask) running the MLX checkpoint's bf16 audio-tower weights, over the Gemma 4 feature extractor's mel: the tower output `[tokens][1536]` and the multimodal embedder's output `[tokens][2560]` (its 4-bit projection dequantised), valid audio tokens only. Captured by `scripts/reference/audio_reference.py gemma`. |
| `references/audio/diar-<clip>.json`, `diar-<clip>-probs.f32`, `diar-<clip>-embeds.f32`, `diar-<clip>-step0.f32` | **Independent reference.** Nemotron-3-Diarization run by `transformers` 5.18.0.dev0 in f32 in its offline mode over the ASR extractor's mel: per-10 ms speaker probabilities `[mel frames][8]`, the stacked-feature projections `[encoder frames][512]`, the encoder output of the first offline step, and the probabilities' segments at 0.5. Captured by `scripts/reference/audio_reference.py diar`. |
| `references/audio/qwen3asr-context-prompt.json` | **Independent reference.** The Qwen3-ASR checkpoint's own chat template and byte-level BPE tokenizer, rendering and tokenizing a fixed `CONTEXT` string (a system turn plus one audio item) with no model weights loaded: `qwen_asr`'s own `_build_text_prompt` over a `transformers.AutoProcessor`/`AutoTokenizer` built from the checkpoint's tokenizer sidecar alone. `context` is `qwen3_asr::context::wording`'s own output for a matching prompt and keywords; `context_ids` are the ids of its system turn and `ids` the whole rendered prompt around its one `<\|audio_pad\|>`. Captured by `scripts/reference/qwen3_asr_reference.py --context-prompt-only --tokenizer <dir>`, which loads no checkpoint. Replayed by `crates/shiso-models/src/qwen3_asr/context_tests.rs` (the checkpoint's own BPE encoder against `context_ids`) and `prompt_tests.rs` (`prompt::ids`'s layout against `ids`). |
| `references/embedding-gemma2/<case>.json`, `manifest.json` | **Independent reference.** The multimodal embedding checkpoint (`google/embeddinggemma-2` rev `914f7f8`) run by `transformers` 5.19.0.dev0's own `EmbeddingGemma2Model` and processor under `sentence-transformers` 6.1.0's `modules.json` pipeline (mean pooling, then L2 normalize), in f32 on the CPU with sdpa attention, captured by `scripts/reference/embedding_gemma2_reference.py`. Seven cases, one input each: four text (`query-northern-lights` 15 tokens with `SearchQuery`, `doc-northern-lights` 20 with `Document`, `plain-multilingual` 10, `code` 184 with `CodeRetrieval`), one image (`image-synthetic` 270 = 266 soft tokens), one audio (`audio-speech` 10 s, 254 = 250 soft tokens) and one video (`video-synthetic`, 4 frames sampled at 1 fps, 130 soft tokens each, 530 tokens). Each JSON holds the rendered text, the full `input_ids` (with `<bos>`, `<eos>` and the expanded media runs), per-modality counts, the normalized 768-d embedding, the pooled vector before normalizing, and the 128/256/512 truncated-and-renormalized vectors. Each embedding is produced by `SentenceTransformer.encode` and again by the model's direct forward pooled in the script; the two agree to 0 here. The eager attention path is not used: the audio tower's inverts its mask (cosine 0.75 against sdpa on audio; the other cases agree to 2.5e-7). Only a subset of the capture is kept: the script also writes a 1513-token case, an interleaved image case, a 30 s audio case, per-token hidden states and tower intermediates, which are left out to keep the tree small. |
| `references/d1/prompts.json` | **Independent reference.** The d1 decision prompts (`LiquidAI/d1-3B` rev `051bcc4`): for ten cases - yes/no with and without criteria, choices with descriptions, bare underscored labels, single-letter labels and 30 options (two-digit codes), a score, a structured state, no state, and three questions over one state - the text the release's own `prompt.py` renders, its ids from the checkpoint's `tokenizer.json` under `transformers` 5.19.0 (whole for one question; trunk and branches for several, as `runner.py` cuts them), and each question's readout token groups (`readout_ids`). Also the processor's ids for two single-tile pictures, which show the markup: `<\|image_start\|>`, the `<image>` run, `<\|image_end\|>`, back to back. Captured by `scripts/reference/d1_prompt_goldens.py <snapshot> <out>`. Replayed by `crates/shiso-models/src/lfm2/decision_tests.rs` when `SHISO_TEST_TOKENIZER_D1` names that `tokenizer.json`. |
| `references/d1/lfm2-logits.json` | **Independent reference.** Next-token log-probabilities from the d1 checkpoint's own forward (`LiquidAI/d1-3B` rev `051bcc4`, `trust_remote_code`, `transformers` 5.19.0, torch 2.14.1) in float32 on the CPU, captured by `scripts/reference/lfm2_logits_reference.py`, which refuses to overwrite. Six prompts with their ids: a chat turn, the three decision prompts the release's `SystemOne.render` builds for the model card's example (noul, choice, score), and `long_code_audit` / `long_memory_archive` wrapped in a user turn (3850 and 3285 tokens, several prefill chunks). Per prompt, the top-64 of the last row and the readout tokens (`yes`/`Yes`/`YES`, `no`/`No`/`NO`, `A`..`J`, ` A`..` J`, `0`..`9`). Replayed by `crates/shiso-models/tests/lfm2_forward.rs`: the `Q8_0` container agrees on every top-1 with a worst difference of 0.10 nats (0.035-0.07 on the decision prompts); the `Q4_K_M` container agrees on every top-1 at 0.81 nats, which is that export's own rounding (see the next row). |
| `references/clef-llama/reference.json`, `reference-gguf.json`, `<case>[-gguf]-hidden.f32` | **Independent reference.** The Clef checkpoint over a dense llama backbone (`sercand/SmolLM2-135M-Instruct` rev `432f97d`): its `transformers` 5.20.2 `LlamaForCausalLM` (torch 2.14.1, float32 on the CPU) and the release's `JointSchemaHead` (`Cloudflare/clef-flash` rev `f0b7d3c`, float32, the checkpoint's `joint_head.safetensors`), captured by `scripts/reference/clef_llama_reference.py`. Four prompts: a chat turn (42 tokens), `long_code_audit` in a user turn (4535 tokens, several prefill chunks) and two decision records laid out by the release's own `encode_record` (417 and 296 tokens). Per prompt the ids and the top-64 of the last row; per record the spans, every final normalized row and the per-option probabilities. `reference.json` runs the checkpoint's bf16 weights; `reference-gguf.json` runs `SmolLM2-135M-Instruct-clef-Q8_0.gguf`'s own weights dequantized, and the two sit up to 0.42 nats apart, which is the export's rounding. Replayed by `crates/shiso-models/tests/llama_clef.rs`: against the same weights the port is 0.0145 nats from the reference on every prompt and 5.4e-4 in probability on the decision path; against bf16, 0.418 nats and 0.0070; the head alone on the reference's rows, 1.8e-4. |
| `references/d1/lfm2-q4_k_m-llama.json` | **Independent reference.** The same six prompts' ids sent to upstream llama.cpp (`main` commit `3d65c90`, Metal, M1 Max) serving `d1-3B-Q4_K_M.gguf`, captured by `scripts/reference/lfm2_llama_reference.py` with the README's llama.cpp request (`n_probs` 64, temperature 0, no prompt cache). Replayed by `lfm2_forward.rs` against the same container: every top-1 agrees and the worst difference is 0.093 nats, so the port's own error is a tenth of the export's. |
| `references/nemotron_transcribe/<clip>/<preset>/` (kept local, gitignored: 183 MB) | **Independent reference.** NVIDIA's speech runtime for this checkpoint (commit `6a62501`, its bundled GGML at `bd4f514`), run on the CPU of an M4 (24 GB; its Metal path does not fit the 19.7 GB decoder) over `AtomicChat/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF` `AD-IQ4_NL` + `Encoder-F16`, with environment-gated dumps added to a local build only. Clips: `short_en` (the runtime's own `jfk.wav`, 11 s), `meeting_60s` (AMI EN2002c Mix-Headset 120-180 s) and `meeting_10m` (its first 600 s), AMI under CC-BY 4.0; presets `verbatim`, `speakers`, `translate` (German). Per capture: `mel_raw.f32` `[t_mel][128]` (raw log-mel) with `mel_mean.f32` / `mel_inv_std.f32`, `asr_out.f32` `[frames][1280]`, `diar_probs.f32` `[frames][8]`, `fused.f32` `[frames][2688]` (the rows the decoder reads), `n_frames.i32`, `prompt_prefix.i32` / `prompt_suffix.i32` (the ids around the audio rows), `logits0.f32` (first decode step), `picked.txt` (greedy ids, end-of-turn included), `transcript.json` (text and the runtime's own word times) and `instruction.txt`; and, from a second run of the same build with dumps added to its timestamp aligner (transcripts and word times identical to the first), the alignment's inputs: `ctc_text_raw.txt` / `ctc_transcript.txt` (the decoder text, raw and cleaned), `ctc_targets.json` (words, speaker streams and their tokenizer ids), `ctc_columns.i32` (the head classes aligned, blank first), `ctc_logprobs.f32` `[ctc_frames][columns]` (the head's log-probabilities of those classes, rounded to bf16 as the aligner reads them), `ctc_lse.f32` `[ctc_frames]` (the full-vocabulary log-sum-exp), `spk_probs10.f32` `[t_mel][8]` (10 ms speaker activity), `ctc_duration.f64` and `ctc_result.json` (word rows before refinement and rounding, and the speaker mapping). The runtime's CPU path quantizes activations to 8 bits before every quantized multiply, so this port is graded teacher-forced at 0.5 nats rather than bit for bit (`crates/shiso-models/tests/nemotron_h_gguf_metal.rs`). |
| `references/embedding-gemma2/video-synthetic-frames.u8` | **Independent reference.** The four PyAV-decoded rgb24 frames the reference sampled from `video-synthetic.mp4`, `[4][240][320][3]`, so the video case compares the model and not two decoders. |
| `references/birefnet_dynamic/input.png`, `alpha.u8`, `meta.json` | **Independent reference.** The background remover at a picture's own shape: the upstream BiRefNet_dynamic code (`ZhengPeng7/BiRefNet_dynamic` rev `2803060`, `trust_remote_code`, `transformers` 5.24.1, torch 2.15.0) in float32 on the CPU, over a 1500x1000 picture (the idol axolotl pasted on the LFM2 noise picture) read at the port's working size 1472x1024, resized there and back with `F.interpolate(..., bilinear, align_corners=True)`; `alpha.u8` is the matte `[1000][1500]`, `meta.json` the sizes and versions. Captured by `scripts/reference/birefnet_dynamic_reference.py`, which refuses to overwrite. Replayed by `crates/shiso-models/src/idol/device_tests.rs` (`the_native_remover_matches_the_upstream_dynamic_reference`): measured worst 1 level, no pixel off by more than one. |
| `references/embedding-gemma2/image-synthetic.png`, `audio-speech-10s.wav`, `video-synthetic.mp4` | The capture's inputs, generated (a 640x480 gradient with shapes; a 320x240, 8 fps, 4 s H.264 clip of a moving square) or cut from `references/audio/clips/speech-en.wav`, with their sha256 in `manifest.json`. A replay feeds these bytes. |
| `references/qwen_image21/tokenizer.json`, `sigmas.json`, `embed.json`, `rope.json`, `block.json`, `vae.json`, their `.f32` sidecars and `manifest.json` | **Independent reference.** Qwen-Image-2.1-Turbo (`Qwen/Qwen-Image-2.1-Turbo` rev `d65dbc9`) run by diffusers' own `QwenImage21Pipeline` / `QwenImage21Transformer2DModel` / `AutoencoderKLQwenImage21` (git commit `da1d382`, 0.41.0.dev0) and `transformers` 5.19.0's `Qwen3VLProcessor`, in f32 on the CPU over BF16 weights upcast at load, captured by `scripts/reference/qwen_image21_reference.py` (one subcommand per file; the manifest records sha256, shape, dtype, library versions and revisions, and it refuses to overwrite). `tokenizer`: ids for five prompts through the pipeline's own template, `drop_idx` 14, kept ids (literal `<|im_start|>` / `<|image_pad|>` in a prompt become the special ids). `sigmas`: Turbo's eight fixed sigmas (no shift) at 512/1024/2048 px and the base model's dynamic-exponential-shift schedule with `shift_terminal` 0.02 (40 steps at 1024 and 2048, 8 at 512), terminal 0 appended, plus one Euler step. `embed`: the cos-then-sin timestep sinusoid, `temb` and the shared modulation (`[scale, gate]` pairs, no shift) at sigma 1.0, 0.414568, 0.02 and the t = 0 row, and `txt_in` on a seeded input. `rope`: the interleaved-pair table for 10 text tokens and a 4 x 6 latent block, with positions per axis (centred height and width). `block`: a one-layer model (non-block weights plus checkpoint block 0, then block 31, in slot 0) over 20 text tokens and a 4 x 4 target at sigma 0.704534: block input and output, modulation rows, q/k after norm and RoPE for head 0, the model output, on the full block-causal path and the prefix-KV-cache path (extract at sigma 1.0, cached at 0.704534). The two paths agree to 0.0 here, a dense-mask attention to 5e-6, and a 1% perturbed cache moves the output by 0.025 and 0.087, so the zero is not vacuous. `vae`: a seeded 16 x 16 latent (recorded pre- and post-`latents_std`/`latents_mean` denorm) decoded to a 256 x 256 RGBA image in [-1, 1], with `post_quant_conv`, `decoder.conv_in` and mid-block activations. The encoder inputs are seeded random, not real prompt features (scale 1.0), so these lock the transformer's arithmetic, not its output quality. |
| `references/qwen_image21/convrot.json` and sidecars | **Independent reference.** For block 0 `attn.to_q`, `img_mlp.gate_up` and `img_mlp.out`: the official BF16 weights (range-read from the Turbo repo) against the Comfy INT8 convrot weights (`Comfy-Org/Qwen-Image-2.1` rev `a3c1a9e`, `qwen_image_2.1_turbo_int8_convrot.safetensors`), on seeded x of eight rows. `y_bf16 = x W^T`; `y_int8 = rot(x) (q * scale)^T` with `rot` the group-256 normalised Hadamard (kron^4 of the 4 x 4 regular Hadamard, / 16). The rotation is implemented in the script from comfy-kitchen 0.2.37's `_build_hadamard` / `_rotate_activation` because that package has no macOS wheel. Per-row cosine is at least 0.99995 for all three layers (relative L2 error about 0.9%, the INT8 rounding); with the proj rows first instead of the gate rows first in `gate_up` the cosine is -0.001. Also holds the first rows of x, H's first row, the 64 x 64 top-left of q and the first 64 scales, for a loader test. This is evidence the two files are the same checkpoint and the rotation convention is right, not a speed or quality number. |
| `references/qwen_image21/text_encoder.json` and sidecars | **Independent reference, not captured yet.** The whole-model `text-encoder` subcommand needs about 40 GB of RAM for the f32 text encoder and has not been run; `te_streamed.json` below holds the same features. |
| `references/qwen_image21/te_streamed.json`, `te_<case>_hidden.f32`, `te_<case>_layer<NN>.f32` | **Independent reference.** Qwen3-VL-8B text encoder prompt features for `A cat` (`cat`) and the 60-word prompt (`scene60`), from the official BF16 weights (Turbo repo `text_encoder/model.safetensors`, range-read, never downloaded whole) upcast to f32, computed one decoder layer at a time by `text-encoder-streamed`: each layer is transformers 5.19.0's own `Qwen3VLTextDecoderLayer`, run with `Qwen3VLTextRotaryEmbedding` and `create_causal_mask` for text positions, then evicted. Ids come from the pipeline's own `_get_qwen_prompt_embeds`. `hidden` is the last layer's (35) output before the final norm, after `drop_idx` 14 (`[10, 4096]` and `[80, 4096]`); `layer05`...`layer29` are the residual stream after every sixth layer, for locating a drift. The loop was cross-checked against `QwenImage21Pipeline._get_qwen_prompt_embeds` on a `Qwen3VLForConditionalGeneration` cut to two text layers with the same real weights: max abs difference 0.0 for both prompts. Grades the INT8 `ConvRot` encoder (`qwen_image21::encoder_tests`). |
| `references/q4e-fp8-long.vec`, `references/q4e-fp8-long.skeleton.vec` | **Independent reference.** Top-128 raw logits at 31 frontiers over three long traces (8422, 16490 and 32512 tokens), from `transformers` 5.16.1's own `modeling_qwen4_exp` over the FP8 checkpoint (W8A16), captured by `scripts/reference/qwen4exp_fp8_ref.py capture`. Its softmax-attention layers run query-blocked so a pass fits at 32k; `check-attention` holds that path bit-identical to the library's on real hidden states, and a re-capture of `q4e-fp8-short.vec` with it is byte-identical. Frontiers at strides, on both sides of 8192/8193, 16384/16385 and 24576/24577 (the sparse family's server prefill chunk), past the indexer budget (2052), and at the answer. Full rows are kept outside the tree. |
| `references/qwen38-flash-fp4local-hf-mtp.json`, `references/qwen38-flash-fp4local-hf-mtp/<case>.{hidden,probes}.f32`, `<case>.record.json` | **Independent reference.** The draft head (`mtp.*`) of NVIDIA's FP4-Local Qwen3.8-Flash-Next export, teacher-forced over three prompts (`prompts/qwen4exp/mtp_{math,story,list}.txt`, cut at 512 tokens), captured on the CPU by `scripts/reference/qwen4exp_modelopt_mixed_ref.py mtp`: the head assembled from `transformers` 5.19.0's own `modeling_qwen4_exp` decoder-layer, attention, sparse-MoE and stream-mix modules over the checkpoint's tensors (NVFP4 experts with plain scales dequantized to bf16, everything else bf16 as stored), bf16 activations, fp32 logits. Per position `t`: the head's top-16 log-probabilities for token `t + 2` (from the target's four-stream residual at `t` and token `t + 1`) and the target's own greedy pick there. `hidden.f32` is that residual for every position, so the other side can run its head from this one's input; `probes.f32` every stage of the head's pass at seven probe positions. The head's own first-position acceptance against the target over these prompts is 0.898 (math, 511 positions), 0.938 (story, 336) and 0.985 (list, 471), identical over two runs. The JSON is 0.6 MB, the rows beside it 57 MB, and neither is committed. Replayed by `crates/shiso-bench/tests/mtp_qwen4exp_nvfp4mx.rs`. |
| `references/qwen38-flash-fp4local-hf-mtp-chain.json`, `references/qwen38-flash-fp4local-hf-mtp-chain/<case>.{chain.json,chain_probes.f32}` | **Independent reference.** The same head's chain of four drafts from every position of the teacher-forced fixture above, as a served step runs it, captured on the CPU by `qwen4exp_modelopt_mixed_ref.py mtp-chain`: step 0 is the teacher-forced pass at `t`; step `j > 0` reads the head's own four-stream layer output of step `j - 1` (before its collapsing mix) and the embedding of its own step `j - 1` pick, rotates at `t + j`, and attends over the head's rows `<= t` from the teacher-forced pass plus its own chain rows (a cache of the library attention's own keys, checked in f32 against the teacher-forced pass to 3e-5). Per step: pick, top-16, and whether a greedy verify accepts it where the record can tell. `chain_probes.f32`: every stage of every step, plus the state it was handed, at the base fixture's probe positions. Acceptance per draft position (math / story / list): 0.898 0.808 0.693 0.605 / 0.938 0.631 0.344 0.140 / 0.985 0.902 0.797 0.681. 1.6 MB of JSON and 25 MB of rows, not committed. Replayed by `mtp_qwen4exp_nvfp4mx.rs` (the chain test). |
| `references/qwen38-flash-fp4local-hf-mtp-greedy.json` (+ directory), `references/qwen38-flash-fp4local-hf-mtp-greedy-chain.json` (+ directory) | **Independent reference.** The reference's own served loop after the same prompts (`mtp-serve`: cached greedy target, chained drafts at depth 4, verify on a copy of the target's cache, the head's rows rewritten from the target's verify rows), 128 tokens each, written as a teacher-forced fixture over prompt plus continuation (`generated_from` marks where it starts; there the target pick is the continuation itself, so every chain acceptance is known), and its chain (`mtp-chain --fixture` it). Served per-position acceptance: math 1.000 0.931 0.862 0.655 (29 steps), list 1.000 0.818 0.667 0.485 (33 steps); the story prompt's first greedy pick is the end-of-text token, so that case has no continuation. Chain acceptance from every continuation start: math 0.984 0.922 0.827 0.706, list 0.992 0.892 0.729 0.555. About 3 MB of JSON and 83 MB of rows, not committed. Replayed by the chain test. |
| `prompts/qwen4exp/mtp_{math,story,list}.txt` | The draft-head prompts: two worked arithmetic problems written for this fixture, chapter II of *Pride and Prejudice* from the 16k trace, and the definitions of the Apache License 2.0 from the 2k5 trace. |
| `prompts/qwen4exp/trace_{8k5,16k,32k}_gutenberg<N>_*.txt` | The long traces: public-domain Project Gutenberg ebooks 1661 (*The Adventures of Sherlock Holmes*), 1342 (*Pride and Prejudice*) and 35 (*The Time Machine*), with the Gutenberg header, footer and illustration captions stripped, cut at a paragraph, each ending with a question whose answer is in its first paragraphs. |
| `vision/qwen35-vision-tower.vec` | **Independent reference.** 4096 sampled output rows and full-block FNV digest from mlx-vlm 0.7.1 on the Qwen 3.5 vision tower, grading the tower's projected activations directly. |
| `vision/gemma4-vision-tower.vec` | **Independent reference.** The same for the Gemma 4 vision tower. Replaced the retired `gemma4-vision-golden.vec`, which held llama.cpp chat-endpoint logits and carried prompt-formatting dependencies this does not. |
| `vision/qwen35moe-vision-tower.json` | **Independent reference.** 256 sampled values of the vision tower's projected block, from `transformers` 5.16.1's own `Qwen3_5MoeVisionModel` run over the patch rows this engine fed its own tower, captured by `scripts/qwen35moe_vision_reference.py`. The script permutes those rows into the reference's conventions first - this tree emits a patch row channel-fastest in raster order, `transformers` channel-slowest in merge-block order - so what is compared is the tower and not two preprocessings. Replayed by `crates/shiso-cuda/tests/q35moe_vision.rs` at a budget of 1e-3; measured worst 8.4e-6, and 4.9e-5 over the whole block. |
| `vision/references/lfm2/<case>.png`, `<case>-pixels.f32`, `<case>-features.f32`, `manifest.json` | **Independent reference.** The LFM2 vision tower and projector of `LiquidAI/d1-3B` (rev `051bcc4`), run by `transformers` 5.19.0's own `Lfm2VlImageProcessor` and `Lfm2VlForConditionalGeneration` (vision tower, then `Lfm2VlMultiModalProjector`) in f32 on the CPU over the checkpoint's BF16 weights, captured by `scripts/reference/lfm2_vision_reference.py`, which refuses to overwrite. Three generated pictures: `square-384` (24x24 patches, 144 tokens), `strip-96` (96x1536, 6x96 patches - the position grid's height shrinks, the antialiased case - 144 tokens) and `photo-480` (480x640, resized by the processor to 416x576, 26x36 patches, 234 tokens). `pixels` is the processor's patch rows with its padding cut, `[grid_h * grid_w][768]`; `features` the projected rows, `[tokens][2048]`. Replayed by `crates/shiso-models/src/lfm2/vision/tests.rs` against `SHISO_TEST_MMPROJ_D1`: through the BF16 mmproj the tower agrees to cosine 1.000000 and a largest error of 1e-4; through the shipped `Q8_0` mmproj cosine 0.99978-0.99986, worst row 0.9975, largest error 0.025, which is the quantization. The preprocessor reproduces `pixels` exactly for the two unresized cases and to a mean error of 6.7e-4 (two cubic resamplers) for `photo-480`. |
| `vision/qwen35-vision-tower-manifest.json` | The recorded Qwen 3.5 tower manifest: the names and shapes the local checkpoint's shard actually held when it was read. Produced from the checkpoint, not from this code, so the loader cannot agree with its own mistake. Owned by `crates/shiso-models/src/qwen35/vision/testing.rs`. Previously sat in a second `crates/shiso-models/test-vectors/` directory of its own. |
| `vision/vision-qwen35-image.json` | **Regression lock.** The answer a request carrying a generated 224x224 image produced on this machine, over real HTTP. Owned by `image_e2e_golden`. |
| `vision/vision-qwen35-video.json` | **Regression lock.** The same, for a generated 8-frame GIF that folds into four temporal groups. Owned by `video_e2e_synthetic`. |
| `vision/vision-gemma4-image.json` | **Regression lock.** The same through the Gemma 4 tower. Owned by `gemma4_image_e2e_golden`. |
| `vision/vision-gemma4-mlx-image.json` | **Regression lock.** The same lock for the mlx container, which quantizes the tower's projector to four bits and so answers differently. Owned by the same case under `SHISO_TEST_GEMMA4_WEIGHTS=mlx`. |
| `references/flux3/dit-tiny/` | **Independent reference.** The FLUX.3 diffusion transformer at a tiny size (hidden 256, two heads, text at its true 20480 width) with seeded random weights: the reference implementation's own `DiT` module run unmodified in float32 on the CPU, captured by `scripts/reference/flux3_dit_reference.py`, which refuses to overwrite. `weights.safetensors` (about 58 MB, F32, the checkpoint's own tensor names), the inputs (`image`, `cond`, `text`, their rotary `*_ids`) and the velocities `out_{full,small}_{cond,nocond}.f32` for a full-depth model (two per-mode blocks, three single-stream) and a one-block model, each with and without a reference image; `time_embedding.json` is the reference's own bfloat16 sinusoidal embedding at five times. The reference rounds its time tensors to bfloat16, so the script swaps its float32 embedding for a twin that rounds the same three places and asserts the twin equals the reference's bf16 output first. Replayed by `crates/shiso-models/src/flux3/transformer_tests.rs` on a Metal device; measured worst error 3.7e-5 of the larger of the value and the row rms. Not committed: regenerate with the script. |
| `references/flux3/vae-tiny/` | **Independent reference.** The FLUX.3 autoencoder at 32 base channels (the real one is 128) with seeded random weights: the reference implementation's own `AutoEncoder` run unmodified in float32 on the CPU, captured by `scripts/reference/flux3_vae_reference.py`, which refuses to overwrite. `weights.safetensors` (F32, the checkpoint's own tensor names; `meta.json` lists the module's state-dict keys, which the reference's strict loader makes the exact names of a real `ae.safetensors`), `image.f32` (3x64x48 in [-1, 1]) with its `tokens.f32` (12 tokens of 128), and `latent.f32` with its unclamped `decoded.f32` (the field spans about -1.5 to 2.4, so a wrong norm, shortcut or upsample order shows). Replayed by `crates/shiso-models/src/flux3/vae_tests.rs` on a Metal device; measured worst error 7e-6 (encode) and 2.8e-5 (decode) of the larger of the value and the rms. Not committed: regenerate with the script. |
| `loader/qwen35-config.json`, `loader/qwen35-optiq-layout.json`, `loader/qwen35-q4km-manifest.tsv` | Loader fixtures, owned elsewhere. |
| `loader/gemma4-config.json` | Loader fixture. The Gemma 4 E4B `config.json`, verbatim from the local sidecar directory; owned by `crates/shiso-models/tests/gemma4_config.rs`. |
| `loader/qwen35moe-config.json`, `loader/qwen35moe-quant-config.json` | Loader fixtures. The `config.json` and `hf_quant_config.json` of `Qwen3.6-35B-A3B-NVFP4`, verbatim from the local snapshot; owned by `crates/shiso-models/src/qwen35moe/`. Checked in rather than read from the 23.4 GB checkpoint so the config cases run on a machine that does not carry it - a skipped case and a passing one look identical in the output. |
| `loader/ple-codec-vectors.json` | Loader fixture for the PLE codec; owned by `crates/shiso-ple/tests/ple_codec.rs`. |
| `grammar-samples/*.vec` | **Parser conformance only.** Synthetic numbers, no model behind them, never replayed. |
| `prompts/*.txt` | The prompt corpus. Plain user text, model-agnostic. |

### Removed

| File | Why |
|---|---|
| `gemma4-vision-golden.vec`, `prompts/gemma4-vision-quadrants.txt` | Retired. Held llama.cpp chat-endpoint logits; superseded by `vision/gemma4-vision-tower.vec`, which grades the tower's projected output rows directly and has no prompt-formatting dependency. Nothing replayed them. |
| `q4e-reference-golden.vec`, `prompts/mid_memory_archive.txt` | The **sparse** family's reference, captured on the DGX Spark. The parity lane stopped replaying it in Phase 8 when `references/qwen35-reference-golden.vec` took its place, and no test in this tree read it afterwards. The recipe is in the root `HANDOFF.md` if it is ever needed again. |

## What a locally-captured golden proves

**A locally-captured golden locks regression; it proves nothing about
correctness.** It was captured by the same implementation that replays it, so it
says that today's build answers what the build that captured it answered — to a
thousandth of a nat, across sixty-four ranks, on five prompts. It cannot say that
either answer is right.

The only fixture that could say that is one captured from an *independent*
implementation of the same model. Two now exist, for two families:
`references/gemma4-reference-golden.vec` and, since Phase 8, `references/qwen35-reference-golden.vec`.
Both are below under **The independent reference**. The second was produced on
the DGX Spark by `scripts/capture_qwen35_golden.sh`, because llama.cpp
`c6824a9` carries `LLM_ARCH_QWEN35` and serves that container.

For the **sparse** family there is none of this kind captured here any more.
`q4e-reference-golden.vec` was captured on the DGX Spark from that family's own
reference implementation over the sparse checkpoint - the root `HANDOFF.md` has
the recipe - so it was a reference for *that* family and for no other. Replaying
it against the qwen35 checkpoint is a category error, and it was one: until
Phase 8 `crates/shiso-bench/tests/parity.rs` did exactly that, and reported
top-1 disagreeing on five of six cases and 3.7 to 7.6 nats. That file now
replays `references/qwen35-reference-golden.vec`, and the sparse fixture has
been removed from this tree; recapture it from `HANDOFF.md` if the sparse family
is picked back up.

So for the families with no reference, the harness extracts what a
single-implementation machine honestly can:

1. **Determinism** — two identical runs produce bit-identical logits. Without
   this nothing else here is a fact rather than a sample.
2. **Two routes through the same weights** — one prompt fed at ten different
   chunk widths. Different grids, different tile counts, different boundaries in
   the recurrent scan, no reference implementation required. This is the
   strongest claim available locally, and it is the one that catches a defect
   whose effect depends on the shape of a launch.

   The ten widths do **not** all reach the same row, and the shape of how they
   differ is the finding: they fall into five exactly bit-identical classes.
   `shiso_bench::chunking` derives which class a width lands in from the three
   splits between a caller's width and the arithmetic, so the test asserts
   bit-equality *within* each class and rank stability across them. A width of
   384 is in the same class as one of 128 and not as one of 320 — derived first,
   then confirmed on the device. What the classes mean for a caller is recorded
   as an open item in `PROGRESS.md`; the top-1 and top-20 of the row do not move
   between any of them.
3. **The recorded slice, not the argmax** — see below.

### The independent reference

`references/gemma4-reference-golden.vec` is the one fixture here that is not shiso's own
answer. It was captured from upstream **llama.cpp commit
`c6824a9e42ceeda5d58089fa274ddd816e59e68e`**, built for Metal, reading the same
Gemma 4 E4B container, on this same M1 Max. Two implementations that share no
kernel, no reduction order and no dequantization routine agreeing about the top
of a row is a correctness claim; a disagreement is a defect in one of them.

Three things it is careful about, all of them recorded in its own header and
re-checked on every replay:

- **The request.** `llama-server` with `n_probs: 64`, `n_predict: 1`,
  `temperature: 0`, `cache_prompt: false`, `post_sampling_probs: false`, and the
  raw prompt file as the `prompt` string. One forward pass, only the frontier
  row, no chat template — the same prompt files the qwen35 golden uses.
- **The tokens, and the leading one.** The prompt goes over as text and
  `llama-server` tokenizes it its own way, which for this family prepends the
  model's `bos_token_id` — id **2**, as `config.json`'s `text_config` declares
  it. That is the regime Gemma is run in, and a golden that skipped it would
  grade a state the model never sees. The sidecar `tokenizer.json` does *not*
  add it: its post-processor is `single: [$A]` with no special tokens, so the
  `tokenizers` crate adds nothing at either `special` setting. So the fixture
  records `# leading_token 2` and the replay prepends it, cross-checking the
  header against the config; a fixture without that header is refused rather
  than replayed without one. The fixture also records an FNV digest of each
  case's ids *including* the leading token, which the replay recomputes from its
  own vocabulary — so a tokenizer divergence is *named* instead of being
  measured as a wrong kernel.
- **The units.** `llama-server` exposes no raw logit; it softmaxes the whole row
  and returns log-probabilities. The fixture says `# values logprob` and the
  replay subtracts its own row's log-sum-exp — over the full vocabulary, never
  over the recorded sixty-four — before comparing.

Capture it with `scripts/capture_gemma4_golden.sh` (which stops the server before
returning, because Metal runs one workload at a time) and replay it with
`crates/shiso-bench/tests/parity_gemma4.rs`. The raw HTTP answers are provenance,
not fixtures, and are deliberately not committed: what the commit carries is the
converted `.vec`, the request in its header, and the llama.cpp commit.

### The two vision fixtures, and what carries their weight

`vision-qwen35-image.json` and `vision-qwen35-video.json` record one answer each,
as text off the wire, and each file repeats in its own header that a locally
captured golden locks regression and proves nothing about correctness. Nothing
about the WORDING of either answer is load-bearing: a build that wrote different
but equally sensible prose would fail them, and the fix in that case is to look
at the change and recapture deliberately, exactly as for the logit goldens.

What carries the weight in those two cases is not the recorded answer at all. It
is the pair of requests beside it: the same prompt and the same media DIMENSIONS
- so the same rendered prompt, token for token - with different PIXELS. A build
that dropped the pixels between the request and the forward pass would answer
those two identically, because its inputs would be identical, and the test would
fail on that rather than on the lock. The lock catches drift; the pair catches
the path being disconnected, which is the failure that produces a fluent answer
and no error at all.

## Why the fixtures record a slice and not a token sequence

Greedy decoding throws away almost everything a forward pass computed. Two builds
can agree on every argmax for sixty-four steps and disagree by whole nats on the
rest of the row, which is what a wrong activation or a transposed weight pack
usually looks like: the winner survives because it was winning by a mile, and the
damage sits in ranks two through sixty-four. Every case here therefore records
the top of the distribution, and the comparator grades the winner, three overlap
depths and the worst logit disagreement at once.

`crates/shiso-bench/tests/vectors.rs` measures that sensitivity rather than
asserting it: it takes the real recorded slices and damages them the way those
defects would have — a uniform shift, a non-uniform wobble, a reversed block, an
off-by-one in the ranks, a collapsed row — and pins which budget catches each.

## The grammars

Both are line-oriented, `#` introduces a comment, and both are deliberately
trivial to parse from any language. The field order is the upstream
implementation's, column for column, so a fixture written by either side is
readable by the other's tooling after substituting the first line. See
`shiso/README.md` § Provenance for what the upstream is; it is not named in the
files, the parser, or the tests.

### `# shiso-local-logit-vectors-v1` — token ids and raw logits

```
case <id> <mode> <ctx> <frontier> <prompt-file> <top-count>
top <rank> <token-id> <logit>
```

`<mode>` is `text` (tokenize the file plainly) or `rendered` (the file already
carries its control tokens). `<prompt-file>` is relative to the fixture. Ranks
must be sequential from 0, a block may not exceed 128 entries, and `ctx` must
exceed `frontier`. This is the working grammar: token ids and raw logits are
exactly what an engine that owns the checkpoint can emit.

### `# shiso-official-logprob-vectors-v1` — token bytes and log-probabilities

```
case <id> <ctx> <steps> <prompt-file>
step <index> <selected-hex> <top-count>
top <token-hex> <logprob>
end
```

Tokens are hex-encoded UTF-8 bytes, not ids, because the kind of source this
grammar exists for — a hosted endpoint returning text and log-probabilities —
has no ids to give. Nothing in this tree replays one; the reader carries the
grammar so that the shape does not have to be invented under pressure the day a
hosted slice exists.

### Header comments shiso adds

Ignored by any reader that skips `#`, so they cannot break one:
`label`, `model_file`, `model_bytes`, `backend`, `captured_from`,
`vocabulary_digest`, `prompts_digest`. The last two are rechecked on every
replay: a different vocabulary encodes the prompt differently and an edited
prompt moves the frontier, and either one moves every logit. A replay whose
inputs disagree with the capture's is refused rather than graded, because a
parity failure that blames the kernels for a changed tokenizer is worse than no
test.

## Capturing

```sh
cargo run -p shiso-bench --release --bin parity -- \
  --model "$SHISO_TEST_MODEL" --backend metal \
  --vectors test-vectors/goldens/qwen35-local-golden.skeleton.vec \
  --capture test-vectors/goldens/qwen35-local-golden.vec --preview 24 \
  --label "$(git rev-parse --short HEAD) $(sysctl -n hw.model) metal"
```

`--preview N` decodes N greedy tokens per case and prints them. Read them. A
golden nobody read locks in whatever was wrong on the day it was taken; the point
of committing one is that a person looked at the continuation and judged it
coherent. Capture refuses to overwrite an existing fixture, so a recapture is a
deliberate act with a deliberate deletion in front of it.

Run the capture twice and diff the two files before committing: they must be
byte-identical. That is the determinism floor, and it is cheaper to check here
than to discover later.

## Replaying

```sh
cargo run -p shiso-bench --release --bin parity -- \
  --model "$SHISO_TEST_MODEL" --backend metal \
  --vectors test-vectors/goldens/qwen35-local-golden.vec [--case ID]... [--strict] [--json OUT.json]
```

Two budgets, both fixed, each defined exactly once in
`crates/shiso-bench/src/compare.rs`:

| | top-1 | top-5 | top-20 | top-64 | worst \|Δlogit\| over the top 20 |
|---|---|---|---|---|---|
| floor (cross-build) | exact | ≥ 4/5 | ≥ 15/20 | ≥ 40/64 | ≤ 8.0 |
| `--strict` (same-source) | exact | 5/5 | 20/20 | 64/64 | ≤ 1e-3 |
| `REFERENCE` (independent implementation) | exact | 5/5 | 20/20 | ≥ 60/64 | ≤ 0.05 |

The floor is for a candidate built differently or running on other hardware; it
is deliberately blind to the last bits of a reordered reduction. `--strict` is
for a candidate that should be reproducing the reference on the same device, and
on this machine the golden replays at `--strict` with a worst disagreement of
exactly zero.

`REFERENCE` is for the one comparison against a different implementation. It sits
between the two: no shared kernels means a thousandth of a nat is not available,
but the same weights on the same hardware means eight nats would pass a port with
a whole operator wrong. Measured on Gemma 4 E4B against llama.cpp `c6824a9`: all
five cases agree on 64/64 ids at every depth, with the worst shared-entry gap
running from 0.003 to 0.011 nats. The ceiling is not lowered to that, because the
same five cases *without* the leading `<bos>` measured 0.041 — four times worse,
which says the gap is a function of what is being evaluated rather than a
constant of the two builds. Three budgets, each defined exactly once; a failing
one is a bug to locate.

## When a replay fails

**A mismatch is a bug to find, not a budget to widen.** Widening one converts a
real finding into a permanently weaker test, and the two defects this project has
actually shipped were both of the kind a widened budget would have hidden. The
ladder, in order:

1. The failing case and rank name the row. Dump that logits row.
2. Walk the per-op ladder against a host-side reference at 1e-5, at production
   shapes. The first op over 1e-5 names the kernel.
3. If every kernel matches its reference but the model still diverges, the
   kernels are right and the *launches* are wrong: diff grid, block and shared
   memory against the recorded kernel table and the launcher they were derived
   from.
4. If a kernel itself diverges, compare its compiled body against the source it
   was copied from (`scripts/q4e_ptx_oracle.sh`). Equal bodies mean a host bug.
   Unequal bodies mean the copy drifted, and the fix is to re-copy it — never to
   hand-patch the arithmetic.

The fix commit names the kernel or op it changed.

## What is never recorded here

No throughput number, from any lane. Parity and performance are measured under
different conditions and a number that moved because the machine was busy would
make a parity artifact unfalsifiable.
