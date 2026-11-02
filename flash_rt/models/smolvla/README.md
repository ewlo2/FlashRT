# SmolVLA pipeline (RTX)

Implementation readme for `flash_rt/models/smolvla/` — the per-model forward
composition for [SmolVLA](https://huggingface.co/lerobot/smolvla_base)
(LeRobot's small SmolVLM2 VLM + flow-matching action expert). User-facing
usage, checkpoint requirements, and measured numbers live in
[docs/smolvla_usage.md](../../../docs/smolvla_usage.md); this file documents
how the forward pass is composed and why.

Pipeline: **A** vision encoder → **B** connector → **C** prefix assembly →
**D** VLM backbone → **E** expert layers (10 denoise steps) → **F** Euler
integration. All in BF16, one static CUDA graph.

## Shape constants

| symbol | value | meaning |
|---|---:|---|
| `S_PREFIX` | 241 | reference prefix rows: 192 img + 48 lang slots + 1 state |
| `prefix_len` | 197 (= 192+P+1) | FlashRT's *compacted* prefix: P real lang tokens + state |
| `P` | 4 | default real prompt length (SmolVLM2 tokenizer, no padding) |
| `VLM_D` / `VLM_NKV` / `VLM_HD` | 960 / 5 / 64 | VLM hidden / KV heads / head dim (GQA 15→5) |
| `VLM_FFN` | 2560 | VLM SwiGLU intermediate |
| `EXP_D` | 720 | expert hidden |
| `EXP_NH` / `EXP_NKV` / `EXP_HD` | 15 / 5 / 64 | expert attention (GQA 15→5) |
| `EXP_Q_DIM` / `EXP_KV_DIM` | 960 / 320 | expert Q / K·V projection widths |
| `EXP_FFN` | 2048 | expert SwiGLU intermediate |
| `EXP_L` / `VLM_L` | 16 / 16 | layers |
| `CHUNK_SIZE` | 50 | action chunk (also the expert suffix length) |
| `MAX_ACTION_DIM` | 32 | padded action dim (checkpoint may declare 6) |
| `NUM_STEPS` / `dt` | 10 / −0.1 | Euler steps (`t = 1.0 → 0.1`) |

## Phase map (`pipeline_rtx.py`)

| phase | function | notes |
|---|---|---|
| A | `vision_forward` | 3 views, 256², patch 16 → 256 tokens each; 12-layer SmolVLM2 custom vision (hidden 768, 12 heads), GELU-tanh FFN. Per-view batched self-attention. |
| B | `connector_forward` | final LN → pixel-unshuffle 1024→64 tokens/view → Linear(12288→960) → `embed_prefix` normalization. |
| C | `prefix_assembly` | `[img 192 \| lang P \| state 1]` embeddings → `prefix_x`, roped at 0..191+P; state row at `prefix_len−1`. |
| D | `vlm_encoder_forward` | 16 SmolVLM2 Llama-decoder layers over the **compacted** 197 rows. RMSNorm → QKV GEMM → `qkv_split_rope_devpos` (causal) → GQA FA2 (hdim 64) → O-proj residual → RMSNorm → SwiGLU FFN → residual. K/V cache = 197 valid rows (rows 197..240 in the flat cache buffer are never written). |
| E | `expert_layer_forward` | 16 expert layers, **odd = cross-attention to the VLM KV cache, even = self-attention** (reference parity). See below. |
| F | `denoiser_step` | F1 `action_in_proj` (32→720) → F2 time-MLP → F3 16 expert layers → F4 final RMSNorm → F5 `action_out_proj` (720→32) → F6 Euler residual. |

`SmolvlaPipeline.forward` = A → B → C → D → `for step in range(num_steps): denoiser_step(step=...)`. `expert_layer_forward` is also called directly by the precision probes.

### Phase E detail

- **CA (odd `li`)**: Q = `q_proj(rms_norm(h))` roped at positions 0..49; K = `k_proj(VLM layer-li cache K)` (already roped at prefix positions), V = `v_proj(unroped cache V)`. GQA `repeat_interleave(3)` via FA2; **bidirectional** mask over the 197 valid columns (pad columns masked); `kv_seq = prefix_len`, non-causal.
- **SA (even `li`)**: one merged QKV GEMM `(720, 1600) = [Q 960 | K 320 | V 320]`; `qkv_split_rope_devpos` rotates Q at suffix positions `prefix_len..prefix_len+chunk−1` (reference `prefix_offsets + cumsum − 1`), writes K/V at row offset `expert_kv_offset = prefix_len`; causal FA2 with `kv_seq = prefix_len + chunk`.

### The rope layout contract (the hard-won part)

- `rope_apply` / `qkv_split_rope_devpos` are **pair-wise** kernels: they rotate the stored pair `(2d, 2d+1)` of each head, while the reference `apply_rope` (half-split) rotates pairs `(d, d+hdim/2)`.
- The converter **pre-interleaves Q/K weight columns** (`_interleave_qk`) so the GEMM output lands half-split values at positions `(2d, 2d+1)` — the pair-wise kernel then computes the reference's half-split rotation.
- FA2 pairs operands positionally, so **both Q and K must share the same storage convention** — interleaved storage everywhere in the pipeline.
- CA `k_proj` needs the **double permutation** `W'[i,k] = W[pinv[i], pinv[k]]` (`_deinterleave_input_idx`): input columns consume the interleaved cache, output rows align with the interleaved Q. The VLM cache K itself is stored interleaved (output of the pair-wise rope), while the reference pkv cache is half-split — this asymmetry is exactly what the k_proj row+col perm absorbs (verified `W'·x_int ≡ W·x_hs` per head at cos 1.0).

### Denoiser mechanics

- **Two-GEMM time-MLP**: the reference cats `[action_emb | time_emb]` (1440 wide); FlashRT can't materialize the flat copy, so it computes `y = x@Wa + te@Wt + b` as two GEMMs against the row blocks of `time_mlp_in_w` (1440, 720), then `residual_add` + fused silu.
- **Per-step time rows**: `timestep_emb` is `(num_steps, chunk, EXP_D)` bf16; `denoiser_step` reads row `step` at byte offset `step * chunk * EXP_D * 2` (bf16 → 2 bytes/element). Sinusoidal embeds precomputed by the frontend.
- **Euler via pre-scaling**: the converter pre-multiplies `action_out_proj` (weights *and* bias) by `−1/num_steps`, so F6 is a plain `residual_add(noise, velocity)`.
- **Noise staging**: `diffusion_noise` `(1, chunk, 32)` bf16 — F1 reads it, F6 accumulates into it (in/out buffer).

## Graph capture contract (`smolvla_rtx.py` frontend)

- One CUDA graph over the **entire** forward (A–F). Capture = warmup forward (cuBLAS tactic selection) + capture forward, both on a dedicated stream.
- **The warmup must not corrupt capture inputs**: the denoiser accumulates into `diffusion_noise`, so the frontend **re-stages the noise after the warmup, before capture** — otherwise the capture predict returns the denoiser applied to the warmup's final output (this exact bug took the action cosine from 0.9998 to 0.977; replays were unaffected because every predict re-stages noise).
- `_update_lang_len(prompt_len)` rewrites `dims["prefix_len"]`, `expert_kv_offset` (`fill_(prefix_len)`), and the SA rope slice, and marks the graph for re-capture on prompt-length change. The captured graph must take only `int` device pointers (no tensors).
- `z_out`: the VLM output is (241, 960) — the state row is copied to row 240 and rows 197..239 zeroed so the reference's padded layout aligns.

## Files

| file | role |
|---|---|
| `pipeline_rtx.py` | phase functions + `SmolvlaPipeline` (this dir) |
| `flash_rt/frontends/torch/smolvla_rtx.py` | converter (safetensors → weight dict), `_interleave_qk` / `_deinterleave_input_idx`, dims resolution, norm stats, graph capture, `predict` / `set_prompt` / `infer` |
| `flash_rt/frontends/torch/_smolvla_rtx_spec.py` | declarative `ModelWeightSpec` (layer parity, rope, merged QKV) |
| `flash_rt/core/utils/norm_stats.py` | `read_smolvla_config`, `load_smolvla_norm_stats` (per-domain MEAN_STD) |
| `flash_rt/core/utils/actions.py` | `unnormalize_actions_mean_std` |
| `csrc/attention/fa2_causal_inst/` | vendored FA2 hdim-64 causal instantiation (VLM + expert attention) |
| `tests/test_smolvla_precision.py` | the gate: cos_z ≥ 0.998, cos_actions ≥ 0.995, latency |
| `tests/test_smolvla_weight_loading.py` | converter output + norm-stats round-trips (15/15) |

Weights are stored transposed `(in, out)` for the BF16 GEMMs; the converter
keeps raw device pointers in the pipeline `weights` dict and the real tensors
in `pipe._ckpt_bf16`.

## Reference mapping & verification

The ground truth is the RLT checkout (`smollvla_rltoken` +
`realtime-vla-v2/src`): `apply_rope` (half-split, fp32), `forward_cross_attn_layer`
(smolvlm_with_expert.py), `denoise_step` (10 Euler steps, `t = 1.0 + step·dt`),
`sample_reference_chunk` (noise drawn from the global CUDA RNG as
`(1, 50, 32)` — same seed ⇒ same noise on the FlashRT side).

Verified on RTX 5090 (`lerobot/smolvla_base`, so100 domain, seeded noise,
both sides denormalized): hidden-states cos **0.999839**, action chunk cos
**0.999998**, wall-clock predict **21.3 ms / 47 Hz** (4.5× vs the RLT
reference's 95.8 ms). Per-layer denoiser bisect: all 16 expert layers at
cos 0.9998–0.99998.
