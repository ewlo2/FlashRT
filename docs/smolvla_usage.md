# SmolVLA on RTX

SmolVLA (LeRobot's small VLM + flow-matching action expert) runs end-to-end
through the **stable `load_model()` API** on RTX (sm_120 / sm_89):

```python
import flash_rt
model = flash_rt.load_model("/path/to/smolvla_ckpt", config="smolvla",
                            framework="torch")
actions = model.predict(images=[cam0, cam1, cam2],      # 3× HWC uint8/float
                        prompt="reach the target",
                        state=obs["state"])             # optional
# actions: (chunk_size=50, action_dim) float32 numpy, denormalized to data space
```

`set_prompt(prompt)` followed by `model.infer({"images": [...], "state": ...})`
is equivalent (same output, bit-for-bit for the same noise seed); `infer`
without `set_prompt` raises `RuntimeError`.

## Checkpoint requirements

Anything LeRobot ships as a SmolVLA policy works — dims are read from the
checkpoint, not hardcoded:

- `config.json` → `chunk_size` (must be 50), `max_action_dim` (32),
  `max_state_dim`, `normalization_mapping`.
- `policy_preprocessor.json` / `policy_postprocessor.json` → `action_dim`,
  `state_dim`, `num_views` (must be 3 — the pipeline is hardwired to three
  camera views; the API default `num_views=2` is special-cased to resolve from
  config).
- `policy_postprocessor_step_*_unnormalizer_processor.safetensors` → the
  per-domain MEAN_STD action stats used to denormalize the output. The default
  domain is the first in sorted order (e.g. `so100`); override with
  `domain=` when constructing the frontend directly. State stats
  (`policy_preprocessor_step_*_normalizer_processor.safetensors`) are used
  when present and identity-passed when absent (the base ckpt ships none).

## Precision & latency

Gate: `python tests/test_smolvla_precision.py` (requires the `smollvla_rltoken`
reference checkout; set `SMOLVLA_CHECKPOINT` to override the checkpoint).
Measured on RTX 5090 (sm_120) with `lerobot/smolvla_base` (so100 domain),
seeded noise on both sides, both sides denormalized to data space:

| metric | value | gate |
|---|---|---:|
| hidden states (VLM prefix z) cosine | 0.999839 | ≥ 0.998 |
| action chunk cosine (10-step Euler) | 0.999998 | ≥ 0.995 |
| wall-clock `predict()` | 21.3 ms (47 Hz) | — |

## Implementation map

- Frontend + converter: `flash_rt/frontends/torch/smolvla_rtx.py`
  (`SmolvlaTorchFrontendRtx` — registered in `_PIPELINE_MAP` as
  `rtx_sm120` / `rtx_sm89`).
- Pipeline (vision + connector + VLM + cross-attention expert + denoiser):
  `flash_rt/models/smolvla/pipeline_rtx.py`.
- Weight spec + norm stats: `flash_rt/executors/weight_loader.py`,
  `flash_rt/core/utils/norm_stats.py` (SmolVLA readers),
  `flash_rt/core/utils/actions.py` (`unnormalize_actions_mean_std`).

Layout notes: the VLM prefix runs on the compacted 197-row stream
(192 image + 4 lang + 1 state), so pad rows 197..239 are never materialized;
the expert cross-attention reads the VLM K/V cache through per-layer
k/v projections with bidirectional masking over the valid columns. K/Q rope
storage is interleaved-pair; the converter pre-interleaves the Q/K weights so
the pair-wise rope kernel matches the reference half-split rotation exactly
(this is the fix that took the action cosine from 0.22 to 0.999).
