# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What FlashRT is

A high-performance **realtime CUDA inference engine** for small-batch, latency-sensitive AI workloads — primarily VLA (vision-language-action) robot control (Pi0, Pi0.5, Pi0-FAST, GROOT N1.6/N1.7, Lingbot, SmolVLA), plus LLM/audio/video paths (Qwen3.6-27B NVFP4 serving, Higgs TTS, Wan2.2, Motus, Nex-N2). The core idea: hand-written CUDA kernels composed into **static CUDA graphs** — no ONNX export, no engine compilation, no per-driver rebuild. A single kernel binary runs across Jetson Thor (SM110), RTX 5090 (SM120), RTX 4090 (SM89), Orin (SM87).

The public contract is tiny: `flash_rt.load_model(checkpoint, config=..., framework=...)` → `model.predict(images, prompt)` → `np.ndarray` actions. `docs/architecture.md` is the definitive system overview; `docs/stable_api.md` is the API contract.

## Commands

### Build & install (required before any runtime work)

```bash
# One-time: CUTLASS 4.x is NOT bundled. CMake fails with a clear message if missing.
git clone --depth 1 --branch v4.4.2 \
    https://github.com/NVIDIA/cutlass.git third_party/cutlass

# Editable install is REQUIRED, not optional: CMake drops the compiled .so
# files into the flash_rt/ source tree, and only `-e` makes that importable.
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[torch]"        # or "[jax]" / "[server]" / "[all]"

# Build kernels — auto-detects GPU arch from nvidia-smi.
cmake -B build -S .
cmake --build build -j
```

**Gotcha (the #1 native-install failure mode):** the interpreter that runs `cmake` MUST match the interpreter that later imports `flash_rt` — the `.so` files carry a Python ABI tag. A new venv for the build step is expected. Runtime kernels build into `flash_rt/flash_rt_kernels*.so`, plus `flash_rt_fa2*.so` (RTX), `flash_rt_fp4*.so` (SM100+), `libfmha_fp16_strided.so` (Thor).

No `pip install flash-attn` is needed — FA2 v2.7.4.post1 is vendored at source under `csrc/attention/` and builds into `flash_rt_fa2.so`. `flash-attn` is only needed for the legacy upstream attention path / GROOT backend. Full install docs: `docs/INSTALL.md`, README § Build & install, `docs/BUILDING_WINDOWS.md`.

### Tests

Two test styles coexist in `tests/`:

```bash
# pytest style (importorskip-guarded where serving-only deps are involved)
python -m pytest tests/test_install_smoke.py tests/test_calibration_helpers.py -q
python -m pytest tests/test_pi05_batched_precision.py -q -s

# Standalone scripts (no pytest): precision/weight-loading/e2e tests that need
# real checkpoints + reference envs. Run directly with the repo as CWD.
python tests/test_smolvla_precision.py
python tests/test_all_models_precision.py --model pi0
```

Many precision tests require local checkpoints, reference fixtures, or `openpi` in PYTHONPATH (they `sys.path.insert(0, ...)` an external project). If a test cannot run in the current environment, say so rather than guessing — a checkpoint-dependent test that "passes" without running is a false signal. Per `CONTRIBUTING.md`, precision/quantization/graph-capture changes must include a cosine-vs-reference precision comparison.

### Running inference

```bash
python examples/quickstart.py --checkpoint /path/to/ckpt --config pi05 \
    --framework torch --hardware rtx_sm120 --benchmark 20
```

Pi0/Pi0.5 require a one-time PaliGemma tokenizer download: `bash scripts/download_paligemma_tokenizer.sh`.

## Architecture

### Layer stack

```
serving/   scenario hosts (OpenAI-compatible HTTP/SSE, robot rollout loops, sessions)
flash_rt/  Python: frontends, weight loading, calibration, CUDA Graph capture, per-model pipelines
exec/      C ABI execution contract (Buffer / Graph / Plan) for native C++/C hosts
csrc/      CUDA/C++ kernels + vendored FA2 / CUTLASS attention / GEMM blocks
```

`serving/` owns session/protocol/streaming policy; it sits above the model runtime and must not leak into `flash_rt/`, `exec/`, or `csrc/`. `cpp/` (a parallel C++ runtime altitude) has its own `models/`/`families/`/`modalities/` layering — see `CONTRIBUTING.md` for the altitude rules and `docs/cpp_runtime_design.md`.

### The dispatch path — how `load_model` finds a model

`flash_rt/api.py::load_model` → `flash_rt/hardware/__init__.py::resolve_pipeline_class` looks up the `(config, framework, arch)` triple in `_PIPELINE_MAP`, a single explicit dict mapping each triple to `(module_path, class_name)`. `detect_arch()` returns `"thor"` / `"rtx_sm120"` / `"rtx_sm89"` / `"rtx_sm87"` from `torch.cuda.get_device_capability()` and is deliberately strict — silently falling back to the wrong backend would hide latency/correctness regressions.

External models register by mutating `_PIPELINE_MAP` at import time (no plugin manifest, no entry-points scanning). `docs/plugin_model_template.md` and `docs/adding_new_model.md` are the worked examples.

### The eight infrastructure components

```
1. Public API        flash_rt/api.py — load_model() + VLAModel.predict()
2. Dispatch map      flash_rt/hardware/__init__.py::_PIPELINE_MAP
3. Frontend          flash_rt/frontends/{torch,jax}/<model>_<arch>.py  ← per-(model,framework,hardware)
4. Weight loading    flash_rt/executors/weight_loader.py — declarative ModelWeightSpec
5. Attention backend flash_rt/hardware/backend.py — AttentionSpec → per-arch backend
6. Calibration       flash_rt/core/quant/calibrator.py — FP8/NVFP4 scale framework
7. CUDA Graph        flash_rt/core/cuda_graph.py — pointer-only forward capture
8. Kernel library    csrc/ → flash_rt/*.so — the compiled kernels
```

The **frontend is the only per-model file** — components 4–8 are shared infrastructure reused unchanged. Everything above it (1–2) is dispatch. A frontend is typically 800–1500 LOC of linear code: fill weights from the checkpoint, declare an `AttentionSpec`, run `_calibrate(sample_obs)`, capture the forward as a CUDA graph, expose duck-typed `set_prompt`/`infer`/`predict`. No inheritance hierarchy to fight.

Actual per-model forward composition lives in `flash_rt/models/<model>/pipeline_rtx.py` (dimension constants, kernel call ordering, attention backend selection); the frontend class (in `flash_rt/frontends/`) wires weights + calibration + graph capture + API surface around it and is what `_PIPELINE_MAP` points at. There is one frontend per `(framework, arch)` combo (e.g. `pi05_thor.py`, `pi05_rtx.py`, `pi05_rtx_fp16.py`, plus JAX variants).

Key contracts to preserve when touching components 4–8:

- **Weight loading** (`executors/weight_loader.py`): declarative `ModelWeightSpec` with `LayerBlock`/`Item` descriptions mapping checkpoint keys → module attributes, including transforms (`Transpose()`, `QuantFP8()`), fusion, and scale sinks. Framework-agnostic — the same spec works against safetensors (torch) or Orbax dict (JAX) by swapping the `WeightSource`. See `docs/extension/weight_spec.md`.
- **Attention backend** (`hardware/backend.py`): a `Protocol` — `get_slot_ptrs(site, layer)` / `run(site, layer, q_seq, ...)`. A *site* is a distinct attention shape (vision, encoder, decoder). The same pipeline source runs on Thor (CUTLASS FMHA / cuBLAS-decomposed) and RTX (vendored FA2) by swapping the backend implementation, selected by `hardware.make_attention_backend(arch, spec)`. Hardware-specific backends live in `flash_rt/hardware/{rtx,thor}/attn_backend*.py`. See `docs/extension/attention_backend.md`.
- **Calibration** (`core/quant/calibrator.py`): cache key `{ckpt_hash}_Se{N}.json` under `~/.flash_rt/calibration/`, shared across models/frameworks. Two-phase: amax measurement pass, then refit pass baking `alpha = act_scale × weight_scale` as host scalars into the graph. `clear_calibration()` is exposed for `recalibrate=True`. See `docs/extension/calibration.md` + `docs/calibration.md`.
- **CUDA Graph capture** (`core/cuda_graph.py`): the captured forward must take **only `int` device pointers** (no tensors) — enforced at capture to prevent allocations during replay. Optional tactic-stable re-capture (up to N) for Myelin/cuBLASLt non-determinism on Thor. The graph lives in memory for process lifetime; restart = re-capture. No `.engine` file, ever.
- **Kernel library**: the `.so` modules are a **stable API** — every shipped kernel preserves its signature across releases; new kernels are added freely, existing ones are never renamed without a deprecation cycle. `csrc/` is organized by op family (`gemm/`, `attention/`, `quantize/`, `conv/`, `kernels/`, ...). Full inventory: `docs/kernel_catalog.md`; fusion patterns & naming: `docs/kernel_fusion.md`.

### The `exec/` + `serving/` surface

`exec/` is a C ABI (Buffer / Graph / Plan + replay-time mechanism) that lets native C++/C hosts run captured graphs without Python. `docs/exec_contract.md` §9.2 is the checklist for touching it — the contract is deliberately stable: no scenario fields, no model names in the structs, hot-path never allocates. `serving/` hosts (qwen, robot, capsules) implement policy on top; tests that need serving-only deps must `pytest.importorskip(...)`.

### Fast-path env vars

Per-model behavior is toggled via `FLASHRT_*` / `FLASH_RT_*` env vars (e.g. `FLASHRT_ATTN_MODE`, `FLASHRT_FP8_GRAPH`, `FLASHRT_MANUAL_GRAPH`, `FLASHRT_DISABLE_FUSED_QUANT`, state-prompt and Motus stage knobs). They gate optional fast paths with correct fallbacks — grep before hardcoding a kernel-path switch into a model; `hasattr(fvk, "...")` is allowed only for optional fast paths, never as hardware routing for required behavior.

## Working conventions

- **Worktrees**: this session's dev happens in git worktrees under `.worktrees/` (branches `wt/*`) with `main` kept clean — follow that pattern for new feature branches.
- **Precision discipline**: kernel/quantization/graph changes must stay bit-exact or cos≥0.995 against the PyTorch/JAX reference (the standing gates: `tests/test_smolvla_precision.py`, `tests/test_all_models_precision.py`, `cpp/tests/gate_pi05_model_runtime_export.py`).
- **Kernel-stability rule**: never rename or resemantics an existing public kernel binding without a deprecation cycle; add new ones instead.
- **Docs stay in sync**: user-facing API changes, build-flow changes, supported hardware, and performance claims all require doc updates (README tables, `docs/` per-model usage). README latency tables state the metric they report (wall-clock `predict()` vs. pure graph replay) — keep them honest and labeled.
