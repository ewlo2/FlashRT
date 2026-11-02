"""Weight loading + norm-stats validation for SmolVLA converter.

Validates every transformation applied by ``convert_smolvla_safetensors()``
against the actual converter output keys (NOT the old pre-fusion names):

  - Vision: patch-embed permute ``(768,3,16,16) -> (16,16,3,768)``,
    QKV merge (12 heads, no GQA), fc1 -> gate_up, stacked norms
  - Connector: ``connector_proj_w`` only (SmolVLM2 has NO connector bias)
  - VLM: QKV merge with RoPE interleave (15 Q heads / 5 KV heads),
    SwiGLU gate+up merge, no QKV bias, embedding + final norm
  - Expert: odd = cross-attention (k/v (320,320), q/k/v separate, no merged
    qkv), even = self-attention (k/v (720,320), merged qkv (720,1600) for
    qkv_split_rope, None on CA)
  - Action head: state/action_in/action_out/time_mlp projections with
    ``-1/num_steps`` pre-scaling on action_out
  - Static buffers: ``time_embeds`` (10, 720), vlm/expert RoPE tables
  - NO ``lm_head`` key

Plus a LeRobot norm-stats section exercising ``read_smolvla_config`` +
``load_smolvla_norm_stats`` (MEAN_STD, multi-domain) and the
``unnormalize_actions_mean_std`` round-trip.

Run:
    cd /home/edmund/FlashRT
    python tests/test_smolvla_weight_loading.py
"""

from __future__ import annotations

import os
import pathlib
import traceback
import sys

import numpy as np
import torch

# ── Checkpoint resolution ─────────────────────────────────────────────────

CHECKPOINT = os.environ.get(
    "SMOLVLA_CHECKPOINT",
    os.path.expanduser(
        "~/.cache/huggingface/hub/models--lerobot--smolvla_base/snapshots/"
        "c83c3163b8ca9b7e67c509fffd9121e66cb96205"
    ),
)


def _ckpt_available() -> bool:
    return os.path.isdir(CHECKPOINT) and os.path.isfile(
        os.path.join(CHECKPOINT, "model.safetensors")
    )


def _flashrt_built() -> bool:
    try:
        import flash_rt  # noqa: F401
        return True
    except ImportError:
        return False


# ── Architecture constants (from the pipeline module, single source) ──────

from flash_rt.models.smolvla.pipeline_rtx import (  # noqa: E402
    VIS_L, VIS_D, VIS_NH, VIS_HD, VIS_FFN,
    VLM_L, VLM_D, VLM_NH, VLM_NKV, VLM_HD, VLM_FFN,
    EXP_L, EXP_D, EXP_NH, EXP_NKV, EXP_HD, EXP_FFN,
    EXP_Q_DIM, EXP_KV_DIM, EXP_QKV_SA_DIM,
    S_PREFIX, CHUNK_SIZE, MAX_ACTION_DIM, NUM_STEPS,
)

NUM_STEPS = 10  # denoiser steps for Euler pre-scaling
VLM_QKV_OUT = VLM_D + VLM_NKV * VLM_HD * 2  # 960 + 320 + 320
VISION_QKV_OUT = 3 * VIS_D                     # 2304
VISION_FFN_OUT = VIS_FFN                       # 3072 (plain MLP, no gate/up)


# ── Helpers ───────────────────────────────────────────────────────────────

def _check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _load_raw() -> dict:
    """Raw safetensors keyed by short name (as the converter sees it)."""
    from safetensors import safe_open
    path = os.path.join(CHECKPOINT, "model.safetensors")
    with safe_open(path, framework="pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}


def _convert() -> dict:
    from flash_rt.frontends.torch.smolvla_rtx import convert_smolvla_safetensors
    return convert_smolvla_safetensors(os.path.join(CHECKPOINT, "model.safetensors"))


# ═══════════════════════════════════════════════════════════════════════════
# Tests
# ═══════════════════════════════════════════════════════════════════════════


def test_checkpoint_exists():
    """Sanity check: the SmolVLA checkpoint is available."""
    _check(_ckpt_available(), f"SmolVLA checkpoint not found at {CHECKPOINT}")
    size_mb = os.path.getsize(
        os.path.join(CHECKPOINT, "model.safetensors")) / (1024 * 1024)
    print(f"  Checkpoint ok ({size_mb:.0f} MB)")


def test_flashrt_import():
    """FlashRT Python module is importable (>= build)."""
    _check(_flashrt_built(), "FlashRT not importable — build & pip install first")
    print("  FlashRT import ok")


def test_vision_patch_embedding_permute():
    """Vision patch embedding: (768,3,16,16) → (16,16,3,768) for im2col."""
    if not (_ckpt_available() and _flashrt_built()):
        print("  (skipped — missing deps)")
        return
    weights = _convert()
    pe_w = weights["vision_patch_embedding_w"]
    _check(pe_w.shape == (16, 16, 3, VIS_D),
           f"Expected (16,16,3,768), got {tuple(pe_w.shape)}")

    raw = _load_raw()
    expected = raw[
        "model.vlm_with_expert.vlm.model.vision_model.embeddings.patch_embedding.weight"
    ].permute(2, 3, 1, 0).contiguous()
    _check(torch.equal(pe_w, expected.to(pe_w.dtype)),
           "vision_patch_embedding permute mismatch")

    # Position embedding is a singleton (1024, 768)
    _check(weights["vision_position_embedding"].shape == (1024, VIS_D),
           f"vision_position_embedding shape "
           f"{tuple(weights['vision_position_embedding'].shape)}")
    print("  Vision patch embedding permute ok")


def test_vision_weights():
    """Vision stacked weights: QKV merge, gate_up from fc1, norms."""
    if not (_ckpt_available() and _flashrt_built()):
        print("  (skipped — missing deps)")
        return
    weights = _convert()
    raw = _load_raw()

    qkv_w = weights["vision_attn_qkv_w"]
    _check(qkv_w.shape == (VIS_L, VIS_D, VISION_QKV_OUT),
           f"vision qkv shape {tuple(qkv_w.shape)}")
    # Bit-exact merge for layer 0: cat(q,k,v, dim=0).t()
    strip = "model.vlm_with_expert.vlm.model.vision_model.encoder.layers.0.self_attn."
    q = raw[strip + "q_proj.weight"]
    k = raw[strip + "k_proj.weight"]
    v = raw[strip + "v_proj.weight"]
    expected = torch.cat([q, k, v], dim=0).t()
    _check(torch.equal(qkv_w[0], expected.to(qkv_w.dtype)),
           "vision QKV merge mismatch")
    _check(weights["vision_attn_qkv_b"].shape == (VIS_L, VISION_QKV_OUT),
           "vision qkv bias shape")

    _check(weights["vision_attn_o_w"].shape == (VIS_L, VIS_D, VIS_D),
           "vision o shape")
    _check(weights["vision_ffn_gate_up_w"].shape
           == (VIS_L, VIS_D, VISION_FFN_OUT),
           "vision gate_up shape")
    # fc2 (768 → 3072) transposed: (VIS_FFN, VIS_D) per layer
    _check(weights["vision_ffn_down_w"].shape == (VIS_L, VIS_FFN, VIS_D),
           f"vision ffn down shape {tuple(weights['vision_ffn_down_w'].shape)}")
    for key in ("vision_pre_attn_norm_w", "vision_pre_ffn_norm_w",
                "vision_final_norm_w"):
        _check(weights[key].shape[-1] == VIS_D,
               f"{key} shape {tuple(weights[key].shape)}")
    print("  Vision stacked weights ok")


def test_connector():
    """Connector: Linear(12288, 960); SmolVLM2 has NO connector bias."""
    if not (_ckpt_available() and _flashrt_built()):
        print("  (skipped — missing deps)")
        return
    weights = _convert()
    raw = _load_raw()

    cw = weights["connector_proj_w"]
    _check(cw.shape == (12288, VLM_D),
           f"connector shape {tuple(cw.shape)}")
    expected = raw[
        "model.vlm_with_expert.vlm.model.connector.modality_projection.proj.weight"
    ].t()
    _check(torch.equal(cw, expected.to(cw.dtype)),
           "connector weight mismatch")
    _check(cw.dtype == torch.bfloat16,
           f"Connector should be BF16, got {cw.dtype}")
    _check("connector_proj_b" not in weights,
           "connector must not expose a bias (SmolVLM2 has none)")
    print("  Connector weight ok (no bias)")


def test_vlm_weights():
    """VLM stacked weights: QKV merge w/ RoPE interleave, gate_up, no bias."""
    if not (_ckpt_available() and _flashrt_built()):
        print("  (skipped — missing deps)")
        return
    from flash_rt.frontends.torch.smolvla_rtx import _interleave_qk
    weights = _convert()
    raw = _load_raw()

    qkv_w = weights["vlm_attn_qkv_w"]
    _check(qkv_w.shape == (VLM_L, VLM_D, VLM_QKV_OUT),
           f"vlm qkv shape {tuple(qkv_w.shape)}")
    # Bit-exact merge for layer 0, replicating the converter's order:
    # interleave(q).float(), interleave(k).float(), v.float() → cat(dim=0).t()
    strip = "model.vlm_with_expert.vlm.model.text_model.layers.0.self_attn."
    q = _interleave_qk(raw[strip + "q_proj.weight"].float(), VLM_NH)
    k = _interleave_qk(raw[strip + "k_proj.weight"].float(), VLM_NKV)
    v = raw[strip + "v_proj.weight"].float()
    expected = torch.cat([q, k, v], dim=0).t().to(qkv_w.dtype)
    _check(torch.equal(qkv_w[0], expected),
           "VLM QKV merge / RoPE interleave mismatch")

    g_w = weights["vlm_ffn_gate_w"]
    u_w = weights["vlm_ffn_up_w"]
    _check(g_w.shape == (VLM_L, VLM_D, VLM_FFN),
           f"vlm gate shape {tuple(g_w.shape)}")
    _check(u_w.shape == (VLM_L, VLM_D, VLM_FFN),
           f"vlm up shape {tuple(u_w.shape)}")
    strip = "model.vlm_with_expert.vlm.model.text_model.layers.0.mlp."
    gate = raw[strip + "gate_proj.weight"]
    up = raw[strip + "up_proj.weight"]
    _check(torch.equal(g_w[0], gate.t().to(g_w.dtype)),
           "VLM gate split mismatch")
    _check(torch.equal(u_w[0], up.t().to(u_w.dtype)),
           "VLM up split mismatch")

    _check(weights["vlm_attn_o_proj_w"].shape == (VLM_L, VLM_D, VLM_D),
           "vlm o shape")
    _check(weights["vlm_ffn_down_proj_w"].shape == (VLM_L, VLM_FFN, VLM_D),
           f"vlm ffn down shape {tuple(weights['vlm_ffn_down_proj_w'].shape)}")
    _check("vlm_attn_qkv_b" not in weights,
           "VLM QKV must not expose a bias (SmolLM2 has none)")
    _check(weights["embedding_weight"].ndim == 2
           and weights["embedding_weight"].shape[1] == VLM_D,
           f"embedding_weight shape {tuple(weights['embedding_weight'].shape)}")
    _check(weights["vlm_final_norm_w"].shape == (VLM_D,),
           "vlm_final_norm shape")
    print("  VLM stacked weights ok")


def test_expert_parity():
    """Expert per-layer lists: odd=CA (k/v (320,320)), even=SA (720,320)."""
    if not (_ckpt_available() and _flashrt_built()):
        print("  (skipped — missing deps)")
        return
    weights = _convert()

    q_list = weights["expert_q_weights"]
    k_list = weights["expert_k_weights"]
    v_list = weights["expert_v_weights"]
    o_list = weights["expert_o_weights"]
    merged = weights["expert_qkv_merged"]
    _check(len(q_list) == EXP_L, f"expected {EXP_L} expert q, got {len(q_list)}")

    for i in range(EXP_L):
        is_ca = (i % 2 == 1)
        _check(q_list[i].shape == (EXP_D, EXP_Q_DIM),
               f"layer {i} q shape {tuple(q_list[i].shape)}")
        kv_shape = ((EXP_KV_DIM, EXP_KV_DIM) if is_ca
                    else (EXP_D, EXP_KV_DIM))
        _check(k_list[i].shape == kv_shape,
               f"layer {i} k shape {tuple(k_list[i].shape)} (CA={is_ca})")
        _check(v_list[i].shape == kv_shape,
               f"layer {i} v shape {tuple(v_list[i].shape)} (CA={is_ca})")
        _check(o_list[i].shape == (EXP_Q_DIM, EXP_D),
               f"layer {i} o shape {tuple(o_list[i].shape)}")
        if is_ca:
            _check(merged[i] is None,
                   f"CA layer {i} must have no merged qkv, got a tensor")
        else:
            _check(merged[i] is not None
                   and merged[i].shape == (EXP_D, EXP_QKV_SA_DIM),
                   f"SA layer {i} merged qkv shape "
                   f"{None if merged[i] is None else tuple(merged[i].shape)}")

    _check(weights["expert_ffn_gate_w"].shape
           == (EXP_L, EXP_D, EXP_FFN),
           "expert gate shape")
    _check(weights["expert_ffn_up_w"].shape
           == (EXP_L, EXP_D, EXP_FFN),
           "expert up shape")
    _check(weights["expert_ffn_down_proj_w"].shape == (EXP_L, EXP_FFN, EXP_D),
           f"expert ffn down shape {tuple(weights['expert_ffn_down_proj_w'].shape)}")
    _check(weights["expert_final_norm_w"].shape == (EXP_D,),
           "expert_final_norm shape")
    print("  Expert SA/CA parity ok")


def test_expert_gate_up_split():
    """Expert SwiGLU gate/up split weights, bit-exact for layer 0."""
    if not (_ckpt_available() and _flashrt_built()):
        print("  (skipped — missing deps)")
        return
    weights = _convert()
    raw = _load_raw()

    g_w = weights["expert_ffn_gate_w"][0]
    u_w = weights["expert_ffn_up_w"][0]
    strip = "model.vlm_with_expert.lm_expert.layers.0.mlp."
    gate = raw[strip + "gate_proj.weight"]
    up = raw[strip + "up_proj.weight"]
    _check(torch.equal(g_w, gate.t().to(g_w.dtype)),
           "Expert gate split mismatch")
    _check(torch.equal(u_w, up.t().to(u_w.dtype)),
           "Expert up split mismatch")
    print("  Expert gate/up split ok")


def test_action_head():
    """Action head projections (in, out) layout, incl. -1/num_steps.

    The converter stores all action-head weights transposed from the
    raw PyTorch (out, in) layout to (in, out) = GEMM B=(K,N), matching
    ``gemm.bf16_nn`` (D = A(M,K) @ B(K,N), row-major, no transpose).
    """
    if not (_ckpt_available() and _flashrt_built()):
        print("  (skipped — missing deps)")
        return
    weights = _convert()
    raw = _load_raw()

    _check(weights["state_proj_w"].shape == (MAX_ACTION_DIM, VLM_D),
           f"state_proj shape {tuple(weights['state_proj_w'].shape)}")
    _check(weights["action_in_proj_w"].shape == (MAX_ACTION_DIM, EXP_D),
           f"action_in_proj shape {tuple(weights['action_in_proj_w'].shape)}")
    _check(weights["action_out_proj_w"].shape == (EXP_D, MAX_ACTION_DIM),
           f"action_out_proj shape {tuple(weights['action_out_proj_w'].shape)}")
    # time_mlp_in maps [time_emb(720); action(720)] -> (1440, 720)
    _check(weights["action_time_mlp_in_w"].shape == (2 * EXP_D, EXP_D),
           f"action_time_mlp_in shape {tuple(weights['action_time_mlp_in_w'].shape)}")
    _check(weights["action_time_mlp_out_w"].shape == (EXP_D, EXP_D),
           f"action_time_mlp_out shape {tuple(weights['action_time_mlp_out_w'].shape)}")

    # Pre-scaling: raw * (-1/num_steps), computed in bf16 like the converter
    scale = -1.0 / NUM_STEPS
    aop = weights["action_out_proj_w"]
    raw_w = raw["model.action_out_proj.weight"]
    expected_w = (raw_w.to(torch.bfloat16).t() * scale)
    _check(torch.equal(aop, expected_w),
           f"action_out_proj weight pre-scale mismatch (factor={scale})")
    raw_b = raw["model.action_out_proj.bias"]
    expected_b = (raw_b.to(torch.bfloat16) * scale)
    _check(torch.equal(weights["action_out_proj_b"], expected_b),
           "action_out_proj bias pre-scale mismatch")
    print(f"  Action head ok (pre-scale factor={scale})")


def test_static_buffers():
    """time_embeds (10, 720) and RoPE tables."""
    if not (_ckpt_available() and _flashrt_built()):
        print("  (skipped — missing deps)")
        return
    weights = _convert()
    _check(weights["time_embeds"].shape == (NUM_STEPS, EXP_D),
           f"time_embeds shape {tuple(weights['time_embeds'].shape)}")
    _check(weights["vlm_rope"].shape == (S_PREFIX, VLM_HD),
           f"vlm_rope shape {tuple(weights['vlm_rope'].shape)}")
    # 291 rows: 241 prefix positions + 50 suffix positions (SA RoPE at
    # positions 241..290, CA Q RoPE at 0..49)
    _check(weights["expert_rope"].shape == (S_PREFIX + CHUNK_SIZE, EXP_HD),
           f"expert_rope shape {tuple(weights['expert_rope'].shape)}")
    print("  Static buffers ok")


def test_no_lm_head():
    """The converter must not expose an lm_head (decoder-only head unused)."""
    if not (_ckpt_available() and _flashrt_built()):
        print("  (skipped — missing deps)")
        return
    weights = _convert()
    _check("lm_head_w" not in weights and "lm_head" not in weights,
           "converter must not emit lm_head keys")
    print("  No lm_head ok")


# ── LeRobot norm-stats (MEAN_STD, multi-domain) ───────────────────────────

def test_read_smolvla_config():
    """Config reader resolves dims/views from config.json + processor JSONs."""
    if not _flashrt_built():
        print("  (skipped — flash_rt not built)")
        return
    from flash_rt.core.utils.norm_stats import read_smolvla_config
    cfg = read_smolvla_config(CHECKPOINT)
    _check(cfg.get("action_dim") == 6, f"action_dim {cfg.get('action_dim')}")
    _check(cfg.get("state_dim") == 6, f"state_dim {cfg.get('state_dim')}")
    _check(cfg.get("num_views") == 3, f"num_views {cfg.get('num_views')}")
    _check(len(cfg.get("camera_keys", [])) == 3, "camera_keys")
    _check(cfg.get("chunk_size") == 50, f"chunk_size {cfg.get('chunk_size')}")
    _check(cfg.get("max_action_dim") == 32, "max_action_dim")
    _check(cfg.get("max_state_dim") == 32, "max_state_dim")
    _check(cfg.get("tokenizer_name")
           == "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
           f"tokenizer_name {cfg.get('tokenizer_name')}")
    _check(cfg.get("tokenizer_max_length") == 48, "tokenizer_max_length")
    print("  read_smolvla_config ok "
          "(action 6, state 6, 3 views, chunk 50, SmolVLM2 tok/48)")


def test_norm_stats_default_domain():
    """Default domain = first sorted ('so100'); MEAN_STD len 6; no state."""
    if not _flashrt_built():
        print("  (skipped — flash_rt not built)")
        return
    from flash_rt.core.utils.norm_stats import load_smolvla_norm_stats
    stats = load_smolvla_norm_stats(CHECKPOINT)
    _check(stats["domain"] == "so100",
           f"expected default domain 'so100', got {stats['domain']!r}")
    _check(len(stats["available_domains"]) >= 3,
           f"expected >=3 domains, got {stats['available_domains']}")
    _check(len(stats["actions"]["mean"]) == 6,
           f"action mean len {len(stats['actions']['mean'])}")
    _check(len(stats["actions"]["std"]) == 6,
           f"action std len {len(stats['actions']['std'])}")
    _check(stats["state"] is None,
           "base ckpt ships no state stats (identity pass-through)")
    print(f"  Norm stats default domain ok: {stats['domain']} "
          f"({len(stats['available_domains'])} domains)")


def test_norm_stats_domain_override():
    """Explicit domain selects different stats; unknown domain raises."""
    if not _flashrt_built():
        print("  (skipped — flash_rt not built)")
        return
    from flash_rt.core.utils.norm_stats import load_smolvla_norm_stats
    default = load_smolvla_norm_stats(CHECKPOINT)
    alt = load_smolvla_norm_stats(CHECKPOINT, domain="so100-blue")
    _check(alt["domain"] == "so100-blue", f"domain {alt['domain']!r}")
    _check(alt["actions"]["mean"] != default["actions"]["mean"],
           "so100-blue stats should differ from so100")
    try:
        load_smolvla_norm_stats(CHECKPOINT, domain="no_such_domain")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown domain must raise ValueError")
    print("  Norm stats domain override ok")


def test_mean_std_round_trip():
    """unnormalize_actions_mean_std inverts (x - mean) / std."""
    if not _flashrt_built():
        print("  (skipped — flash_rt not built)")
        return
    from flash_rt.core.utils.actions import unnormalize_actions_mean_std
    from flash_rt.core.utils.norm_stats import load_smolvla_norm_stats
    stats = load_smolvla_norm_stats(CHECKPOINT)
    mean = np.asarray(stats["actions"]["mean"], dtype=np.float32)
    std = np.asarray(stats["actions"]["std"], dtype=np.float32)

    rng = np.random.default_rng(0)
    actions = rng.normal(size=(50, 6)).astype(np.float32)
    normalized = (actions - mean) / std
    back = unnormalize_actions_mean_std(normalized, mean, std)
    # The checkpoint stores fp64 stats; production truncates to fp32, so the
    # round trip is exact only to float32 precision (stats ~1e2 magnitude
    # ⇒ ~1e-5 abs error) — assert that, not fp64 exactness.
    _check(np.allclose(back, actions, atol=2e-5, rtol=1e-6),
           "MEAN_STD round-trip mismatch")
    # No clipping: out-of-range values pass through
    big = np.full((2, 6), 3.0, dtype=np.float32)
    _check(np.allclose(
        unnormalize_actions_mean_std(big, mean, std), 3.0 * std + mean),
        "unnormalize must not clip")
    print("  MEAN_STD round-trip ok")


# ═══════════════════════════════════════════════════════════════════════════

TESTS = [
    test_checkpoint_exists,
    test_flashrt_import,
    test_vision_patch_embedding_permute,
    test_vision_weights,
    test_connector,
    test_vlm_weights,
    test_expert_parity,
    test_expert_gate_up_split,
    test_action_head,
    test_static_buffers,
    test_no_lm_head,
    test_read_smolvla_config,
    test_norm_stats_default_domain,
    test_norm_stats_domain_override,
    test_mean_std_round_trip,
]


def main():
    passed = 0
    skipped = 0
    for t in TESTS:
        try:
            t()
            passed += 1
            print(f"  PASS  {t.__name__}")
        except Exception:
            msg = traceback.format_exc()
            if "(skipped" in msg:
                skipped += 1
                print(f"  SKIP  {t.__name__}")
            else:
                print(f"  FAIL  {t.__name__}")
                print(msg)
    total = len(TESTS)
    print(f"\n{passed}/{total} passed ({skipped} skipped)")
    sys.exit(0 if passed + skipped == total else 1)


if __name__ == "__main__":
    main()
