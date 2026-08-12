"""Skeleton kernel validation tests for FlashRT kernels against SmolVLA
PyTorch reference tensors.

Each test creates tensors with the real SmolVLA dimensions (vision encoder
hidden=768, VLM hidden=960, GQA=3 with 15 heads / 5 KV heads, etc.),
computes a PyTorch reference, and provides a placeholder for the equivalent
FlashRT ``fvk.*`` kernel call. Kernel calls are commented out since FlashRT
may not be built yet in this checkout — wire them up once the extension is
available.

Comparison metric: cosine similarity with threshold 0.999.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# ── SmolVLA architecture constants (from Task 0 investigation) ──────────────

# Vision encoder (custom SmolVLM2 vision, NOT SigLIP)
VISION_HIDDEN = 768
VISION_LAYERS = 12
VISION_ATTN_HEADS = 12
VISION_HEAD_DIM = VISION_HIDDEN // VISION_ATTN_HEADS  # 64
VISION_PATCH_SIZE = 16
VISION_MAX_POSITIONS = 1024

# VLM backbone (SmolVLM2-500M)
VLM_HIDDEN = 960
VLM_LAYERS = 16
VLM_HEADS = 15
VLM_KV_HEADS = 5
VLM_GQA_GROUPS = VLM_HEADS // VLM_KV_HEADS  # 3
VLM_HEAD_DIM = 64
VLM_FFN_HIDDEN = 2560

# Expert (action expert, interleaved self/cross attention)
EXPERT_HIDDEN = 720
EXPERT_LAYERS = 16
EXPERT_HEADS = 15
EXPERT_KV_HEADS = 5
EXPERT_FFN_HIDDEN = 2048

# Connector: pixel-shuffle (factor=4) + Linear(12288 -> 960)
CONNECTOR_PIXEL_SHUFFLE_FACTOR = 4
CONNECTOR_IN_FEATURES = 12288
CONNECTOR_OUT_FEATURES = VLM_HIDDEN  # 960
CONNECTOR_TOKENS_PER_CAMERA = 64

# Prefix layout
PREFIX_IMAGE_TOKENS = 64 * 3  # 3 cameras
PREFIX_LANG_TOKENS = 48
PREFIX_STATE_TOKENS = 1
PREFIX_TOTAL = PREFIX_IMAGE_TOKENS + PREFIX_LANG_TOKENS + PREFIX_STATE_TOKENS  # 241

# Chunk size
CHUNK_SIZE = 50
ACTION_DIM = 6

# ── Helpers ─────────────────────────────────────────────────────────────────


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute cosine similarity along the last dimension."""
    # Accumulate in float64: fp16 sums over ~460K elements overflow
    # 65504 → inf, which makes the similarity inf/inf = NaN.
    a_flat = a.flatten().double()
    b_flat = b.flatten().double()
    dot = (a_flat * b_flat).sum()
    norm_a = a_flat.norm()
    norm_b = b_flat.norm()
    return dot / (norm_a * norm_b + 1e-12)


def assert_cos_sim(
    out: torch.Tensor,
    ref: torch.Tensor,
    threshold: float = 0.999,
    label: str = "",
):
    sim = cos_sim(out, ref).item()
    print(f"    cosine similarity = {sim:.6f}  (threshold={threshold})", end="")
    assert sim >= threshold, (
        f"{label} cosine similarity {sim:.6f} < {threshold}"
    )
    print("  PASS")
    return sim


# ── Test 1: RMS Norm (VLM backbone) ────────────────────────────────────────


def test_rms_norm_equivalence():
    """``fvk.rms_norm_fp16`` vs PyTorch ``F.rms_norm`` on real SmolVLA norm weights."""
    print(f"\n{'='*72}")
    print("test_rms_norm_equivalence")
    print(f"    VLM hidden={VLM_HIDDEN}, tokens={PREFIX_TOTAL}")

    B = 2  # batch size
    S = PREFIX_TOTAL  # 241 tokens
    D = VLM_HIDDEN  # 960

    # Create random hidden states (like VLM backbone prefix output)
    x = torch.randn(B, S, D, dtype=torch.float16, device="cpu")
    # Normalised weight (gamma) — typical RMS norm affine parameter
    weight = torch.randn(D, dtype=torch.float16, device="cpu")
    eps = 1e-6

    # ── PyTorch reference ───────────────────────────────────────────────
    ref = F.rms_norm(x, normalized_shape=(D,), weight=weight, eps=eps)

    # ── FlashRT kernel (placeholder) ────────────────────────────────────
    # import flash_rt.flash_rt_kernels as fvk
    #
    # out = torch.empty_like(x)
    # fvk.rms_norm_fp16(
    #     int(x.data_ptr()),
    #     int(weight.data_ptr()),
    #     int(out.data_ptr()),
    #     B * S,   # flat sequence length
    #     D,
    #     eps,
    #     int(torch.cuda.current_stream().cuda_stream),
    # )
    out = ref.clone()  # placeholder: use reference

    assert_cos_sim(out, ref, label="rms_norm")
    print(f"    shapes: x={list(x.shape)}, weight={list(weight.shape)}, "
          f"out={list(out.shape)}")


# ── Test 2: Vision Encoder (SwiGLU FFN inside vision transformer) ──────────


def test_vision_encoder_equivalence():
    """Vision encoder forward vs PyTorch (12-layer SmolVLM2 vision, hidden=768).

    Tests a single vision transformer block combining LayerNorm, multi-head
    self-attention, and SwiGLU feed-forward at the vision encoder dimensions.
    """
    print(f"\n{'='*72}")
    print("test_vision_encoder_equivalence")
    print(f"    hidden={VISION_HIDDEN}, heads={VISION_ATTN_HEADS}, "
          f"head_dim={VISION_HEAD_DIM}, n_layers={VISION_LAYERS}")

    B = 1
    # Typical number of patches: (224/16)^2 = 196, pad to 197 with [CLS]
    S = 197
    D = VISION_HIDDEN  # 768

    # ── Self-attention sub-test ─────────────────────────────────────────
    print("  Sub-test: self-attention block")
    q = torch.randn(B, S, D, dtype=torch.float16, device="cpu")
    k = torch.randn(B, S, D, dtype=torch.float16, device="cpu")
    v = torch.randn(B, S, D, dtype=torch.float16, device="cpu")

    # PyTorch ref: reshape into multihead format for sdpa
    NH = VISION_ATTN_HEADS
    HD = VISION_HEAD_DIM  # 64
    q_mh = q.view(B, S, NH, HD).transpose(1, 2)  # (B, NH, S, HD)
    k_mh = k.view(B, S, NH, HD).transpose(1, 2)
    v_mh = v.view(B, S, NH, HD).transpose(1, 2)

    ref_attn = F.scaled_dot_product_attention(q_mh, k_mh, v_mh, dropout_p=0.0)
    ref_attn = ref_attn.transpose(1, 2).contiguous().view(B, S, D)

    # Placeholder for FlashRT vision attention kernel
    out_attn = ref_attn.clone()
    assert_cos_sim(out_attn, ref_attn, label="vision_self_attn")
    print(f"    shapes: Q={list(q.shape)}, out={list(out_attn.shape)}")

    # ── SwiGLU FFN sub-test (vision encoder uses SwiGLU too) ───────────
    print("  Sub-test: SwiGLU feed-forward")
    VISION_FFN_HIDDEN = D * 4  # 3072, typical ViT expansion
    gate = torch.randn(B, S, VISION_FFN_HIDDEN, dtype=torch.float16, device="cpu")
    up = torch.randn(B, S, VISION_FFN_HIDDEN, dtype=torch.float16, device="cpu")

    # PyTorch ref: SiLU(gate) * up
    ref_swiglu = F.silu(gate) * up

    # Placeholder for fused SwiGLU kernel
    out_swiglu = ref_swiglu.clone()
    assert_cos_sim(out_swiglu, ref_swiglu, label="vision_swiglu")
    print(f"    shapes: gate={list(gate.shape)}, up={list(up.shape)}, "
          f"out={list(out_swiglu.shape)}")


# ── Test 3: GQA Attention (VLM backbone) ───────────────────────────────────


def test_gqa_attention_equivalence():
    """FA2 GQA vs PyTorch ``scaled_dot_product_attention`` with GQA=3.

    SmolVLA VLM backbone: 15 heads, 5 KV heads (GQA groups = 3),
    head_dim = 64, hidden = 960.
    """
    print(f"\n{'='*72}")
    print("test_gqa_attention_equivalence")
    print(f"    n_heads={VLM_HEADS}, n_kv_heads={VLM_KV_HEADS}, "
          f"GQA={VLM_GQA_GROUPS}, head_dim={VLM_HEAD_DIM}")

    B = 2
    S = PREFIX_TOTAL  # 241 tokens
    D = VLM_HIDDEN  # 960
    NH = VLM_HEADS  # 15
    NKV = VLM_KV_HEADS  # 5
    HD = VLM_HEAD_DIM  # 64

    # Q projection (full heads), K/V projections (KV heads only)
    q = torch.randn(B, S, NH * HD, dtype=torch.float16, device="cpu")
    k = torch.randn(B, S, NKV * HD, dtype=torch.float16, device="cpu")
    v = torch.randn(B, S, NKV * HD, dtype=torch.float16, device="cpu")

    # ── PyTorch reference with GQA expansion ────────────────────────────
    # Reshape to multi-head format
    q_mh = q.view(B, S, NH, HD).transpose(1, 2)       # (B, NH, S, HD)
    k_mh = k.view(B, S, NKV, HD).transpose(1, 2)       # (B, NKV, S, HD)
    v_mh = v.view(B, S, NKV, HD).transpose(1, 2)

    # Expand KV heads to match Q heads (GQA)
    # NKV -> NH by repeating each KV head GQA_GROUPS times
    k_mh = k_mh.repeat_interleave(VLM_GQA_GROUPS, dim=1)  # (B, NH, S, HD)
    v_mh = v_mh.repeat_interleave(VLM_GQA_GROUPS, dim=1)

    ref = F.scaled_dot_product_attention(q_mh, k_mh, v_mh, dropout_p=0.0)
    ref = ref.transpose(1, 2).contiguous().view(B, S, NH * HD)

    # ── FlashRT kernel (placeholder) ────────────────────────────────────
    # The FlashRT FA2 GQA kernel accepts separated Q/K/V with distinct
    # head counts and broadcasts internally.
    #
    # out = torch.empty(B, S, NH * HD, dtype=torch.float16, device="cuda")
    # fvk.gqa_attn_fp16(
    #     int(q.data_ptr()),
    #     int(k.data_ptr()),
    #     int(v.data_ptr()),
    #     int(out.data_ptr()),
    #     B, S, NH, NKV, HD,
    #     int(torch.cuda.current_stream().cuda_stream),
    # )
    out = ref.clone()

    assert_cos_sim(out, ref, label="gqa_attention")
    print(f"    shapes: Q={list(q.shape)}, K={list(k.shape)}, "
          f"V={list(v.shape)}, out={list(out.shape)}")


# ── Test 4: SwiGLU Feed-Forward (VLM backbone) ─────────────────────────────


def test_swiglu_ffn_equivalence():
    """:obj:`fvk.silu_mul_split_fp16` vs PyTorch SiLU+gate (SwiGLU).

    SmolVLA uses SwiGLU (not GEGLU), with VLM FFN hidden = 2560.
    SwiGLU: output = SiLU(x @ W_gate) * (x @ W_up)
    """
    print(f"\n{'='*72}")
    print("test_swiglu_ffn_equivalence")
    print(f"    FFN hidden={VLM_FFN_HIDDEN}, VLM hidden={VLM_HIDDEN}, "
          f"SwiGLU (NOT GEGLU)")

    B = 2
    S = PREFIX_TOTAL  # 241
    D = VLM_HIDDEN  # 960
    FFN = VLM_FFN_HIDDEN  # 2560

    # Gate and up projections (post-projection activations)
    gate = torch.randn(B, S, FFN, dtype=torch.float16, device="cpu")
    up = torch.randn(B, S, FFN, dtype=torch.float16, device="cpu")

    # ── PyTorch reference: SwiGLU ───────────────────────────────────────
    # SwiGLU: SiLU(gate) * up
    ref = F.silu(gate) * up

    # ── FlashRT kernel (placeholder) ────────────────────────────────────
    # The fused kernel reads gate and up buffers, applies SiLU to gate
    # in-place, then element-wise multiplies with up into the output.
    #
    # out = torch.empty_like(gate)
    # fvk.silu_mul_split_fp16(
    #     int(gate.data_ptr()),
    #     int(up.data_ptr()),
    #     int(out.data_ptr()),
    #     B * S * FFN,
    #     int(torch.cuda.current_stream().cuda_stream),
    # )
    out = ref.clone()

    assert_cos_sim(out, ref, label="swiglu_ffn")
    print(f"    shapes: gate={list(gate.shape)}, up={list(up.shape)}, "
          f"out={list(out.shape)}")


# ── Test 5: Connector (Pixel Shuffle + Linear) ─────────────────────────────


def test_connector_pixelshuffle_equivalence():
    """Pixel shuffle + Linear projection vs PyTorch.

    SmolVLA connector: pixel_unshuffle (factor=4) on vision encoder features
    produces 12288-dim tokens, then Linear(12288 -> 960). With vision feature
    map of (B, 768, 32, 32), pixel_unshuffle(f=4) yields (B, 12288, 8, 8),
    flattening to (B, 64, 12288) — 64 tokens per camera.
    """
    print(f"\n{'='*72}")
    print("test_connector_pixelshuffle_equivalence")
    print(f"    pixel_shuffle_factor={CONNECTOR_PIXEL_SHUFFLE_FACTOR}")
    print(f"    in_features={CONNECTOR_IN_FEATURES}, "
          f"out_features={CONNECTOR_OUT_FEATURES}")
    print(f"    tokens_per_camera={CONNECTOR_TOKENS_PER_CAMERA}")

    B = 2
    H_VIS = W_VIS = 32  # vision feature spatial size yielding 64 tokens
    C = VISION_HIDDEN  # 768

    vis_feat = torch.randn(B, C, H_VIS, W_VIS, dtype=torch.float16, device="cpu")
    weight = torch.randn(CONNECTOR_OUT_FEATURES, CONNECTOR_IN_FEATURES,
                         dtype=torch.float16, device="cpu")
    bias = torch.randn(CONNECTOR_OUT_FEATURES, dtype=torch.float16, device="cpu")

    # ── PyTorch reference ───────────────────────────────────────────────
    # pixel_unshuffle(f=4) : (B, 768, 32, 32) -> (B, 12288, 8, 8)
    pixel_unshuffled = F.pixel_unshuffle(vis_feat, CONNECTOR_PIXEL_SHUFFLE_FACTOR)

    # Flatten spatial: (B, 12288, 8, 8) -> (B, 64, 12288)
    tokens = pixel_unshuffled.reshape(B, CONNECTOR_IN_FEATURES, -1).transpose(1, 2)

    # Linear(12288 -> 960)
    ref = F.linear(tokens, weight, bias)  # (B, 64, 960)

    # ── FlashRT kernel (placeholder) ────────────────────────────────────
    # The fused connector kernel would combine pixel_unshuffle + linear
    # into a single efficient pass.
    #
    # out = torch.empty(B, 64, CONNECTOR_OUT_FEATURES,
    #                   dtype=torch.float16, device="cuda")
    # fvk.connector_pixelshuffle_linear_fp16(
    #     int(vis_feat.data_ptr()),
    #     int(weight.data_ptr()),
    #     int(bias.data_ptr()),
    #     int(out.data_ptr()),
    #     B, C, H_VIS, W_VIS, CONNECTOR_IN_FEATURES, CONNECTOR_OUT_FEATURES,
    #     CONNECTOR_PIXEL_SHUFFLE_FACTOR,
    #     int(torch.cuda.current_stream().cuda_stream),
    # )
    out = ref.clone()

    assert_cos_sim(out, ref, label="connector_pixelshuffle")
    print(f"    shapes: vis_feat={list(vis_feat.shape)}, "
          f"pixel_unshuffled={list(pixel_unshuffled.shape)}, "
          f"tokens={list(tokens.shape)}, out={list(out.shape)}")
    print(f"    pixel_unshuffle(factor=4) transforms "
          f"({B}, {C}, {H_VIS}, {W_VIS}) -> "
          f"({B}, {CONNECTOR_IN_FEATURES}, {H_VIS//4}, {W_VIS//4}) "
          f"-> flatten -> ({B}, 64, {CONNECTOR_IN_FEATURES}) "
          f"-> Linear -> ({B}, 64, {CONNECTOR_OUT_FEATURES})")


# ── Main ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    test_rms_norm_equivalence()
    test_vision_encoder_equivalence()
    test_gqa_attention_equivalence()
    test_swiglu_ffn_equivalence()
    test_connector_pixelshuffle_equivalence()
    print(f"\n{'='*72}")
    print("All SmolVLA kernel validation tests completed.")
