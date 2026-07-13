"""FlashRT — RTX (consumer discrete GPU) SmolVLA inference pipeline.

Framework-agnostic pipeline for SmolVLA on consumer RTX GPUs (Blackwell SM120
/ Ada SM89, 5090 / 4090). Mirrors the ``flash_rt/models/pi05/pipeline_rtx.py``
design philosophy: the pipeline owns kernel composition, frontends own
weights/framework choice.

Architecture::

    vision (3x 512x512)                images
      │
      ├── patch_embed (16x16, 1024 patches) → (B, 3072, 768)
      ├── 12× SmolVLM2 vision layers (LayerNorm, GQA self-attn, SwiGLU FFN) → (B, 3072, 768)
      │
      ├── connector: pixel_shuffle(4) + Linear(12288→960) → (B, 192, 960)
      ├── prefix assembly: [img_tokens(192) | lang(48) | state(1)] → (B, 241, 960)
      │
      ├── VLM backbone: 16× SmolVLM2 layers (RMSNorm, GQA+RoPE self-attn, SwiGLU FFN)
      │                 → hidden (241, 960) + KV cache stored in backend
      │
      └── denoiser (10× Euler steps):
            noisy action (B, 50, 32)
              → time_embed + action_in_proj → (B, 50, 720)
              → 16× expert layers (alternating self/cross-attn to VLM KV, SwiGLU FFN)
              → action_out_proj → velocity v_t (B, 50, 32)
              → Euler step: noise += dt * v_t

All activations are BF16. The pipeline uses pointer-only interfaces via
``fvk.*`` kernels for norms, fused ops, and splits, ``gemm.bf16_nn`` for
GEMM, and ``attn.run()`` for flash attention.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════
#  Dimension constants
# ══════════════════════════════════════════════════════════════════════

# Vision encoder (SmolVLM2 custom vision, 12 layers)
VIS_L = 12            # smolvlm_vision layers
VIS_D = 768           # vision hidden dim
VIS_NH = 12           # vision attention heads
VIS_HD = 64           # head_dim = 768 / 12
VIS_FFN = 3072        # vision FFN intermediate (4x hidden)
VIS_PATCH = 16        # patch size
VIS_PATCH_FLAT = 768  # 3 * 16 * 16
NUM_PATCHES = 1024    # (512 / 16) ** 2

# VLM backbone (SmolVLM2 Llama-decoder, 16 of 32 layers)
VLM_L = 16           # SmolVLM2 layers used
VLM_D = 960          # vla_width / hidden_size
VLM_NH = 15          # num_attention_heads
VLM_NKV = 5          # num_key_value_heads (GQA ratio 3:1)
VLM_HD = 64          # head_dim
VLM_FFN = 2560       # intermediate_size

# Action expert (scaled copy of VLM config, hidden = 960 * 0.75)
EXP_L = 16           # expert layers (matching VLM_L)
EXP_D = 720          # expert hidden = round(960 * 0.75)
EXP_NH = 15          # expert attention heads (inherited from VLM)
EXP_NKV = 5          # expert KV heads (inherited from VLM)
EXP_HD = 64          # expert head_dim (inherited from VLM config)
EXP_Q_DIM = EXP_NH * EXP_HD   # 960 — q_proj projects FROM EXP_D TO EXP_Q_DIM
EXP_KV_DIM = EXP_NKV * EXP_HD  # 320 — k/v_proj projects from source to EXP_KV_DIM
EXP_FFN = 2048       # expert FFN intermediate

# Prefix and action dimensions
S_IMG = 192           # 3 cameras x 64 connector tokens
S_LANG = 48           # language tokens
S_STATE = 1           # state token
S_PREFIX = 241        # 192 + 48 + 1
TOKENS_PER_CAM = 64   # after pixel_shuffle(4): 1024 -> 64
PIXEL_SHUFFLE_DIM = 12288  # VIS_D * 4 * 4 = 768 * 16
CHUNK_SIZE = 50       # action chunk length
MAX_ACTION_DIM = 32   # max action dimension (padded)
TRUE_ACTION_DIM = 6   # true action DOF
NUM_STEPS = 10        # Euler denoising steps

# VLM KV cache dimensions
VLM_QKV_DIM = (VLM_NH + 2 * VLM_NKV) * VLM_HD  # (15 + 10) * 64 = 1600

# Expert attention dimensions
EXP_QKV_SA_DIM = (EXP_NH + 2 * EXP_NKV) * EXP_HD  # (15 + 10) * 64 = 1600


# ══════════════════════════════════════════════════════════════════════
#  Forward functions (pointer-only, no torch tensors)
# ══════════════════════════════════════════════════════════════════════

def _p(buf) -> int:
    """Extract raw device pointer (int) from a CudaBuffer or int."""
    if hasattr(buf, 'ptr'):
        return buf.ptr.value
    return int(buf)


def _vlm_kv_ptrs(attn_ptrs: dict, layer: int,
                 offset_tokens: int = 0) -> tuple[int, int]:
    """Compute (K_ptr, V_ptr) for a VLM backbone layer KV cache slice."""
    k_base = attn_ptrs["vlm_K"]
    v_base = attn_ptrs["vlm_V"]
    stride = attn_ptrs["vlm_kv_layer_stride_bytes"]
    tok_off = offset_tokens * VLM_NKV * VLM_HD * 2  # bf16
    return (k_base + layer * stride + tok_off,
            v_base + layer * stride + tok_off)


def _exp_kv_ptrs(attn_ptrs: dict, layer: int,
                 offset_tokens: int = 0) -> tuple[int, int]:
    """Compute (K_ptr, V_ptr) for an expert KV cache slice."""
    k_base = attn_ptrs["expert_K"]
    v_base = attn_ptrs["expert_V"]
    stride = attn_ptrs["expert_kv_layer_stride_bytes"]
    tok_off = offset_tokens * EXP_NKV * EXP_HD * 2
    return (k_base + layer * stride + tok_off,
            v_base + layer * stride + tok_off)


# ──────────────────────────────────────────────────────────────────────
#  Phase A: Vision encoder (SmolVLM2 custom vision, 12 layers)
# ──────────────────────────────────────────────────────────────────────

def vision_forward(gemm, fvk, bufs, weights, dims, stream=0, *,
                   attn=None):
    """Run the 12-layer SmolVLM2 vision encoder.

    Input:  ``bufs['observation_images_normalized']``
            ``(num_views, 3, 512, 512)`` bf16
    Output: ``bufs['vision_x']``
            ``(num_views * 1024, 768)`` bf16
    """
    n_cam = dims.get('num_cameras', 3)
    seq = n_cam * NUM_PATCHES  # 3072
    B = bufs
    W = weights
    attn_ptrs = attn.get_ptrs()

    # ── A1: Patch embedding (im2col + GEMM + bias + pos embed) ──
    fvk.patch_im2col(
        _p(B['observation_images_normalized']),
        _p(B['vision_patches']),
        n_cam, stream)
    gemm.bf16_nn(
        _p(B['vision_patches']),
        W['vision_patch_embedding_w'],
        _p(B['vision_x']),
        seq, VIS_D, VIS_PATCH_FLAT, stream=stream)
    fvk.bias_residual(
        _p(B['vision_x']),
        _p(B['vision_position_embedding']),
        W['vision_patch_embedding_b'],
        seq, VIS_D, stream=stream)

    # ── A2–A12: Transformer layers ──
    # Layer 0 pre-attn LayerNorm
    fvk.layer_norm(
        _p(B['vision_x']),
        W['vision_pre_attn_norm_w'][0],
        W['vision_pre_attn_norm_b'][0],
        _p(B['vision_x_norm']),
        seq, VIS_D, 1e-5, stream=stream)

    for i in range(VIS_L):
        _vision_layer(gemm, fvk, B, W, dims, i, seq, stream,
                      attn_ptrs, attn,
                      is_last=(i == VIS_L - 1))


def _vision_layer(gemm, fvk, B, W, dims, i, seq, stream,
                  attn_ptrs, attn, is_last=False):
    """One SmolVLM2 vision layer (LayerNorm, self-attn, SwiGLU FFN)."""
    # ── QKV GEMM ──
    gemm.bf16_nn(
        _p(B['vision_x_norm']), W['vision_attn_qkv_w'][i],
        _p(B['vision_QKV']),
        seq, 3 * VIS_D, VIS_D, stream=stream)
    fvk.add_bias_bf16(
        _p(B['vision_QKV']), W['vision_attn_qkv_b'][i],
        seq, 3 * VIS_D, stream=stream)

    # ── Split QKV into attention backend ──
    fvk.qkv_split(
        _p(B['vision_QKV']),
        attn_ptrs['vis_Q'], attn_ptrs['vis_K'], attn_ptrs['vis_V'],
        seq, VIS_D, VIS_D, VIS_D, stream=stream)

    # ── Self-attention (per-view batched) ──
    o_ptr = attn.run("vision", i, q_seq=NUM_PATCHES, stream=stream)

    # ── O projection → residual → LayerNorm pre-FFN ──
    gemm.bf16_nn(
        o_ptr, W['vision_attn_o_w'][i],
        _p(B['vision_x_norm']),
        seq, VIS_D, VIS_D, stream=stream)
    fvk.bias_residual(
        _p(B['vision_x']), _p(B['vision_x_norm']),
        W['vision_attn_o_b'][i], seq, VIS_D, stream=stream)
    fvk.layer_norm(
        _p(B['vision_x']),
        W['vision_pre_ffn_norm_w'][i],
        W['vision_pre_ffn_norm_b'][i],
        _p(B['vision_x_norm']),
        seq, VIS_D, 1e-5, stream=stream)

    # ── SwiGLU FFN ──
    # gate+up merged GEMM
    gemm.bf16_nn(
        _p(B['vision_x_norm']), W['vision_ffn_gate_up_w'][i],
        _p(B['vision_gate_merged']),
        seq, 2 * VIS_FFN, VIS_D, stream=stream)
    # silu(gate) * up
    fvk.silu_mul_split_fp16(
        _p(B['vision_gate_merged']),
        _p(B['vision_hidden']),
        seq, VIS_FFN, stream=stream)
    # down GEMM
    gemm.bf16_nn(
        _p(B['vision_hidden']), W['vision_ffn_down_w'][i],
        _p(B['vision_x_norm']),
        seq, VIS_D, VIS_FFN, stream=stream)

    # ── Residual ──
    if is_last:
        fvk.bias_residual(
            _p(B['vision_x']), _p(B['vision_x_norm']),
            W['vision_ffn_down_b'][i], seq, VIS_D, stream=stream)
    else:
        # bias_residual + next layer's pre-attn LayerNorm
        fvk.bias_residual(
            _p(B['vision_x']), _p(B['vision_x_norm']),
            W['vision_ffn_down_b'][i], seq, VIS_D, stream=stream)
        fvk.layer_norm(
            _p(B['vision_x']),
            W['vision_pre_attn_norm_w'][i + 1],
            W['vision_pre_attn_norm_b'][i + 1],
            _p(B['vision_x_norm']),
            seq, VIS_D, 1e-5, stream=stream)


# ──────────────────────────────────────────────────────────────────────
#  Phase B: Connector (pixel shuffle + modality projection)
# ──────────────────────────────────────────────────────────────────────

def connector_forward(gemm, fvk, bufs, weights, dims, stream=0):
    """Pixel-shuffle vision tokens and project to VLM dimension.

    For each of 3 cameras:
        (1024, 768) → pixel_unshuffle(4×4) → (64, 12288) → Linear → (64, 960)

    Output: ``bufs['img_tokens']`` ``(192, 960)`` bf16.
    """
    n_cam = dims.get('num_cameras', 3)
    n_tokens = n_cam * TOKENS_PER_CAM  # 192
    B = bufs
    W = weights

    # ── B1: Final LayerNorm on vision output ──
    fvk.layer_norm(
        _p(B['vision_x']),
        W['vision_final_norm_w'],
        W['vision_final_norm_b'],
        _p(B['vision_x_norm']),
        n_cam * NUM_PATCHES, VIS_D, 1e-5, stream=stream)

    # ── B2: Pixel unshuffle rearrange (1024 -> 64 tokens) ──
    # Rearranges from (n_cam * 1024, VIS_D) to (n_cam * 64, PIXEL_SHUFFLE_DIM).
    # The pixel_unshuffle kernel groups 4x4=16 adjacent patches into one
    # output token, concatenating their VIS_D-dim features.
    fvk.pixel_unshuffle(
        _p(B['vision_x_norm']),
        _p(B['connector_shuffled']),
        n_cam, VIS_PATCH, VIS_PATCH,  # 32x32 spatial grid
        VIS_D, 4, stream=stream)      # scale_factor=4

    # ── B3: Modality projection Linear(12288 → 960) ──
    # In SmolVLM2 this is ``nn.Linear(PIXEL_SHUFFLE_DIM, VLM_D, bias=False)``
    gemm.bf16_nn(
        _p(B['connector_shuffled']),
        W['connector_proj_w'],
        _p(B['img_tokens']),
        n_tokens, VLM_D, PIXEL_SHUFFLE_DIM, stream=stream)


# ──────────────────────────────────────────────────────────────────────
#  Phase C: Prefix assembly
# ──────────────────────────────────────────────────────────────────────

def prefix_assembly(fvk, bufs, weights, dims, stream=0):
    """Assemble the full prefix: [img_tokens | lang_embeds | state_token].

    The frontend is responsible for:
      - Writing language token embeddings into ``bufs['lang_embeds']``
        ``(S_LANG, VLM_D)`` bf16 (looked up from the token embedding table).
      - Writing the projected state embedding into ``bufs['state_embeds']``
        ``(1, VLM_D)`` bf16 (projected from raw state via nn.Linear(32, 960)).

    Output: ``bufs['prefix_x']`` ``(241, 960)`` bf16.
    """
    B = bufs
    seq_img = S_IMG    # 192
    seq_lang = S_LANG  # 48
    seq_tot = S_PREFIX  # 241

    # Copy img_tokens to prefix_x[0:192]
    fvk.gpu_copy(
        _p(B['img_tokens']),
        _p(B['prefix_x']),
        seq_img * VLM_D * 2, stream)

    # Copy lang embeddings to prefix_x[192:240]
    fvk.gpu_copy(
        _p(B['lang_embeds']),
        _p(B['prefix_x']) + seq_img * VLM_D * 2,
        seq_lang * VLM_D * 2, stream)

    # Copy projected state to prefix_x[240:241]
    fvk.gpu_copy(
        _p(B['state_embeds']),
        _p(B['prefix_x']) + (seq_img + seq_lang) * VLM_D * 2,
        S_STATE * VLM_D * 2, stream)


# ──────────────────────────────────────────────────────────────────────
#  Phase D: VLM backbone encoder (16× SmolVLM2 Llama-decoder layers)
# ──────────────────────────────────────────────────────────────────────

def vlm_encoder_forward(gemm, fvk, bufs, weights, dims, stream=0, *,
                         attn=None):
    """Run the 16-layer SmolVLM2 backbone over the prefix.

    Input:  ``bufs['prefix_x']`` ``(241, 960)`` bf16
    Output: VLM hidden states are stored in ``bufs['vlm_x']`` and the KV
            cache is written into the attention backend's VLM cache.
    """
    seq = dims.get('prefix_len', S_PREFIX)
    B = bufs
    W = weights
    attn_ptrs = attn.get_ptrs()

    # Copy prefix into vlm residual stream
    fvk.gpu_copy(
        _p(B['prefix_x']),
        _p(B['vlm_x']),
        seq * VLM_D * 2, stream)

    for i in range(VLM_L):
        _vlm_layer(gemm, fvk, B, W, dims, i, seq, stream,
                   attn_ptrs, attn)


def _vlm_layer(gemm, fvk, B, W, dims, i, seq, stream,
               attn_ptrs, attn):
    """One SmolVLM2 backbone layer (RMSNorm, GQA+RoPE, SwiGLU)."""
    qkv_dim = VLM_QKV_DIM  # 1600 = (15 + 10) * 64

    # ── D1: RMSNorm → QKV GEMM ──
    fvk.rms_norm(
        _p(B['vlm_x']),
        W['vlm_pre_attn_norm_w'][i],
        _p(B['vlm_x_norm']),
        seq, VLM_D, 1e-5, stream=stream)

    gemm.bf16_nn(
        _p(B['vlm_x_norm']),
        W['vlm_attn_qkv_w'][i],
        _p(B['vlm_QKV']),
        seq, qkv_dim, VLM_D, stream=stream)

    # ── D2: Split QKV + RoPE, write to VLM KV cache ──
    k_ptr, v_ptr = _vlm_kv_ptrs(attn_ptrs, i, offset_tokens=0)
    fvk.qkv_split_rope(
        _p(B['vlm_QKV']),
        _p(B['vlm_rope']),
        attn_ptrs['vlm_Q'] + i * attn_ptrs['vlm_q_layer_stride_bytes'],
        k_ptr, v_ptr,
        seq, VLM_NH * VLM_HD, VLM_NKV * VLM_HD, VLM_NKV * VLM_HD,
        VLM_HD, stream=stream)

    # ── D3: Self-attention (GQA) ──
    o_ptr = attn.run("vlm", i, q_seq=seq, stream=stream)

    # ── D4: O projection → residual ──
    gemm.bf16_nn(
        o_ptr,
        W['vlm_attn_o_proj_w'][i],
        _p(B['vlm_x_norm']),
        seq, VLM_D, VLM_NH * VLM_HD, stream=stream)
    fvk.residual_add(
        _p(B['vlm_x']), _p(B['vlm_x_norm']),
        seq * VLM_D, stream=stream)

    # ── D5: RMSNorm pre-FFN ──
    fvk.rms_norm(
        _p(B['vlm_x']),
        W['vlm_pre_ffn_norm_w'][i],
        _p(B['vlm_x_norm']),
        seq, VLM_D, 1e-5, stream=stream)

    # ── D6: SwiGLU FFN (merged gate+up) ──
    gemm.bf16_nn(
        _p(B['vlm_x_norm']),
        W['vlm_ffn_gate_up_w'][i],
        _p(B['vlm_gate_merged']),
        seq, 2 * VLM_FFN, VLM_D, stream=stream)
    fvk.silu_mul_split_fp16(
        _p(B['vlm_gate_merged']),
        _p(B['vlm_hidden']),
        seq, VLM_FFN, stream=stream)
    gemm.bf16_nn(
        _p(B['vlm_hidden']),
        W['vlm_ffn_down_proj_w'][i],
        _p(B['vlm_x_norm']),
        seq, VLM_D, VLM_FFN, stream=stream)

    # ── D7: Residual ──
    fvk.residual_add(
        _p(B['vlm_x']), _p(B['vlm_x_norm']),
        seq * VLM_D, stream=stream)


# ──────────────────────────────────────────────────────────────────────
#  Phase E: Expert layer (alternating self / cross-attention to VLM KV)
# ──────────────────────────────────────────────────────────────────────

def expert_layer_forward(gemm, fvk, bufs, weights, dims, li, stream=0, *,
                          attn=None):
    """Single expert layer.

    Even ``li`` (0, 2, 4, …): **cross-attention** to VLM KV cache.
        Q projects from expert hidden; K/V are read from VLM layer-``li`` KV
        cache and projected through the expert's own k_proj / v_proj adapters.

    Odd ``li`` (1, 3, 5, …): **self-attention** within the expert latent
        space with RoPE.

    Both paths: RMSNorm → attn → residual → RMSNorm → SwiGLU FFN → residual.
    """
    is_ca = (li % 2 == 0)  # even = cross-attention
    chunk = dims.get('chunk_size', CHUNK_SIZE)
    prefix = dims.get('prefix_len', S_PREFIX)
    exp_q_dim = EXP_Q_DIM   # 960
    exp_kv_dim = EXP_KV_DIM  # 320
    B = bufs
    W = weights
    attn_ptrs = attn.get_ptrs()

    # ── E1: RMSNorm pre-attention ──
    fvk.rms_norm(
        _p(B['expert_x']),
        W['expert_pre_attn_norm_w'][li],
        _p(B['expert_x_norm']),
        chunk, EXP_D, 1e-5, stream=stream)

    if is_ca:
        # ── E2-CA: Cross-attention to VLM KV ──

        # Q projection: expert hidden (chunk, EXP_D) → (chunk, EXP_Q_DIM)
        gemm.bf16_nn(
            _p(B['expert_x_norm']),
            W['expert_attn_q_proj_w'][li],
            _p(B['expert_Q']),
            chunk, exp_q_dim, EXP_D, stream=stream)

        # VLM K/V from layer li — each VLM layer's KV has dim VLM_NKV*VLM_HD
        vlm_k_ptr, vlm_v_ptr = _vlm_kv_ptrs(attn_ptrs, li, offset_tokens=0)
        # Expert K/V cache destination at layer li
        exp_k_ptr, exp_v_ptr = _exp_kv_ptrs(attn_ptrs, li, offset_tokens=0)

        # K projection: VLM KV (prefix, VLM_NKV*HD) → (prefix, EXP_KV_DIM)
        gemm.bf16_nn(
            vlm_k_ptr,
            W['expert_attn_k_proj_w'][li],
            exp_k_ptr,
            prefix, exp_kv_dim, VLM_NKV * VLM_HD, stream=stream)
        # V projection
        gemm.bf16_nn(
            vlm_v_ptr,
            W['expert_attn_v_proj_w'][li],
            exp_v_ptr,
            prefix, exp_kv_dim, VLM_NKV * VLM_HD, stream=stream)

        # Copy Q to attention backend's expert Q slot
        q_layer_stride = attn_ptrs.get('expert_q_layer_stride_bytes',
                                       chunk * exp_q_dim * 2)
        fvk.gpu_copy(
            _p(B['expert_Q']),
            attn_ptrs['expert_Q'] + li * q_layer_stride,
            chunk * exp_q_dim * 2, stream)

        # Run cross-attention (Q from expert, K/V from projected VLM cache)
        o_ptr = attn.run("expert", li, q_seq=chunk,
                         kv_seq=prefix, stream=stream)

    else:
        # ── E2-SA: Self-attention with RoPE ──

        # Merged QKV GEMM
        gemm.bf16_nn(
            _p(B['expert_x_norm']),
            W['expert_attn_qkv_w'][li],
            _p(B['expert_QKV']),
            chunk, EXP_QKV_SA_DIM, EXP_D, stream=stream)

        # Split QKV with RoPE, write to expert KV cache
        exp_k_ptr, exp_v_ptr = _exp_kv_ptrs(attn_ptrs, li, offset_tokens=0)
        q_layer_stride = attn_ptrs.get('expert_q_layer_stride_bytes',
                                       chunk * exp_q_dim * 2)
        fvk.qkv_split_rope(
            _p(B['expert_QKV']),
            _p(B['expert_rope']),
            attn_ptrs['expert_Q'] + li * q_layer_stride,
            exp_k_ptr, exp_v_ptr,
            chunk, exp_q_dim, exp_kv_dim, exp_kv_dim, EXP_HD, stream=stream)

        # Run self-attention
        o_ptr = attn.run("expert", li, q_seq=chunk, stream=stream)

    # ── E3: O projection (EXP_Q_DIM → EXP_D) ──
    gemm.bf16_nn(
        o_ptr,
        W['expert_attn_o_proj_w'][li],
        _p(B['expert_x_norm']),
        chunk, EXP_D, exp_q_dim, stream=stream)

    # ── E4: Residual + RMSNorm pre-FFN ──
    fvk.residual_add(
        _p(B['expert_x']), _p(B['expert_x_norm']),
        chunk * EXP_D, stream=stream)
    fvk.rms_norm(
        _p(B['expert_x']),
        W['expert_pre_ffn_norm_w'][li],
        _p(B['expert_x_norm']),
        chunk, EXP_D, 1e-5, stream=stream)

    # ── E5: SwiGLU FFN ──
    gemm.bf16_nn(
        _p(B['expert_x_norm']),
        W['expert_ffn_gate_up_w'][li],
        _p(B['expert_gate_merged']),
        chunk, 2 * EXP_FFN, EXP_D, stream=stream)
    fvk.silu_mul_split_fp16(
        _p(B['expert_gate_merged']),
        _p(B['expert_hidden']),
        chunk, EXP_FFN, stream=stream)
    gemm.bf16_nn(
        _p(B['expert_hidden']),
        W['expert_ffn_down_proj_w'][li],
        _p(B['expert_x_norm']),
        chunk, EXP_D, EXP_FFN, stream=stream)

    # ── E6: Residual ──
    fvk.residual_add(
        _p(B['expert_x']), _p(B['expert_x_norm']),
        chunk * EXP_D, stream=stream)


# ──────────────────────────────────────────────────────────────────────
#  Phase F: Denoiser step (single Euler step)
# ──────────────────────────────────────────────────────────────────────

def denoiser_step(gemm, fvk, bufs, weights, dims, stream=0, *,
                   attn=None):
    """Single flow-matching denoising step.

    Input/Output: ``bufs['diffusion_noise']`` ``(1, chunk_size, 32)`` bf16
        — read as noisy action, overwritten with ``noise + dt * v_t``.

    Steps:
        1. Embed noisy action + timestep → (chunk, EXP_D)
        2. Run 16 expert layers
        3. Action out projection (EXP_D → 32)
        4. Euler update: noise += dt * v_t

    The timestep is read from ``bufs['timestep']`` (scalar bf16) and the
    scalar ``dt = -1/NUM_STEPS`` is baked in via a pre-scaled output weight
    (the frontend pre-multiplies ``action_out_proj_w`` by ``-1/num_steps``).
    """
    chunk = dims.get('chunk_size', CHUNK_SIZE)
    B = bufs
    W = weights

    # ── F1: Action input projection (32 → EXP_D) ──
    gemm.bf16_nn(
        _p(B['diffusion_noise']),
        W['action_in_proj_w'],
        _p(B['expert_x']),
        chunk, EXP_D, MAX_ACTION_DIM, stream=stream)
    fvk.add_bias_bf16(
        _p(B['expert_x']),
        W['action_in_proj_b'],
        chunk, EXP_D, stream=stream)

    # ── F2: Add timestep embedding ──
    # timestep_emb is a (chunk, EXP_D) BF16 buffer pre-computed by the
    # frontend using sinusoidal encoding and an MLP.
    fvk.residual_add(
        _p(B['expert_x']),
        _p(B['timestep_emb']),
        chunk * EXP_D, stream=stream)

    # ── F3: 16 expert layers ──
    for li in range(EXP_L):
        expert_layer_forward(gemm, fvk, B, W, dims, li, stream, attn=attn)

    # ── F4: Action output projection (EXP_D → 32) ──
    gemm.bf16_nn(
        _p(B['expert_x']),
        W['action_out_proj_w'],
        _p(B['action_velocity']),
        chunk, MAX_ACTION_DIM, EXP_D, stream=stream)
    fvk.add_bias_bf16(
        _p(B['action_velocity']),
        W['action_out_proj_b'],
        chunk, MAX_ACTION_DIM, stream=stream)

    # ── F5: Euler step: noise += velocity (velocity is pre-scaled by -1/N) ──
    fvk.residual_add(
        _p(B['diffusion_noise']),
        _p(B['action_velocity']),
        chunk * MAX_ACTION_DIM, stream=stream)


# ══════════════════════════════════════════════════════════════════════
#  SmolvlaPipeline class
# ══════════════════════════════════════════════════════════════════════

class SmolvlaPipeline:
    """SmolVLA inference pipeline for RTX (Blackwell / Ada) consumer GPUs.

    Composes ``flash_rt_kernels`` kernels + ``GemmRunner`` cuBLASLt calls +
    an injected :class:`~flash_rt.hardware.rtx.attn_backend.AttnBackend`
    into the full vision → connector → VLM → denoiser flow.

    Args:
        bufs:     Dict of pre-allocated ``CudaBuffer`` working buffers.
        weights:  Dict of weight pointers (see weight schema below).
        dims:     Dict of dimension overrides (e.g. ``{'num_cameras': 3}``).
        use_fp8:  Enable FP8 E4M3 quantization for large GEMMs.

    Weight schema (all pointers to BF16 device memory unless noted):

    **Vision (12 layers indexed ``[0..11]``):**
        vision_patch_embedding_w     ``(768, 768)``
        vision_patch_embedding_b     ``(768,)``
        vision_pre_attn_norm_w[L]    ``(768,)`` LayerNorm weight
        vision_pre_attn_norm_b[L]    ``(768,)`` LayerNorm bias
        vision_attn_qkv_w[L]         ``(2304, 768)``  merged QKV
        vision_attn_qkv_b[L]         ``(2304,)``
        vision_attn_o_w[L]           ``(768, 768)``
        vision_attn_o_b[L]           ``(768,)``
        vision_pre_ffn_norm_w[L]     ``(768,)``
        vision_pre_ffn_norm_b[L]     ``(768,)``
        vision_ffn_gate_up_w[L]      ``(6144, 768)`` merged gate+up (2*3072)
        vision_ffn_down_w[L]         ``(768, 3072)``
        vision_ffn_down_b[L]         ``(768,)``
        vision_final_norm_w          ``(768,)``
        vision_final_norm_b          ``(768,)``

    **Connector:**
        connector_proj_w             ``(960, 12288)``

    **VLM backbone (16 layers indexed ``[0..15]``):**
        vlm_pre_attn_norm_w[L]       ``(960,)`` RMSNorm weight
        vlm_attn_qkv_w[L]            ``(1600, 960)``  merged QKV (15+5+5)*64
        vlm_attn_o_proj_w[L]         ``(960, 960)``
        vlm_pre_ffn_norm_w[L]        ``(960,)``
        vlm_ffn_gate_up_w[L]         ``(5120, 960)`` merged gate+up
        vlm_ffn_down_proj_w[L]       ``(960, 2560)``

    **Expert (16 layers):**
        expert_pre_attn_norm_w[L]    ``(720,)``
        expert_attn_qkv_w[odd]       ``(1600, 720)`` merged QKV for SA
        expert_attn_q_proj_w[even]   ``(960, 720)`` Q-only for CA
        expert_attn_k_proj_w[even]   ``(320, 320)`` VLM KV → expert K
        expert_attn_v_proj_w[even]   ``(320, 320)`` VLM KV → expert V
        expert_attn_o_proj_w[L]      ``(720, 960)``
        expert_pre_ffn_norm_w[L]     ``(720,)``
        expert_ffn_gate_up_w[L]      ``(4096, 720)`` merged gate+up
        expert_ffn_down_proj_w[L]    ``(720, 2048)``

    **Denoiser:**
        action_in_proj_w             ``(720, 32)``
        action_in_proj_b             ``(720,)``
        action_out_proj_w            ``(32, 720)``
        action_out_proj_b            ``(32,)``
    """

    def __init__(self, bufs, weights, dims, use_fp8=False):
        self.bufs = bufs
        self.weights = weights
        self.dims = dims
        self.use_fp8 = bool(use_fp8)

    def forward(self, gemm, fvk, stream=0, *, attn=None):
        """Run the full SmolVLA pipeline.

        The frontend must have written inputs:
            - ``bufs['observation_images_normalized']``  (normalized images)
            - ``bufs['diffusion_noise']``                 (initial noise)
            - ``bufs['lang_embeds']``                     (language embeddings)
            - ``bufs['state_embeds']``                    (projected state)
            - ``bufs['timestep_emb']``                    (per-step time embeddings)

        The frontend must also have pre-computed:
            - ``bufs['vlm_rope']``     RoPE cos/sin for the prefix length
            - ``bufs['expert_rope']``  RoPE cos/sin for the chunk positions
            - ``bufs['vision_position_embedding']``  expanded pos embeds

        After forward, ``bufs['diffusion_noise']`` contains the denoised action.

        Returns:
            int: device pointer of the action output buffer.
        """
        B = self.bufs
        W = self.weights
        D = self.dims

        vision_forward(gemm, fvk, B, W, D, stream, attn=attn)
        connector_forward(gemm, fvk, B, W, D, stream)
        prefix_assembly(fvk, B, W, D, stream)
        vlm_encoder_forward(gemm, fvk, B, W, D, stream, attn=attn)

        num_steps = D.get('num_steps', NUM_STEPS)
        for _ in range(num_steps):
            denoiser_step(gemm, fvk, B, W, D, stream, attn=attn)

        return _p(B['diffusion_noise'])

    # ── Convenience accessors ──

    @property
    def input_images_buf(self):
        """Pipeline input: observation images (num_views, 3, 512, 512) bf16."""
        return self.bufs['observation_images_normalized']

    @property
    def input_noise_buf(self):
        """Pipeline input/output: diffusion noise (1, chunk_size, 32) bf16."""
        return self.bufs['diffusion_noise']

    @property
    def output_action_buf(self):
        """Alias for ``input_noise_buf`` after forward."""
        return self.bufs['diffusion_noise']
