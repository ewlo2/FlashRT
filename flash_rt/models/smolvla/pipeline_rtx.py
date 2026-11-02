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
              → action_in_proj, time-MLP (per-step sinusoidal) → (B, 50, 720)
              → 16× expert layers (alternating self/cross-attn to VLM KV, SwiGLU FFN)
              → expert final norm → action_out_proj → velocity v_t (B, 50, 32)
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
VIS_GRID = 32         # patches per side: 512 / 16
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
    """Extract raw device pointer (int) from a CudaBuffer, torch tensor, or int.

    ``data_ptr()`` is used for tensors (honoring view offsets); plain
    ``int()`` must not be used on a single-element CUDA tensor — it
    copies the VALUE host-side instead of yielding a pointer.
    """
    if hasattr(buf, 'ptr'):
        return buf.ptr.value
    if hasattr(buf, 'data_ptr'):
        return int(buf.data_ptr())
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
    # SmolVLM2 geometry: (nv, 3, 512, 512) bf16 NCHW → (nv*1024, 768)
    # patches of 16×16×3, order (ph, pw, c) — matches the converter's
    # patch_embedding_w permute (768, 3, 16, 16) -> (16, 16, 3, 768).
    fvk.patch_im2col_bf16(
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
    """One SmolVLM2 vision layer (LayerNorm, self-attn, GELU FFN)."""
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

    # ── GELU FFN (SigLIP fc1 → gelu_tanh → fc2) ──
    # Plain MLP: fc1 GEMM writes a tightly-packed (seq, VIS_FFN) buffer
    # (the converter stores fc1.t(), NOT a merged gate+up), gelu_inplace
    # (PytorchGELUTanh formula) applies in place, and the down GEMM reads
    # it with the correct row stride. cuBLASLt bias epilogues return
    # CUBLAS_NOT_SUPPORTED for bf16 here (same note as lingbot/kernel_ops.py),
    # so bias is a separate add.
    gemm.bf16_nn(
        _p(B['vision_x_norm']), W['vision_ffn_gate_up_w'][i],
        _p(B['vision_gate_merged']),
        seq, VIS_FFN, VIS_D, stream=stream)
    fvk.add_bias_bf16(
        _p(B['vision_gate_merged']), W['vision_ffn_gate_up_b'][i],
        seq, VIS_FFN, stream=stream)
    fvk.gelu_inplace(
        _p(B['vision_gate_merged']), seq * VIS_FFN, stream=stream)
    # down GEMM
    gemm.bf16_nn(
        _p(B['vision_gate_merged']), W['vision_ffn_down_w'][i],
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
    fvk.pixel_unshuffle_bf16(
        _p(B['vision_x_norm']),
        _p(B['connector_shuffled']),
        n_cam, VIS_GRID, VIS_GRID,    # 32x32 spatial grid
        VIS_D, 4, stream=stream)      # scale_factor=4

    # ── B3: Modality projection Linear(12288 → 960) ──
    # In SmolVLM2 this is ``nn.Linear(PIXEL_SHUFFLE_DIM, VLM_D, bias=False)``
    gemm.bf16_nn(
        _p(B['connector_shuffled']),
        W['connector_proj_w'],
        _p(B['img_tokens']),
        n_tokens, VLM_D, PIXEL_SHUFFLE_DIM, stream=stream)

    # ── B4: Normalize image embeddings (reference ``embed_prefix``) ──
    # ``img_emb *= sqrt(img_emb_dim)`` — the reference scales the connector
    # output by sqrt(960) right after embed_image; lang embeds get the same
    # scaling in the frontend's ``_embed_prompt``.
    fvk.scale_bf16(
        _p(B['img_tokens']), n_tokens * VLM_D, 960.0 ** 0.5, stream)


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

    The prefix is COMPACTED to the real rows only — ``[img 192 | lang P |
    state]`` — because the reference mask excludes padded language rows
    from every attention: ``dims['lang_len']`` is the real prompt length
    and the state token sits at row 192+P (= the reference's position
    ``sum(pad_masks) - 1``). Output: ``bufs['prefix_x']`` ``(193+P, 960)``
    bf16 with the state row at index 192+P.
    """
    B = bufs
    seq_img = S_IMG    # 192
    seq_lang = dims.get('lang_len', S_LANG)  # P — real prompt tokens only
    seq_tot = seq_img + seq_lang + S_STATE   # 193 + P

    # gpu_copy(dst, src, nbytes, stream) — dst first, matching the binding
    # (``csrc/bindings.cpp``) and every other pipeline.

    # Copy img_tokens to prefix_x[0:192]
    fvk.gpu_copy(
        _p(B['prefix_x']),
        _p(B['img_tokens']),
        seq_img * VLM_D * 2, stream)

    # Copy lang embeddings to prefix_x[192:192+P]
    fvk.gpu_copy(
        _p(B['prefix_x']) + seq_img * VLM_D * 2,
        _p(B['lang_embeds']),
        seq_lang * VLM_D * 2, stream)

    # Copy projected state to prefix_x[192+P] (reference position 192+P;
    # rows 192+P..239 are masked padding and never exist in this layout)
    fvk.gpu_copy(
        _p(B['prefix_x']) + (seq_img + seq_lang) * VLM_D * 2,
        _p(B['state_embeds']),
        S_STATE * VLM_D * 2, stream)


# ──────────────────────────────────────────────────────────────────────
#  Phase D: VLM backbone encoder (16× SmolVLM2 Llama-decoder layers)
# ──────────────────────────────────────────────────────────────────────

def vlm_encoder_forward(gemm, fvk, bufs, weights, dims, stream=0, *,
                         attn=None):
    """Run the 16-layer SmolVLM2 backbone over the prefix.

    Input:  ``bufs['prefix_x']`` ``(241, 960)`` bf16
    Output: Final-normed hidden states in ``bufs['vlm_x_norm']`` (the
            reference applies ``models[i].norm`` to the prefix stream); the
            KV cache is written into the attention backend's VLM cache.
    """
    seq = dims.get('prefix_len', S_PREFIX)
    B = bufs
    W = weights
    attn_ptrs = attn.get_ptrs()

    # Copy prefix into vlm residual stream (gpu_copy: dst, src)
    fvk.gpu_copy(
        _p(B['vlm_x']),
        _p(B['prefix_x']),
        seq * VLM_D * 2, stream)

    for i in range(VLM_L):
        _vlm_layer(gemm, fvk, B, W, dims, i, seq, stream,
                   attn_ptrs, attn)

    # Final RMSNorm (``text_model.norm``) — the reference z is the output of
    # the VLM's final norm over the prefix stream, and the frontend extracts
    # z from ``vlm_x_norm``.
    fvk.rms_norm(
        _p(B['vlm_x']),
        W['vlm_final_norm_w'],
        _p(B['vlm_x_norm']),
        seq, VLM_D, 1e-5, stream=stream)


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

    # ── D6: SwiGLU FFN ──
    # silu_mul_qwen36_bf16 reads flat contiguous gate/up halves, which a
    # single merged (seq, 2FFN) gemm output does not provide for seq > 1
    # (halves are strided per row — that convention is seq=1-only). Emit
    # gate/up as two gemms into flat halves of the merged buffer, matching
    # the pi05 multi-row convention; the converter stores gate/up as
    # separate (K, N) weights.
    gemm.bf16_nn(
        _p(B['vlm_x_norm']),
        W['vlm_ffn_gate_w'][i],
        _p(B['vlm_gate_merged']),
        seq, VLM_FFN, VLM_D, stream=stream)
    gemm.bf16_nn(
        _p(B['vlm_x_norm']),
        W['vlm_ffn_up_w'][i],
        _p(B['vlm_gate_merged']) + 2 * seq * VLM_FFN,
        seq, VLM_FFN, VLM_D, stream=stream)
    # silu(gate) * up — up half at byte offset 2*seq*VLM_FFN
    fvk.silu_mul_qwen36_bf16(
        _p(B['vlm_gate_merged']),
        _p(B['vlm_gate_merged']) + 2 * seq * VLM_FFN,
        _p(B['vlm_hidden']),
        seq * VLM_FFN, stream=stream)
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

    Odd ``li`` (1, 3, 5, …): **cross-attention** to VLM KV cache.
        Q projects from expert hidden; K/V are read from VLM layer-``li`` KV
        cache and projected through the expert's own k_proj / v_proj adapters.

    Even ``li`` (0, 2, 4, …): **self-attention** within the expert latent
        space with RoPE (suffix positions 193+P..242+P, the reference's
        ``prefix_offsets + cumsum - 1``), K/V = VLM layer-``li`` prefix
        cache (already RoPE'd at 0..192+P) + expert suffix K/V.

    Both paths: RMSNorm → attn → residual → RMSNorm → SwiGLU FFN → residual.
    """
    is_ca = (li % 2 == 1)  # odd = cross-attention (reference parity)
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

        # Q RoPE at positions 0..49 — the reference re-bases the suffix
        # position ids to zero for cross-attention
        # (``expert_position_id - min`` in forward_cross_attn_layer).
        # rope_apply also writes K; route it to a dedicated scratch.
        fvk.rope_apply(
            _p(B['expert_rope']),
            _p(B['expert_Q']),
            _p(B['expert_rope_scratch']),
            chunk, EXP_NH, EXP_HD, stream=stream)

        # VLM K/V from layer li — each VLM layer's KV has dim VLM_NKV*VLM_HD
        vlm_k_ptr, vlm_v_ptr = _vlm_kv_ptrs(attn_ptrs, li, offset_tokens=0)
        # Expert K/V cache destination at layer li
        exp_k_ptr, exp_v_ptr = _exp_kv_ptrs(attn_ptrs, li, offset_tokens=0)

        # K projection: VLM KV (prefix, VLM_NKV*HD) → (prefix, EXP_KV_DIM).
        # No RoPE on K — the VLM cache is already RoPE'd at 0..192+P and
        # the reference applies no additional rope to the cross K.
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

        # Copy Q to attention backend's expert Q slot (gpu_copy: dst, src)
        q_layer_stride = attn_ptrs.get('expert_q_layer_stride_bytes',
                                       chunk * exp_q_dim * 2)
        fvk.gpu_copy(
            attn_ptrs['expert_Q'] + li * q_layer_stride,
            _p(B['expert_Q']),
            chunk * exp_q_dim * 2, stream)

        # Run cross-attention (Q from expert, K/V from projected VLM cache).
        # Mask: suffix rows attend all prefix cols (full bidirectional) —
        # plain non-causal FA2 with kv = prefix only.
        o_ptr = attn.run("expert", li, q_seq=chunk,
                         kv_seq=prefix, stream=stream)

    else:
        # ── E2-SA: Self-attention with RoPE ──

        # Prefix K/V come from VLM layer-``li``'s own projections over the
        # prefix (RoPE'd at 0..240) — the reference caches exactly these in
        # the prefix pass and cats them under the suffix K/V. Copy the VLM
        # cache rows into the expert K/V slot first.
        vlm_k_ptr, vlm_v_ptr = _vlm_kv_ptrs(attn_ptrs, li, offset_tokens=0)
        exp_k_ptr, exp_v_ptr = _exp_kv_ptrs(attn_ptrs, li, offset_tokens=0)
        kv_bytes = prefix * EXP_NKV * EXP_HD * 2
        fvk.gpu_copy(exp_k_ptr, vlm_k_ptr, kv_bytes, stream)
        fvk.gpu_copy(exp_v_ptr, vlm_v_ptr, kv_bytes, stream)

        # Merged QKV GEMM
        gemm.bf16_nn(
            _p(B['expert_x_norm']),
            W['expert_attn_qkv_w'][li],
            _p(B['expert_QKV']),
            chunk, EXP_QKV_SA_DIM, EXP_D, stream=stream)

        # Split QKV with RoPE at suffix positions 193+P..242+P, write K/V
        # at rows 193+P..242+P (after the copied prefix rows). The devpos
        # kernel writes Q at rows 0..seq and K/V at rows devpos[0]+row; the
        # rope table pointer (expert_rope_sa, refreshed per prompt length)
        # is offset to row 193+P so rope_base = row 0..49 maps to the
        # reference's global suffix positions.
        q_layer_stride = attn_ptrs.get('expert_q_layer_stride_bytes',
                                       chunk * exp_q_dim * 2)
        fvk.qkv_split_rope_devpos(
            _p(B['expert_QKV']),
            _p(B['expert_rope_sa']),
            attn_ptrs['expert_Q'] + li * q_layer_stride,
            exp_k_ptr, exp_v_ptr,
            _p(B['expert_kv_offset']),
            chunk, exp_q_dim, exp_kv_dim, exp_kv_dim, EXP_HD, stream=stream)

        # Run self-attention over the full K/V (prefix + suffix).
        # FA2 causal with seqlen_q=50 < seqlen_k=291 implements exactly the
        # reference mask — suffix rows attend all 241 prefix cols (causal
        # diagonal offset) + causal suffix — via mask.h's
        # ``col_idx_limit_right = row + 1 + seqlen_k - seqlen_q``.
        o_ptr = attn.run("expert", li, q_seq=chunk,
                         kv_seq=prefix + chunk, causal=True, stream=stream)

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
    # Same flat-block convention as the VLM FFN (D6): silu_mul reads flat
    # contiguous halves, so gate/up are two gemms into flat halves of the
    # merged buffer; converter stores gate/up as separate (K, N) weights.
    gemm.bf16_nn(
        _p(B['expert_x_norm']),
        W['expert_ffn_gate_w'][li],
        _p(B['expert_gate_merged']),
        chunk, EXP_FFN, EXP_D, stream=stream)
    gemm.bf16_nn(
        _p(B['expert_x_norm']),
        W['expert_ffn_up_w'][li],
        _p(B['expert_gate_merged']) + 2 * chunk * EXP_FFN,
        chunk, EXP_FFN, EXP_D, stream=stream)
    # silu(gate) * up (up half at byte offset 2*chunk*EXP_FFN)
    fvk.silu_mul_qwen36_bf16(
        _p(B['expert_gate_merged']),
        _p(B['expert_gate_merged']) + 2 * chunk * EXP_FFN,
        _p(B['expert_hidden']),
        chunk * EXP_FFN, stream=stream)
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
                  attn=None, step=0):
    """Single flow-matching denoising step.

    Input/Output: ``bufs['diffusion_noise']`` ``(1, chunk_size, 32)`` bf16
        — read as noisy action, overwritten with ``noise + dt * v_t``.

    Steps (mirrors the reference ``denoise_step`` for one timestep):
        1. action_in_proj(noise) + bias → (chunk, EXP_D)
        2. time-MLP over cat(action_emb, time_emb[step]) → (chunk, EXP_D)
        3. Run 16 expert layers
        4. Expert final RMSNorm
        5. Action out projection (EXP_D → 32) + bias
        6. Euler update: noise += dt * v_t

    ``step`` selects the per-step sinusoidal timestep embedding —
    ``bufs['timestep_emb']`` holds all ``num_steps`` rows, precomputed by
    the frontend. The scalar ``dt = -1/NUM_STEPS`` is baked in via a
    pre-scaled output weight (the frontend pre-multiplies
    ``action_out_proj_w`` by ``-1/num_steps``).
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

    # ── F2: Time-MLP over cat(action_emb, time_emb[step]) ──
    # Reference embed_suffix: cat([action_in_proj(noise), time_emb]) →
    # time_mlp_in → silu → time_mlp_out. The step-th timestep embedding
    # lives at row ``step`` of the frontend's (num_steps, chunk, EXP_D)
    # buffer.
    #
    # The K-side cat cannot be materialized with a flat device copy: the
    # layout is per-row [action(720) | time(720)], so assemble it as two
    # GEMMs instead — time_mlp_in_w (1440, 720) is the transposed linear
    # weight whose row blocks 0..719 and 720..1439 weight the action and
    # time halves respectively (y = action@Wa + time@Wt + b).
    step_bytes = step * chunk * EXP_D * 2
    gemm.bf16_nn(
        _p(B['expert_x']),
        W['time_mlp_in_w'],
        _p(B['action_time_mlp_out']),
        chunk, EXP_D, EXP_D, stream=stream)
    gemm.bf16_nn(
        _p(B['timestep_emb']) + step_bytes,
        W['time_mlp_in_w'] + EXP_D * EXP_D * 2,
        _p(B['action_cat']),
        chunk, EXP_D, EXP_D, stream=stream)
    fvk.residual_add(
        _p(B['action_time_mlp_out']),
        _p(B['action_cat']),
        chunk * EXP_D, stream=stream)
    # silu(a + b) with b pre-broadcast to (chunk, EXP_D) at capture time
    fvk.fused_add_silu_bf16(
        _p(B['action_time_mlp_out']),
        _p(B['time_mlp_in_b_broadcast']),
        chunk * EXP_D, stream=stream)
    gemm.bf16_nn(
        _p(B['action_time_mlp_out']),
        W['time_mlp_out_w'],
        _p(B['expert_x']),
        chunk, EXP_D, EXP_D, stream=stream)
    fvk.add_bias_bf16(
        _p(B['expert_x']),
        W['time_mlp_out_b'],
        chunk, EXP_D, stream=stream)

    # ── F3: 16 expert layers ──
    for li in range(EXP_L):
        expert_layer_forward(gemm, fvk, B, W, dims, li, stream, attn=attn)

    # ── F4: Expert final RMSNorm (reference ``lm_expert.norm``) ──
    # The reference norms the suffix stream before the action out head.
    fvk.rms_norm(
        _p(B['expert_x']),
        W['expert_final_norm_w'],
        _p(B['expert_x_norm']),
        chunk, EXP_D, 1e-5, stream=stream)

    # ── F5: Action output projection (EXP_D → 32) ──
    gemm.bf16_nn(
        _p(B['expert_x_norm']),
        W['action_out_proj_w'],
        _p(B['action_velocity']),
        chunk, MAX_ACTION_DIM, EXP_D, stream=stream)
    fvk.add_bias_bf16(
        _p(B['action_velocity']),
        W['action_out_proj_b'],
        chunk, MAX_ACTION_DIM, stream=stream)

    # ── F6: Euler step: noise += velocity (velocity is pre-scaled by -1/N) ──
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

    Weight schema (all pointers to BF16 device memory unless noted).
    Every linear weight is stored in **GEMM ``B`` layout ``(K, N)``**
    (row-major, no transpose — matches ``gemm.bf16_nn``), i.e. the
    transpose of the PyTorch ``(out, in)`` convention. The converter
    (``convert_smolvla_safetensors``) produces this layout directly.

    **Vision (12 layers indexed ``[0..11]``):**
        vision_patch_embedding_w     ``(16, 16, 3, 768)`` patch im2col order
        vision_patch_embedding_b     ``(768,)``
        vision_pre_attn_norm_w[L]    ``(768,)`` LayerNorm weight
        vision_pre_attn_norm_b[L]    ``(768,)`` LayerNorm bias
        vision_attn_qkv_w[L]         ``(768, 2304)``  merged QKV
        vision_attn_qkv_b[L]         ``(2304,)``
        vision_attn_o_w[L]           ``(768, 768)``
        vision_attn_o_b[L]           ``(768,)``
        vision_pre_ffn_norm_w[L]     ``(768,)``
        vision_pre_ffn_norm_b[L]     ``(768,)``
        vision_ffn_gate_up_w[L]      ``(768, 6144)`` merged gate+up (2*3072)
        vision_ffn_down_w[L]         ``(3072, 768)``
        vision_ffn_down_b[L]         ``(768,)``
        vision_final_norm_w          ``(768,)``
        vision_final_norm_b          ``(768,)``

    **Connector:**
        connector_proj_w             ``(12288, 960)``  (no bias)

    **VLM backbone (16 layers indexed ``[0..15]``):**
        vlm_pre_attn_norm_w[L]       ``(960,)`` RMSNorm weight
        vlm_attn_qkv_w[L]            ``(960, 1600)``  merged QKV (15+5+5)*64
        vlm_attn_o_proj_w[L]         ``(960, 960)``
        vlm_pre_ffn_norm_w[L]        ``(960,)``
        vlm_ffn_gate_w[L]            ``(960, 2560)`` separate gate (K, N)
        vlm_ffn_up_w[L]              ``(960, 2560)`` separate up (K, N)
        vlm_ffn_down_proj_w[L]       ``(2560, 960)``
        vlm_final_norm_w             ``(960,)``

    **Expert (16 layers, alternating SA/CA — odd = cross-attention):**
        expert_pre_attn_norm_w[L]    ``(720,)``
        expert_attn_qkv_w[even]      ``(720, 1600)`` merged QKV for SA
        expert_attn_q_proj_w[odd]    ``(720, 960)`` Q-only for CA
        expert_attn_k_proj_w[odd]    ``(320, 320)`` VLM KV → expert K
        expert_attn_v_proj_w[odd]    ``(320, 320)`` VLM KV → expert V
        expert_attn_o_proj_w[L]      ``(960, 720)``
        expert_pre_ffn_norm_w[L]     ``(720,)``
        expert_ffn_gate_w[L]         ``(720, 2048)`` separate gate (K, N)
        expert_ffn_up_w[L]           ``(720, 2048)`` separate up (K, N)
        expert_ffn_down_proj_w[L]    ``(2048, 720)``
        expert_final_norm_w          ``(720,)``

    **Denoiser:**
        action_in_proj_w             ``(32, 720)``
        action_in_proj_b             ``(720,)``
        time_mlp_in_w                ``(1440, 720)``  time-MLP first layer
        time_mlp_in_b                ``(720,)``       (pre-broadcast at capture)
        time_mlp_out_w               ``(720, 720)``   time-MLP second layer
        time_mlp_out_b               ``(720,)``
        action_out_proj_w            ``(720, 32)``  (pre-scaled by -1/num_steps)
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
            - ``bufs['expert_rope']``  RoPE cos/sin for cross-attn (0..49)
            - ``bufs['expert_rope_sa']``  expert_rope view at row 193+P (SA;
              the frontend refreshes it per prompt length)
            - ``bufs['expert_kv_offset']``  int32 device [193+P] (SA devpos,
              refreshed per prompt length)
            - ``bufs['time_mlp_in_b_broadcast']``  time-MLP input bias (chunk, 720)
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
        for step in range(num_steps):
            denoiser_step(gemm, fvk, B, W, D, stream, attn=attn, step=step)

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
