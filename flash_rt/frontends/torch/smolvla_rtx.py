"""FlashRT -- RTX SmolVLA torch frontend.

Loads SmolVLA safetensors weights, allocates GPU buffers, captures a
CUDA Graph over the full vision + VLM + denoiser forward pass, and
exposes ``predict()`` for deployment.

Usage::

    from flash_rt.frontends.torch.smolvla_rtx import SmolvlaTorchFrontendRtx
    pipe = SmolvlaTorchFrontendRtx("/path/to/smolvla_base")
    out = pipe.predict(images=[img0, img1, img2], prompt="pick up the red block")
    actions = out["actions"]     # (50, 6) numpy, denormalized to data space
    z = out["z"]                 # (1, 241, 960) numpy

Actions are denormalized with the checkpoint's LeRobot MEAN_STD stats
(per-domain; default = first sorted domain, override with ``domain=``).
The ``flash_rt.load_model(ckpt, config="smolvla")`` path drives the
same frontend through ``set_prompt()`` + ``infer(obs)``.
"""

from __future__ import annotations

import ctypes
import logging
import math
import pathlib
import time
from typing import Optional, Union

import numpy as np
import torch
import torch.nn.functional as F

from flash_rt.core.utils.actions import unnormalize_actions_mean_std
from flash_rt.core.utils.norm_stats import (
    load_smolvla_norm_stats,
    read_smolvla_config,
)
from flash_rt.frontends.torch._smolvla_rtx_spec import SPEC
from flash_rt.hardware.rtx.attn_backend import RtxFlashAttnBackend
from flash_rt.models.smolvla.pipeline_rtx import (
    SmolvlaPipeline,
    VIS_L, VIS_D, VIS_NH, VIS_HD, VIS_FFN,
    VIS_PATCH, VIS_PATCH_FLAT, NUM_PATCHES,
    VLM_L, VLM_D, VLM_NH, VLM_NKV, VLM_HD, VLM_FFN,
    EXP_L, EXP_D, EXP_NH, EXP_NKV, EXP_HD, EXP_FFN,
    EXP_Q_DIM, EXP_KV_DIM, EXP_QKV_SA_DIM,
    S_PREFIX, S_IMG, S_LANG, S_STATE,
    CHUNK_SIZE, MAX_ACTION_DIM, TRUE_ACTION_DIM, NUM_STEPS,
    TOKENS_PER_CAM, PIXEL_SHUFFLE_DIM,
    VLM_QKV_DIM,
)

logger = logging.getLogger(__name__)

bf16 = torch.bfloat16
f32 = torch.float32


# ═══════════════════════════════════════════════════════════════════
#  SmolVLA attention backend (manages Q/K/V/O + FA2 dispatch)
# ═══════════════════════════════════════════════════════════════════


class SmolvlaRtxFlashAttnBackend:
    """SmolVLA attention backend for RTX GPUs.

    Manages Q/K/V/O scratch tensors for three attention sites:

      * ``"vision"`` — 12-layer MHA, per-view batched (num_views, 1024, 12, 64)
      * ``"vlm"``    — 16-layer GQA (15Q/5KV), self-attention over prefix
      * ``"expert"`` — 16-layer GQA (15Q/5KV), alternating self/cross-attention

    Dispatches to the vendored ``flash_rt_fa2`` kernel (or pip ``flash_attn``
    fallback) following the same pattern as ``RtxFlashAttnBackend`` for Pi0.5.
    """

    def __init__(self, num_views: int, prefix_len: int, chunk_size: int,
                 num_vlm_layers: int = VLM_L, num_exp_layers: int = EXP_L,
                 dtype=None):
        import torch
        self._torch = torch
        bf16t = dtype if dtype is not None else torch.bfloat16
        d = "cuda"

        self._num_views = num_views
        self._prefix_len = prefix_len
        self._chunk_size = chunk_size
        self._num_vlm_layers = num_vlm_layers
        self._num_exp_layers = num_exp_layers

        # ── Vision attention ──────────────────────────────────────────
        # Per-view MHA: (num_views, 1024, 12, 64)
        self.vis_Q = torch.empty(num_views, NUM_PATCHES, VIS_NH, VIS_HD,
                                 dtype=bf16t, device=d)
        self.vis_K = torch.empty(num_views, NUM_PATCHES, VIS_NH, VIS_HD,
                                 dtype=bf16t, device=d)
        self.vis_V = torch.empty(num_views, NUM_PATCHES, VIS_NH, VIS_HD,
                                 dtype=bf16t, device=d)
        # Vision output: after FA2 the raw output is (num_views, 1024, 12, 64)
        # which is reshaped to (num_views*1024, 768) when read as flat.
        self.vis_O = torch.empty(num_views, NUM_PATCHES, VIS_NH, VIS_HD,
                                 dtype=bf16t, device=d)

        # ── VLM backbone attention ────────────────────────────────────
        # Per-layer GQA cache. Q: (L, prefix, 15, 64), K/V: (L, prefix, 5, 64)
        self.vlm_Q = torch.empty(num_vlm_layers, prefix_len, VLM_NH, VLM_HD,
                                 dtype=bf16t, device=d)
        self.vlm_K = torch.empty(num_vlm_layers, prefix_len, VLM_NKV, VLM_HD,
                                 dtype=bf16t, device=d)
        self.vlm_V = torch.empty(num_vlm_layers, prefix_len, VLM_NKV, VLM_HD,
                                 dtype=bf16t, device=d)
        self.vlm_O = torch.empty(1, prefix_len, VLM_NH, VLM_HD,
                                 dtype=bf16t, device=d)

        # Strides in bytes
        self._vlm_q_layer_stride = (
            self.vlm_Q.stride(0) * self.vlm_Q.element_size())
        self._vlm_kv_layer_stride = (
            self.vlm_K.stride(0) * self.vlm_K.element_size())

        # ── Expert attention ──────────────────────────────────────────
        # Per-layer GQA cache. Reference parity (self_attn_every_n_layers=2):
        #   Even layers (0,2,...): self-attention. K/V = prefix rows (a
        #     direct copy of the VLM layer's cached K/V, no projection) +
        #     chunk rows (from the expert's own merged QKV). Causal FA2
        #     with seqlen_k = prefix + chunk reproduces the reference
        #     mask ([full prefix | causal suffix]) exactly.
        #   Odd layers (1,3,...): cross-attention to the VLM KV cache
        #     (projected through the expert k/v adapters). K/V = prefix.
        # We allocate the full prefix+chunk for K/V at every layer.
        total_kv = prefix_len + chunk_size
        self.exp_Q = torch.empty(num_exp_layers, chunk_size, EXP_NH, EXP_HD,
                                 dtype=bf16t, device=d)
        self.exp_K = torch.empty(num_exp_layers, total_kv, EXP_NKV, EXP_HD,
                                 dtype=bf16t, device=d)
        self.exp_V = torch.empty(num_exp_layers, total_kv, EXP_NKV, EXP_HD,
                                 dtype=bf16t, device=d)
        self.exp_O = torch.empty(1, chunk_size, EXP_NH, EXP_HD,
                                 dtype=bf16t, device=d)

        self._exp_q_layer_stride = (
            self.exp_Q.stride(0) * self.exp_Q.element_size())
        self._exp_kv_layer_stride = (
            self.exp_K.stride(0) * self.exp_K.element_size())

        # ── FA2 kernel setup ──────────────────────────────────────────
        self._use_fvk_fa2 = True
        try:
            from flash_rt import flash_rt_fa2 as _fa2
            self._fa2 = _fa2
            self._fa2_fwd = _fa2.fwd_bf16
            # Causal hdim64 instantiation (fwd_bf16_causal) is built by
            # csrc/attention — present once the kernel library rebuilds.
            self._fa2_fwd_causal = getattr(_fa2, "fwd_bf16_causal", None)
            self._num_sms = torch.cuda.get_device_properties(d).multi_processor_count
        except ImportError:
            logger.warning("flash_rt_fa2 unavailable, falling back to pip flash_attn")
            self._use_fvk_fa2 = False
            self._fa2_fwd_causal = None
            try:
                from flash_attn import flash_attn_func
                self._flash_attn_func = flash_attn_func
            except ImportError as e:
                raise ImportError(
                    "Neither flash_rt_fa2 nor flash-attn is available. "
                    "Install flash-attn or rebuild flash_rt with ENABLE_FA2."
                ) from e

        # Softmax LSE for fixed-output FA2 path
        vis_sq_r = ((NUM_PATCHES + 127) // 128) * 128
        self._vis_lse = torch.empty(num_views, VIS_NH, vis_sq_r,
                                    dtype=torch.float32, device=d)
        vlm_sq_r = ((prefix_len + 127) // 128) * 128
        self._vlm_lse = torch.empty(1, VLM_NH, vlm_sq_r,
                                    dtype=torch.float32, device=d)
        exp_sq_r = ((chunk_size + 127) // 128) * 128
        self._exp_lse = torch.empty(1, EXP_NH, exp_sq_r,
                                    dtype=torch.float32, device=d)

    def get_ptrs(self) -> dict:
        """Return raw device pointer ints for every attention INPUT buffer.

        Keys match what ``pipeline_rtx.py`` forward functions expect:
          vis_Q/K/V, vlm_Q/K/V + strides, expert_Q/K/V + strides
        """
        return {
            "vis_Q": self.vis_Q.data_ptr(),
            "vis_K": self.vis_K.data_ptr(),
            "vis_V": self.vis_V.data_ptr(),
            "vlm_Q": self.vlm_Q.data_ptr(),
            "vlm_K": self.vlm_K.data_ptr(),
            "vlm_V": self.vlm_V.data_ptr(),
            "vlm_q_layer_stride_bytes": self._vlm_q_layer_stride,
            "vlm_kv_layer_stride_bytes": self._vlm_kv_layer_stride,
            "expert_Q": self.exp_Q.data_ptr(),
            "expert_K": self.exp_K.data_ptr(),
            "expert_V": self.exp_V.data_ptr(),
            "expert_q_layer_stride_bytes": self._exp_q_layer_stride,
            "expert_kv_layer_stride_bytes": self._exp_kv_layer_stride,
        }

    def _call_fa2(self, q, k, v, o, lse, *, stream=0, softmax_scale=None,
                  causal=False):
        """Dispatch a single FA2 call (fvk FA2 or pip fallback)."""
        B, Sq, Hq, D = q.shape
        Sk, Hk = k.shape[1], k.shape[2]
        if softmax_scale is None:
            softmax_scale = 1.0 / (D ** 0.5)

        if self._use_fvk_fa2:
            fwd = self._fa2_fwd_causal if causal else self._fa2_fwd
            if fwd is None:
                raise RuntimeError(
                    "causal FA2 requested but flash_rt_fa2.fwd_bf16_causal "
                    "is not built — rebuild the kernel library")
            fwd(
                Q=q.data_ptr(), K=k.data_ptr(), V=v.data_ptr(),
                O=o.data_ptr(), softmax_lse=lse.data_ptr(),
                softmax_lse_accum=0, o_accum=0,
                batch=B, seqlen_q=Sq, seqlen_k=Sk,
                num_heads_q=Hq, num_heads_kv=Hk, head_dim=D,
                q_strides=(q.stride(0), q.stride(1), q.stride(2)),
                k_strides=(k.stride(0), k.stride(1), k.stride(2)),
                v_strides=(v.stride(0), v.stride(1), v.stride(2)),
                o_strides=(o.stride(0), o.stride(1), o.stride(2)),
                softmax_scale=softmax_scale,
                num_sms=self._num_sms,
                stream=stream,
            )
        else:
            out = self._flash_attn_func(q, k, v, causal=causal)
            o.copy_(out)

    def run(self, site: str, layer_idx: int, q_seq: int, *,
            kv_seq=None, causal=False, stream=0) -> int:
        """Run attention for a given site and layer.

        Returns the raw device pointer of the attention output.

        For ``"vision"``: per-view batched MHA over image patches.
        For ``"vlm"``: GQA self-attention over the prefix, split into two
            non-causal FA2 calls matching the reference's cumulative-sum
            mask (att_2d[q, k] = cumsum[k] <= cumsum[q]): the img/lang
            rows (cumsum 0) attend only the 240 non-state tokens; the
            state row (cumsum 1) attends all 241.
        For ``"expert"``: cross-attention (odd layers — kv_seq=prefix,
            full bidirectional mask) or self-attention (even layers —
            kv_seq=prefix+chunk, ``causal=True``; FA2's causal window
            over a longer K/V reproduces the reference [full prefix |
            causal suffix] mask).
        """
        if site == "vision":
            # Per-view batched MHA: Q/K/V already in self.vis_Q/K/V
            self._call_fa2(
                self.vis_Q, self.vis_K, self.vis_V,
                self.vis_O, self._vis_lse, stream=stream)
            return self.vis_O.data_ptr()

        elif site == "vlm":
            # GQA self-attention over prefix, matching the reference's
            # cumulative-sum mask att_2d[q, k] = cumsum[k] <= cumsum[q]
            # (big_vision: att_2d_masks = cumsum[:, None, :] <=
            # cumsum[:, :, None]; mask_ar=1 starts a new block; the state
            # token carries mask_ar=1). Content rows have cumsum 0, so
            # they attend content-only cols (196); the state row has
            # cumsum 1 and attends all 197 valid cols. Measured via the
            # reference: state row softmax support = 197 unmasked cols.
            #   call A: content rows 0..195 attend K/V 0..195 (non-causal)
            #   call B: the state row attends K/V 0..196 (non-causal)
            o = self.vlm_O[:, :q_seq].contiguous()   # (1, seq, 15, 64)
            n_att = q_seq - 1  # 196
            self._call_fa2(
                self.vlm_Q[layer_idx, :n_att].unsqueeze(0),
                self.vlm_K[layer_idx, :n_att].unsqueeze(0),
                self.vlm_V[layer_idx, :n_att].unsqueeze(0),
                o[:, :n_att], self._vlm_lse, stream=stream)
            self._call_fa2(
                self.vlm_Q[layer_idx, n_att:q_seq].unsqueeze(0),
                self.vlm_K[layer_idx, :q_seq].unsqueeze(0),
                self.vlm_V[layer_idx, :q_seq].unsqueeze(0),
                o[:, n_att:], self._vlm_lse, stream=stream)
            return o.data_ptr()

        elif site == "expert":
            # SA (even) layers: K/V = prefix rows (copied from the VLM
            # cache by the pipeline) + expert suffix rows; kv_seq =
            # prefix + chunk with causal=True gives the reference mask.
            # CA (odd) layers: K/V = projected VLM cache rows only.
            if kv_seq is None:
                kv_seq = q_seq
            q = self.exp_Q[layer_idx, :q_seq].unsqueeze(0)   # (1, chunk, 15, 64)
            k = self.exp_K[layer_idx, :kv_seq].unsqueeze(0)  # (1, kv, 5, 64)
            v = self.exp_V[layer_idx, :kv_seq].unsqueeze(0)  # (1, kv, 5, 64)
            o = self.exp_O[:, :q_seq].contiguous()           # (1, chunk, 15, 64)
            self._call_fa2(q, k, v, o, self._exp_lse,
                           stream=stream, causal=causal)
            return o.data_ptr()

        else:
            raise KeyError(
                f"unknown attention site {site!r}; "
                f"expected 'vision', 'vlm', or 'expert'")


# ═══════════════════════════════════════════════════════════════════
#  Weight loading
# ═══════════════════════════════════════════════════════════════════


def _interleave_qk(w: torch.Tensor, num_heads: int) -> torch.Tensor:
    """Interleave Q/K output dim from HF contiguous to RoPE pair format.

    HuggingFace stores Q/K weight as ``(d_out, d_in)`` contiguous, but
    the fused RoPE kernel expects the head-dim pairs interleaved:
    ``(head_idx, pair_idx, d_in)`` instead of ``(head_idx, d_in)``.
    """
    out_dim, in_dim = w.shape
    head_dim = out_dim // num_heads
    return (
        w.reshape(num_heads, head_dim, in_dim)
         .reshape(num_heads, 2, head_dim // 2, in_dim)
         .permute(0, 2, 1, 3)
         .reshape(out_dim, in_dim)
    )


def _deinterleave_input_idx(num_heads: int, head_dim: int) -> torch.Tensor:
    """Index mapping FlashRT interleaved rope -> HF half-split.

    FlashRT ropes in interleaved-pair layout (pairs (2d, 2d+1)) while
    the reference uses the HF half-split layout (first half = pair
    first-halves, second half = pair second-halves):
    ``x_hs[j] = x_int[idx[j]]``.

    The expert cross-attention consumes the VLM KV cache, which is
    roped interleaved on the FlashRT side.  The reference k_proj is
    trained on the half-split cache and its output (natural order) is
    dotted with the half-split-roped expert Q.  FlashRT's Q is roped
    interleaved, so to reproduce the reference scores the k_proj GEMM
    must both take the interleaved cache as input and emit its output
    in interleaved coordinate order::

        W' = W[idx][:, idx]      # rows (output) and cols (input)

    since ``(W' @ x_int)[d] == (W @ x_hs)[idx[d]]`` and the FA2 dot
    product then pairs ``q_int[d] = q_hs[idx[d]]`` with the same
    permutation — identical pairing to the reference.
    """
    idx = []
    for h in range(num_heads):
        for d in range(head_dim // 2):
            idx.append(h * head_dim + d)                        # int 2d
            idx.append(h * head_dim + head_dim // 2 + d)        # int 2d+1
    return torch.tensor(idx, dtype=torch.long)


def convert_smolvla_safetensors(safetensors_path: Union[str, pathlib.Path]) -> dict:
    """Convert a SmolVLA safetensors file to BF16 torch tensor dict.

    Applies the same transformations expected by the SmolVLA pipeline:
      - Vision patch embedding: ``(768, 3, 16, 16)`` -> ``(16, 16, 3, 768)``
        (for ``patch_im2col`` output order)
      - Vision Q/K/V: separate -> merged (in, 2304)
      - Vision FC1 weight: loaded as-is (the pipeline treats it as fused
        ``vision_ffn_gate_up_w`` by doubling it along the output dim)
      - VLM Q/K/V: separate -> merged (in, 1600) with RoPE interleave
      - VLM gate+up: separate -> merged (in, 5120)
      - Expert Q/K/V (even=CA, odd=SA): kept as per-layer list (shapes
        differ between CA and SA).  SA layers also produce a merged QKV
        weight with RoPE interleave for the fused ``qkv_split_rope`` kernel.
      - Expert gate+up: merged (in, 4096)
    """
    from safetensors import safe_open
    from flash_rt.executors.torch_weights import _autodetect_strip_prefix

    logger.info("Loading SmolVLA safetensors: %s", safetensors_path)
    f = safe_open(str(safetensors_path), framework="pt")
    _strip = _autodetect_strip_prefix(set(f.keys()))

    def g(key: str) -> torch.Tensor:
        return f.get_tensor((_strip + key) if _strip else key).to(bf16)

    def g_raw(key: str) -> torch.Tensor:
        return f.get_tensor((_strip + key) if _strip else key)

    ckpt: dict = {}

    # Helper key prefixes (match _smolvla_rtx_spec.py)
    VLM = "model.vlm_with_expert.vlm.model"
    EXP = "model.vlm_with_expert.lm_expert"

    # ══════════════════════════════════════════════════════════════
    #  1. Vision encoder (12 layers, SigLIP-style)
    # ══════════════════════════════════════════════════════════════

    vp = f"{VLM}.vision_model.encoder.layers.{{i}}"

    # Patch embedding and position embedding (singletons)
    pe_w = g(f"{VLM}.vision_model.embeddings.patch_embedding.weight")
    # Target layout (16, 16, 3, 768) matching patch_im2col output order
    ckpt["vision_patch_embedding_w"] = pe_w.permute(2, 3, 1, 0).contiguous()
    ckpt["vision_patch_embedding_b"] = g(
        f"{VLM}.vision_model.embeddings.patch_embedding.bias")
    ckpt["vision_position_embedding"] = g(
        f"{VLM}.vision_model.embeddings.position_embedding.weight")

    # Per-layer weights
    qkv_w_list, qkv_b_list = [], []
    o_w_list, o_b_list = [], []
    up_w_list, up_b_list = [], []
    down_w_list, down_b_list = [], []
    ln1_w_list, ln1_b_list = [], []
    ln2_w_list, ln2_b_list = [], []

    for i in range(VIS_L):
        lp = vp.format(i=i)
        # Vision is MHA with 12 heads, no GQA
        q_w = g(f"{lp}.self_attn.q_proj.weight")
        k_w = g(f"{lp}.self_attn.k_proj.weight")
        v_w = g(f"{lp}.self_attn.v_proj.weight")
        qkv_w_list.append(torch.cat([q_w, k_w, v_w], dim=0).t())

        q_b = g(f"{lp}.self_attn.q_proj.bias")
        k_b = g(f"{lp}.self_attn.k_proj.bias")
        v_b = g(f"{lp}.self_attn.v_proj.bias")
        qkv_b_list.append(torch.cat([q_b, k_b, v_b]))

        o_w_list.append(g(f"{lp}.self_attn.out_proj.weight").t())
        o_b_list.append(g(f"{lp}.self_attn.out_proj.bias"))

        # SmolVLM2 vision is a plain MLP (fc1 → gelu_tanh → fc2), NOT a
        # SwiGLU. "gate_up" is a historical name: the pipeline stores
        # fc1.t() as (VIS_D, VIS_FFN) and applies gelu to the packed
        # output, then the down GEMM reads it tightly packed.
        fc1 = g_raw(f"{lp}.mlp.fc1.weight")
        if fc1.shape[0] == 2 * VIS_FFN:
            # SwiGLU-style merged (gate;up) checkpoint — keep the gate half
            fc1 = fc1[:VIS_FFN]
        up_w_list.append(fc1.t().to(bf16))
        up_b_list.append(g(f"{lp}.mlp.fc1.bias"))

        down_w_list.append(g(f"{lp}.mlp.fc2.weight").t())
        down_b_list.append(g(f"{lp}.mlp.fc2.bias"))

        ln1_w_list.append(g(f"{lp}.layer_norm1.weight"))
        ln1_b_list.append(g(f"{lp}.layer_norm1.bias"))
        ln2_w_list.append(g(f"{lp}.layer_norm2.weight"))
        ln2_b_list.append(g(f"{lp}.layer_norm2.bias"))

    ckpt["vision_attn_qkv_w"] = torch.stack(qkv_w_list)
    ckpt["vision_attn_qkv_b"] = torch.stack(qkv_b_list)
    ckpt["vision_attn_o_w"] = torch.stack(o_w_list)
    ckpt["vision_attn_o_b"] = torch.stack(o_b_list)
    # Store as vision_ffn_gate_up_w (pipeline key name)
    ckpt["vision_ffn_gate_up_w"] = torch.stack(up_w_list)
    ckpt["vision_ffn_gate_up_b"] = torch.stack(up_b_list)
    ckpt["vision_ffn_down_w"] = torch.stack(down_w_list)
    ckpt["vision_ffn_down_b"] = torch.stack(down_b_list)
    ckpt["vision_pre_attn_norm_w"] = torch.stack(ln1_w_list)
    ckpt["vision_pre_attn_norm_b"] = torch.stack(ln1_b_list)
    ckpt["vision_pre_ffn_norm_w"] = torch.stack(ln2_w_list)
    ckpt["vision_pre_ffn_norm_b"] = torch.stack(ln2_b_list)

    # Final vision norm (post-layernorm before connector)
    ckpt["vision_final_norm_w"] = g(
        f"{VLM}.vision_model.post_layernorm.weight")
    ckpt["vision_final_norm_b"] = g(
        f"{VLM}.vision_model.post_layernorm.bias")

    # ══════════════════════════════════════════════════════════════
    #  2. Connector (modality projection: max 12288 -> 960)
    # ══════════════════════════════════════════════════════════════
    # Note the real key has an extra ``.proj.``: the modality projection is
    # ``nn.Sequential(proj=Linear(12288, 960))`` in SmolVLM2.
    ckpt["connector_proj_w"] = g(
        f"{VLM}.connector.modality_projection.proj.weight").t()
    # connector has no bias in SmolVLM2

    # ══════════════════════════════════════════════════════════════
    #  3. VLM backbone (16 layers, SmolLM2 decoder)
    # ══════════════════════════════════════════════════════════════

    vt = f"{VLM}.text_model.layers.{{i}}"
    vlm_qkv_list, vlm_o_list = [], []
    vlm_g_list, vlm_u_list, vlm_down_list = [], [], []
    vlm_in_ln_list, vlm_po_ln_list = [], []

    for i in range(VLM_L):
        lp = vt.format(i=i)

        # QKV with RoPE interleave for fused qkv_split_rope kernel
        q_w = _interleave_qk(g_raw(f"{lp}.self_attn.q_proj.weight").float(),
                             VLM_NH)
        k_w = _interleave_qk(g_raw(f"{lp}.self_attn.k_proj.weight").float(),
                             VLM_NKV)
        v_w = g_raw(f"{lp}.self_attn.v_proj.weight").float()
        qkv = torch.cat([q_w, k_w, v_w], dim=0).t().to(bf16)
        vlm_qkv_list.append(qkv)

        vlm_o_list.append(g(f"{lp}.self_attn.o_proj.weight").t())

        # Separate gate/up (each (K, N) for bf16_nn). A merged (K, 2N)
        # weight is unusable: silu_mul_qwen36_bf16 reads flat contiguous
        # halves, which a merged gemm output only provides for seq=1 (see
        # pipeline D6 note).
        vlm_g_list.append(g(f"{lp}.mlp.gate_proj.weight").t())
        vlm_u_list.append(g(f"{lp}.mlp.up_proj.weight").t())

        vlm_down_list.append(g(f"{lp}.mlp.down_proj.weight").t())

        vlm_in_ln_list.append(g(f"{lp}.input_layernorm.weight"))
        vlm_po_ln_list.append(g(f"{lp}.post_attention_layernorm.weight"))

    ckpt["vlm_attn_qkv_w"] = torch.stack(vlm_qkv_list)
    ckpt["vlm_attn_o_proj_w"] = torch.stack(vlm_o_list)
    ckpt["vlm_ffn_gate_w"] = torch.stack(vlm_g_list)
    ckpt["vlm_ffn_up_w"] = torch.stack(vlm_u_list)
    ckpt["vlm_ffn_down_proj_w"] = torch.stack(vlm_down_list)
    ckpt["vlm_pre_attn_norm_w"] = torch.stack(vlm_in_ln_list)
    ckpt["vlm_pre_ffn_norm_w"] = torch.stack(vlm_po_ln_list)

    # VLM text embeddings + final norm
    ckpt["embedding_weight"] = g(f"{VLM}.text_model.embed_tokens.weight")
    ckpt["vlm_final_norm_w"] = g(f"{VLM}.text_model.norm.weight")

    # ══════════════════════════════════════════════════════════════
    #  4. Action expert (16 layers, alternating SA/CA)
    # ══════════════════════════════════════════════════════════════
    #
    # Parity (verified against the raw checkpoint + the reference
    # ``smolvlm_with_expert`` replacement logic at
    # ``self_attn_every_n_layers=2``):
    #   Odd layers (1,3,5,...,15): cross-attention (CA) to VLM KV cache.
    #     q_proj.shape  = (960, 720)  — from EXP_D (720) -> EXP_Q_DIM (960)
    #     k_proj.shape  = (320, 320)  — from VLM KV (320) -> EXP_KV_DIM (320)
    #     v_proj.shape  = (320, 320)  — same as k
    #   Even layers (0,2,4,...,14): self-attention (SA) within expert.
    #     q_proj.shape  = (960, 720)  — from EXP_D (720) -> EXP_Q_DIM (960)
    #     k_proj.shape  = (320, 720)  — from EXP_D (720) -> EXP_KV_DIM (320)
    #     v_proj.shape  = (320, 720)  — same as k
    #
    # SA layers use a MERGED QKV weight (qkv_w) for the fused GEMM that
    # feeds into qkv_split_rope.  CA layers keep q/k/v separate.

    ep = f"{EXP}.layers.{{i}}"

    # Per-layer lists (not stacked — shapes differ between even/odd)
    exp_q_list: list[torch.Tensor] = []
    exp_k_list: list[torch.Tensor] = []
    exp_v_list: list[torch.Tensor] = []
    exp_o_list: list[torch.Tensor] = []
    exp_g_list: list[torch.Tensor] = []
    exp_u_list: list[torch.Tensor] = []
    exp_down_list: list[torch.Tensor] = []
    exp_in_ln_list: list[torch.Tensor] = []
    exp_po_ln_list: list[torch.Tensor] = []
    # Merged QKV for even (SA) layers with RoPE interleave
    exp_qkv_merged_list: list[Optional[torch.Tensor]] = []

    for i in range(EXP_L):
        lp = ep.format(i=i)
        is_ca = (i % 2 == 1)  # odd = cross-attention

        # Q projection (same shape across all layers)
        q_w = g_raw(f"{lp}.self_attn.q_proj.weight").float()
        k_w = g_raw(f"{lp}.self_attn.k_proj.weight").float()
        v_w = g_raw(f"{lp}.self_attn.v_proj.weight").float()

        if is_ca:
            # Cross-attention: no RoPE, keep separate q/k/v weights.
            # Transposed format: (in_features, out_features).
            # Q: interleave the output dims like the SA/VLM paths — the
            # pair-wise rope kernel (rope_apply) then rotates the pairs
            # (raw d, raw d+32) stored at (2d, 2d+1), i.e. the reference's
            # half-split rotation, and the Q pairs positionally with the
            # k_proj output below.
            # K: the VLM KV cache is roped in FlashRT's interleaved layout
            # while the reference k_proj is trained on HF half-split;
            # permute k rows AND columns so the GEMM over the cache
            # emits output aligned with the interleaved-roped expert Q
            # (see _deinterleave_input_idx).
            exp_q_list.append(_interleave_qk(q_w, EXP_NH).t().to(bf16))
            pinv = _deinterleave_input_idx(EXP_NKV, VLM_HD)
            exp_k_list.append(k_w[pinv][:, pinv].t().to(bf16))
            exp_v_list.append(v_w.t().to(bf16))
            # Merged QKV placeholder (never accessed for odd layers)
            exp_qkv_merged_list.append(None)
        else:
            # Self-attention: build merged QKV with RoPE interleave.
            # Weight layout needed: (in=720, out=960+320+320=1600)
            q_interleaved = _interleave_qk(q_w, EXP_NH)   # (960, 720)
            k_interleaved = _interleave_qk(k_w, EXP_NKV)   # (320, 720)
            v_flat = v_w                                    # (320, 720)
            merged = torch.cat([q_interleaved, k_interleaved, v_flat],
                               dim=0).t().to(bf16)         # (720, 1600)
            exp_qkv_merged_list.append(merged)

            # Store plain (non-merged) q/k/v as placeholders for odd-indexed
            # lookups — the pipeline only reads q_proj_w/k_proj_w/v_proj_w on
            # odd layers, but the pointer lists must have length EXP_L.
            exp_q_list.append(q_w.t().to(bf16))
            exp_k_list.append(k_w.t().to(bf16))
            exp_v_list.append(v_w.t().to(bf16))

        # O projection (same for all layers)
        exp_o_list.append(g(f"{lp}.self_attn.o_proj.weight").t())

        # Separate gate/up (each (K, N) for bf16_nn) — same rationale as
        # the VLM FFN: the flat silu_mul needs contiguous halves.
        exp_g_list.append(g(f"{lp}.mlp.gate_proj.weight").t())
        exp_u_list.append(g(f"{lp}.mlp.up_proj.weight").t())

        exp_down_list.append(g(f"{lp}.mlp.down_proj.weight").t())

        exp_in_ln_list.append(g(f"{lp}.input_layernorm.weight"))
        exp_po_ln_list.append(g(f"{lp}.post_attention_layernorm.weight"))

    ckpt["expert_q_weights"] = exp_q_list
    ckpt["expert_k_weights"] = exp_k_list
    ckpt["expert_v_weights"] = exp_v_list
    ckpt["expert_o_weights"] = exp_o_list
    ckpt["expert_qkv_merged"] = exp_qkv_merged_list
    ckpt["expert_ffn_gate_w"] = torch.stack(exp_g_list)
    ckpt["expert_ffn_up_w"] = torch.stack(exp_u_list)
    ckpt["expert_ffn_down_proj_w"] = torch.stack(exp_down_list)
    ckpt["expert_pre_attn_norm_w"] = torch.stack(exp_in_ln_list)
    ckpt["expert_pre_ffn_norm_w"] = torch.stack(exp_po_ln_list)

    # Expert final norm
    ckpt["expert_final_norm_w"] = g(f"{EXP}.norm.weight")

    # ══════════════════════════════════════════════════════════════
    #  5. Action head (state_proj, action_in/out_proj, time_mlp)
    # ══════════════════════════════════════════════════════════════
    for name in ("state_proj", "action_in_proj",
                 "action_out_proj", "action_time_mlp_in",
                 "action_time_mlp_out"):
        ckpt[f"{name}_w"] = g(f"model.{name}.weight").t()
        ckpt[f"{name}_b"] = g(f"model.{name}.bias")

    # ══════════════════════════════════════════════════════════════
    #  6. Sinusoidal time embeddings (10 steps for denoiser)
    # ══════════════════════════════════════════════════════════════
    num_steps = NUM_STEPS
    dt = -1.0 / num_steps
    t = torch.tensor(1.0, dtype=torch.float32)
    min_period, max_period = 4e-3, 4.0
    fraction = torch.linspace(0.0, 1.0, EXP_D // 2, dtype=torch.float32)
    period = min_period * (max_period / min_period) ** fraction
    time_emb_list = []
    for _ in range(num_steps):
        sinusoid_input = t.unsqueeze(-1) * (1.0 / period).unsqueeze(0) * 2 * math.pi
        time_emb_list.append(
            torch.cat([torch.sin(sinusoid_input),
                       torch.cos(sinusoid_input)], dim=-1).to(bf16))
        t = t + dt
    ckpt["time_embeds"] = torch.cat(time_emb_list, dim=0)  # (10, 720)

    # ══════════════════════════════════════════════════════════════
    #  7. RoPE cos/sin tables
    # ══════════════════════════════════════════════════════════════
    ckpt["vlm_rope"] = _compute_rope_table(S_PREFIX, VLM_HD, base=10000.0)
    # Expert positions differ by branch:
    #   SA (even) layers: suffix positions are prefix_offsets + cumsum - 1
    #       = 241..290 (the reference passes the full suffix position ids).
    #   CA (odd) layers: the reference re-bases to zero
    #       (``expert_position_id - min``) => 0..49.
    # Store the full 0..290 range; the pipeline offsets into it.
    ckpt["expert_rope"] = _compute_rope_table(
        S_PREFIX + CHUNK_SIZE, EXP_HD, base=10000.0)

    # Pre-scale action_out_proj by -1/num_steps for Euler integration
    ckpt["action_out_proj_w"] = ckpt["action_out_proj_w"] * (-1.0 / num_steps)
    ckpt["action_out_proj_b"] = ckpt["action_out_proj_b"] * (-1.0 / num_steps)

    logger.info("Converted %d weight groups from SmolVLA checkpoint", len(ckpt))
    return ckpt


def _compute_rope_table(seq_len: int, head_dim: int, base: float = 10000.0,
                        dtype=bf16, device="cuda") -> torch.Tensor:
    """Pre-compute RoPE cos/sin table for a given sequence length and head dim.

    Returns tensor ``(seq_len, head_dim)`` BF16 containing interleaved
    cos/sin values.  Each row ``i`` holds ``[cos(i*freq[0]), sin(i*freq[0]),
    cos(i*freq[1]), sin(i*freq[1]), ...]``.
    """
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2,
                                            dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (seq, head_dim/2)
    cos = torch.cos(freqs)            # (seq, head_dim/2)
    sin = torch.sin(freqs)            # (seq, head_dim/2)
    # Interleave: [cos, sin, cos, sin, ...] for each position
    rope = torch.stack([cos, sin], dim=-1).reshape(seq_len, head_dim)
    return rope.to(dtype=dtype, device=device)


def _precompute_time_embeddings(ckpt: dict, chunk_size: int,
                                num_steps: int = NUM_STEPS) -> torch.Tensor:
    """Stage the per-step sinusoidal timestep embeddings for the GPU time-MLP.

    Returns tensor ``(num_steps, chunk_size, EXP_D)`` BF16 on CUDA — each
    step's slab is the raw sinusoidal embedding (ckpt ``time_embeds``,
    generated from t = 1.0 - step/NUM_STEPS, sin/cos of t·2π/period) repeated
    across the chunk.

    The **time-MLP itself runs on GPU inside the CUDA graph** —
    ``denoiser_step`` does cat(action_emb, time_emb[step]) →
    time_mlp_in → silu → time_mlp_out per step (reference ``embed_suffix``);
    no host-side pre-modulation.
    """
    te = ckpt["time_embeds"].to("cuda", bf16)  # (num_steps, EXP_D)
    return te[:, None, :].expand(num_steps, chunk_size, EXP_D).contiguous()


# ═══════════════════════════════════════════════════════════════════
#  SmolvlaTorchFrontendRtx
# ═══════════════════════════════════════════════════════════════════


class SmolvlaTorchFrontendRtx:
    """RTX consumer GPU SmolVLA Torch frontend.

    Loads a SmolVLA safetensors checkpoint, allocates GPU buffers,
    builds the pipeline, captures a CUDA Graph, and exposes a
    ``predict()`` API for deployment.

    Usage::

        pipe = SmolvlaTorchFrontendRtx(
            checkpoint_path="/path/to/smolvla_base",
            num_views=None, action_dim=None,
            chunk_size=None, num_inference_steps=10,
            domain=None)
        out = pipe.predict(images=[img0, img1, img2],
                           prompt="pick up the red block")
        actions = out["actions"]  # (50, 6) numpy

    ``num_views`` / ``action_dim`` / ``chunk_size`` default to the
    checkpoint's own config (None) — only pass them to override.
    ``domain`` selects the LeRobot normalization domain (default: the
    first domain in sorted order).
    """

    def __init__(self,
                 checkpoint_path: Union[str, pathlib.Path],
                 num_views: Optional[int] = None,
                 action_dim: Optional[int] = None,
                 chunk_size: Optional[int] = None,
                 num_inference_steps: int = NUM_STEPS,
                 device: str = "cuda",
                 domain: Optional[str] = None):
        checkpoint_path = pathlib.Path(checkpoint_path)
        self._domain = domain

        # Resolve dims from the checkpoint when not given explicitly so
        # arbitrary LeRobot-trained checkpoints (action_dim 6, 3 views)
        # work without hardcoding. The pipeline itself is hardwired to 3
        # cameras and CHUNK_SIZE, so mismatches are a hard error.
        cfg = (read_smolvla_config(checkpoint_path)
               if checkpoint_path.is_dir() else {})
        if num_views is None:
            num_views = cfg.get("num_views", 3)
        if action_dim is None:
            action_dim = cfg.get("action_dim", 6)
        if chunk_size is None:
            chunk_size = cfg.get("chunk_size", CHUNK_SIZE)
        if num_views != 3:
            raise ValueError(
                f"SmolVLA pipeline is hardwired to 3 camera views; got "
                f"num_views={num_views} (checkpoint declares "
                f"{cfg.get('num_views', 'n/a')})")
        if chunk_size != CHUNK_SIZE:
            raise ValueError(
                f"SmolVLA pipeline is hardwired to chunk_size={CHUNK_SIZE}; "
                f"got chunk_size={chunk_size} (checkpoint declares "
                f"{cfg.get('chunk_size', 'n/a')})")
        if cfg.get("action_dim") and action_dim != cfg["action_dim"]:
            logger.warning(
                "smolvla: explicit action_dim=%d differs from checkpoint "
                "action_dim=%d; using %d",
                action_dim, cfg["action_dim"], action_dim)

        self.num_views = int(num_views)
        self.action_dim = int(action_dim)
        self.chunk_size = int(chunk_size)
        self.num_steps = int(num_inference_steps)
        self.device = device

        self._fixed_prompt_embeds: Optional[torch.Tensor] = None
        self._fixed_prompt_len = 0

        # Prompt-tokenizer facts from the checkpoint's tokenizer_processor
        # (e.g. HuggingFaceTB/SmolVLM2-500M-Video-Instruct, max_length 48).
        self._tokenizer_id = cfg.get(
            "tokenizer_name", "HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
        self._tokenizer_max_length = int(
            cfg.get("tokenizer_max_length", S_LANG))

        # Compacted-prefix geometry. The reference excludes padded language
        # positions from every attention mask, so the graph only ever holds
        # the real rows: [img 192 | lang P | state] = 193+P rows, with the
        # state token at row 192+P and the expert suffix K/V at rows
        # 193+P..242+P. P is known once a prompt is tokenized; the CUDA
        # graph is re-captured when P changes (see _update_lang_len).
        self._lang_len = 0
        self._prefix_len = S_PREFIX  # 241 = 192 + 48 + 1 (P=48)
        self._graph_lang_len: Optional[int] = None

        # LeRobot MEAN_STD action/state stats (per-domain). When present,
        # actions are denormalized to data space on the way out and state
        # is normalized before projection; a checkpoint without the
        # postprocessor safetensors keeps today's raw-output behavior.
        self._norm_stats = None
        if checkpoint_path.is_dir():
            try:
                self._norm_stats = load_smolvla_norm_stats(
                    checkpoint_path, domain=self._domain)
            except FileNotFoundError as e:
                logger.warning(
                    "smolvla: %s — running with raw (unnormalized) "
                    "actions.", e)

        self.graph_recorded = False
        self.pipeline: Optional[SmolvlaPipeline] = None
        self.attn_backend: Optional[SmolvlaRtxFlashAttnBackend] = None
        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._graph_torch_stream: Optional[torch.cuda.Stream] = None

        # ── Step 1: Load safetensors weights via SPEC ──
        safetensors_path = checkpoint_path / "model.safetensors"
        if not safetensors_path.exists():
            raise FileNotFoundError(
                f"safetensors not found at {safetensors_path}")
        self._checkpoint_path = str(safetensors_path)
        self._load_weights()

        # ── Step 2: Stage per-step timestep embeddings ──
        # (Runs on the UNPADDED tensors: torch matmul consumes shapes.)
        self._time_emb = _precompute_time_embeddings(
            self._ckpt_bf16, self.chunk_size, num_steps=self.num_steps)

        # ── Step 2b: Tail-pad every weight storage ──
        # cuBLASLt tile kernels read a few elements past the nominal end
        # of a matrix (alignment-padded loads, masked to zero). For the
        # stacked tensors the LAST layer's slice ends exactly at the
        # storage end; if that tail sits on unmapped memory the read
        # faults with a sticky illegal-access (surfacing at the next
        # error-checking call). Re-allocate with trailing mapped storage
        # so the overrun can never fault. Layout-identical: data_ptr and
        # strides are unchanged, so pointer-based GEMMs read the same
        # bytes as before. embedding_weight is row-indexed by torch at
        # predict time and must keep its exact shape.
        self._pad_weight_storages(exclude={"embedding_weight"})

        # ── Step 3: Build dims dict ──
        self._dims = {
            "num_cameras": self.num_views,
            "prefix_len": S_PREFIX,
            "lang_len": S_LANG,
            "chunk_size": self.chunk_size,
            "num_steps": self.num_steps,
        }

        # ── Step 4: Allocate GPU buffers ──
        self._allocate_buffers()

        # ── Step 5: Build attention backend ──
        self.attn_backend = SmolvlaRtxFlashAttnBackend(
            num_views=self.num_views,
            prefix_len=S_PREFIX,
            chunk_size=self.chunk_size,
            num_vlm_layers=VLM_L,
            num_exp_layers=EXP_L)

        # ── Step 6: Build weights pointer dict ──
        pipeline_weights = self._build_pipeline_weights()

        # ── Step 7: Create pipeline ──
        self.pipeline = SmolvlaPipeline(
            bufs=self._bufs,
            weights=pipeline_weights,
            dims=self._dims)

        # ── Step 8: Load tokenizer ──
        self._tokenizer = self._load_tokenizer()

        # CUDA Graph captured on first predict call
        logger.info(
            "SmolvlaTorchFrontendRtx initialised "
            "(num_views=%d, chunk=%d, steps=%d, device=%s)",
            self.num_views, self.chunk_size, self.num_steps, self.device)

    # ──────────────────────────────────────────────────────────────
    # Weight loading
    # ──────────────────────────────────────────────────────────────

    def _load_weights(self) -> None:
        """Load and convert safetensors, move all tensors to CUDA bf16."""
        raw_ckpt = convert_smolvla_safetensors(self._checkpoint_path)
        self._ckpt_bf16 = {}
        for k, v in raw_ckpt.items():
            if isinstance(v, torch.Tensor):
                self._ckpt_bf16[k] = v.to(self.device, bf16).contiguous()
            elif isinstance(v, list):
                # Per-layer weight lists (expert q/k/v/o, some entries None)
                self._ckpt_bf16[k] = [
                    (t.to(self.device, bf16).contiguous()
                     if isinstance(t, torch.Tensor) else None)
                    for t in v
                ]
            else:
                self._ckpt_bf16[k] = v

        # Keep references for easy access
        self.embedding_weight = self._ckpt_bf16["embedding_weight"]

        logger.info("Loaded %d weight groups to %s",
                    len(self._ckpt_bf16), self.device)

    # Number of trailing elements (bf16 = 2 bytes) to reserve past every
    # weight tensor's logical end, so kernels that over-read the nominal
    # matrix bounds (cuBLASLt alignment-padded tile loads) always land on
    # mapped memory instead of faulting.
    _WEIGHT_TAIL_PAD = 4096

    def _pad_tail(self, t: torch.Tensor, pad: int) -> torch.Tensor:
        """Copy ``t`` into a storage with ``pad`` extra trailing elements.

        Returns a view with the SAME shape, data_ptr, and strides as
        ``t``, whose storage extends ``pad`` elements past the logical
        end. Only ever read by overrun lanes — never real data.
        """
        flat = torch.empty(t.numel() + pad, dtype=t.dtype, device=t.device)
        flat[: t.numel()].copy_(t.reshape(-1))
        return flat[: t.numel()].view(t.shape)

    def _pad_weight_storages(self, exclude: set = frozenset()) -> None:
        """Tail-pad every weight tensor in ``_ckpt_bf16`` (in place).

        See the Step 2b comment in ``__init__`` for the motivation.
        """
        pad = self._WEIGHT_TAIL_PAD
        for k, v in self._ckpt_bf16.items():
            if k in exclude:
                continue
            if isinstance(v, torch.Tensor):
                self._ckpt_bf16[k] = self._pad_tail(v, pad)
            elif isinstance(v, list):
                self._ckpt_bf16[k] = [
                    (self._pad_tail(t, pad)
                     if isinstance(t, torch.Tensor) else t)
                    for t in v
                ]

    def _build_pipeline_weights(self) -> dict:
        """Produce the pointer dict that SmolvlaPipeline expects.

        All pointers point into ``self._ckpt_bf16`` tensors on CUDA.
        """
        W = self._ckpt_bf16

        def p(key: str) -> int:
            return W[key].data_ptr()

        def p_list(key: str) -> list[int]:
            t = W[key]
            stride = t.stride(0) * t.element_size()
            base = t.data_ptr()
            return [base + i * stride for i in range(t.shape[0])]

        weights = {
            # ── Vision ──
            "vision_patch_embedding_w": p("vision_patch_embedding_w"),
            "vision_patch_embedding_b": p("vision_patch_embedding_b"),
            "vision_pre_attn_norm_w": p_list("vision_pre_attn_norm_w"),
            "vision_pre_attn_norm_b": p_list("vision_pre_attn_norm_b"),
            "vision_pre_ffn_norm_w": p_list("vision_pre_ffn_norm_w"),
            "vision_pre_ffn_norm_b": p_list("vision_pre_ffn_norm_b"),
            "vision_attn_qkv_w": p_list("vision_attn_qkv_w"),
            "vision_attn_qkv_b": p_list("vision_attn_qkv_b"),
            "vision_attn_o_w": p_list("vision_attn_o_w"),
            "vision_attn_o_b": p_list("vision_attn_o_b"),
            "vision_ffn_gate_up_w": p_list("vision_ffn_gate_up_w"),
            "vision_ffn_gate_up_b": p_list("vision_ffn_gate_up_b"),
            "vision_ffn_down_w": p_list("vision_ffn_down_w"),
            "vision_ffn_down_b": p_list("vision_ffn_down_b"),
            "vision_final_norm_w": p("vision_final_norm_w"),
            "vision_final_norm_b": p("vision_final_norm_b"),

            # ── Connector ──
            "connector_proj_w": p("connector_proj_w"),

            # ── VLM backbone ──
            "vlm_pre_attn_norm_w": p_list("vlm_pre_attn_norm_w"),
            "vlm_attn_qkv_w": p_list("vlm_attn_qkv_w"),
            "vlm_attn_o_proj_w": p_list("vlm_attn_o_proj_w"),
            "vlm_pre_ffn_norm_w": p_list("vlm_pre_ffn_norm_w"),
            "vlm_ffn_gate_w": p_list("vlm_ffn_gate_w"),
            "vlm_ffn_up_w": p_list("vlm_ffn_up_w"),
            "vlm_ffn_down_proj_w": p_list("vlm_ffn_down_proj_w"),
            "vlm_final_norm_w": p("vlm_final_norm_w"),

            # ── Expert (per-layer pointer lists, some have None placeholders) ──
            "expert_pre_attn_norm_w": p_list("expert_pre_attn_norm_w"),
            "expert_attn_q_proj_w": [
                (W["expert_q_weights"][i].data_ptr() if W["expert_q_weights"][i] is not None else 0)
                for i in range(EXP_L)
            ],
            "expert_attn_k_proj_w": [
                (W["expert_k_weights"][i].data_ptr() if W["expert_k_weights"][i] is not None else 0)
                for i in range(EXP_L)
            ],
            "expert_attn_v_proj_w": [
                (W["expert_v_weights"][i].data_ptr() if W["expert_v_weights"][i] is not None else 0)
                for i in range(EXP_L)
            ],
            "expert_attn_qkv_w": [
                (W["expert_qkv_merged"][i].data_ptr()
                 if W["expert_qkv_merged"][i] is not None
                 else (W["expert_q_weights"][i].data_ptr() if W["expert_q_weights"][i] is not None else 0))
                for i in range(EXP_L)
            ],
            "expert_attn_o_proj_w": [
                w.data_ptr() for w in W["expert_o_weights"]
            ],
            "expert_pre_ffn_norm_w": p_list("expert_pre_ffn_norm_w"),
            "expert_ffn_gate_w": p_list("expert_ffn_gate_w"),
            "expert_ffn_up_w": p_list("expert_ffn_up_w"),
            "expert_ffn_down_proj_w": p_list("expert_ffn_down_proj_w"),
            "expert_final_norm_w": p("expert_final_norm_w"),

            # ── Action head ──
            "action_in_proj_w": p("action_in_proj_w"),
            "action_in_proj_b": p("action_in_proj_b"),
            "action_out_proj_w": p("action_out_proj_w"),
            "action_out_proj_b": p("action_out_proj_b"),

            # ── Time-MLP (runs on GPU per denoising step in the graph) ──
            "time_mlp_in_w": p("action_time_mlp_in_w"),
            "time_mlp_out_w": p("action_time_mlp_out_w"),
            "time_mlp_out_b": p("action_time_mlp_out_b"),
        }
        return weights

    # ──────────────────────────────────────────────────────────────
    # Buffer allocation
    # ──────────────────────────────────────────────────────────────

    def _allocate_buffers(self) -> None:
        """Pre-allocate all GPU working buffers for the pipeline.

        All buffers are BF16 torch tensors on ``self.device``.
        """
        d = self.device
        nv = self.num_views
        cs = self.chunk_size

        self._bufs = {}

        # ── Vision ────────────────────────────────────────────────
        seq_vis = nv * NUM_PATCHES  # 3072
        self._bufs["observation_images_normalized"] = torch.empty(
            nv, 3, 512, 512, dtype=bf16, device=d)
        self._bufs["vision_patches"] = torch.empty(
            seq_vis, VIS_PATCH_FLAT, dtype=bf16, device=d)
        self._bufs["vision_x"] = torch.empty(
            seq_vis, VIS_D, dtype=bf16, device=d)
        self._bufs["vision_x_norm"] = torch.empty(
            seq_vis, VIS_D, dtype=bf16, device=d)
        self._bufs["vision_QKV"] = torch.empty(
            seq_vis, 3 * VIS_D, dtype=bf16, device=d)
        self._bufs["vision_gate_merged"] = torch.empty(
            seq_vis, VIS_FFN, dtype=bf16, device=d)
        self._bufs["vision_hidden"] = torch.empty(
            seq_vis, VIS_FFN, dtype=bf16, device=d)

        # ── Connector ─────────────────────────────────────────────
        n_tokens = nv * TOKENS_PER_CAM  # 192
        self._bufs["connector_shuffled"] = torch.empty(
            n_tokens, PIXEL_SHUFFLE_DIM, dtype=bf16, device=d)
        self._bufs["img_tokens"] = torch.empty(
            n_tokens, VLM_D, dtype=bf16, device=d)

        # ── Prefix ────────────────────────────────────────────────
        self._bufs["lang_embeds"] = torch.empty(
            S_LANG, VLM_D, dtype=bf16, device=d)
        self._bufs["state_embeds"] = torch.empty(
            S_STATE, VLM_D, dtype=bf16, device=d)
        self._bufs["prefix_x"] = torch.empty(
            S_PREFIX, VLM_D, dtype=bf16, device=d)

        # ── VLM encoder ───────────────────────────────────────────
        self._bufs["vlm_x"] = torch.empty(
            S_PREFIX, VLM_D, dtype=bf16, device=d)
        self._bufs["vlm_x_norm"] = torch.empty(
            S_PREFIX, VLM_D, dtype=bf16, device=d)
        self._bufs["vlm_QKV"] = torch.empty(
            S_PREFIX, VLM_QKV_DIM, dtype=bf16, device=d)
        self._bufs["vlm_gate_merged"] = torch.empty(
            S_PREFIX, 2 * VLM_FFN, dtype=bf16, device=d)
        self._bufs["vlm_hidden"] = torch.empty(
            S_PREFIX, VLM_FFN, dtype=bf16, device=d)

        # ── Expert ────────────────────────────────────────────────
        self._bufs["expert_x"] = torch.empty(
            cs, EXP_D, dtype=bf16, device=d)
        self._bufs["expert_x_norm"] = torch.empty(
            cs, EXP_D, dtype=bf16, device=d)
        self._bufs["expert_Q"] = torch.empty(
            cs, EXP_Q_DIM, dtype=bf16, device=d)
        self._bufs["expert_QKV"] = torch.empty(
            cs, EXP_QKV_SA_DIM, dtype=bf16, device=d)
        self._bufs["expert_gate_merged"] = torch.empty(
            cs, 2 * EXP_FFN, dtype=bf16, device=d)
        self._bufs["expert_hidden"] = torch.empty(
            cs, EXP_FFN, dtype=bf16, device=d)

        # ── Denoiser ──────────────────────────────────────────────
        # Pipeline expects (1, chunk, max_action_dim) for noise and velocity
        self._bufs["diffusion_noise"] = torch.empty(
            1, cs, MAX_ACTION_DIM, dtype=bf16, device=d)
        self._bufs["action_velocity"] = torch.empty(
            1, cs, MAX_ACTION_DIM, dtype=bf16, device=d)
        # Per-step sinusoidal timestep embeddings (num_steps, chunk, EXP_D) —
        # uploaded once at predict time; denoiser_step reads row `step`.
        self._bufs["timestep_emb"] = torch.empty(
            self.num_steps, cs, EXP_D, dtype=bf16, device=d)
        # Time-MLP scratch: the time-MLP input cat(action_emb, time_emb[step])
        # cannot be materialized with a flat device copy (per-row K layout),
        # so denoiser_step computes y = action@Wa + time@Wt as two GEMMs.
        # action_cat holds the time-block partial (chunk, EXP_D);
        # action_time_mlp_out the action-block partial + final (chunk, EXP_D).
        self._bufs["action_cat"] = torch.empty(
            cs, EXP_D, dtype=bf16, device=d)
        self._bufs["action_time_mlp_out"] = torch.empty(
            cs, EXP_D, dtype=bf16, device=d)
        # time_mlp_in bias pre-broadcast to (chunk, EXP_D) at capture time —
        # fused_add_silu_bf16 reads a pre-broadcast b.
        self._bufs["time_mlp_in_b_broadcast"] = (
            self._ckpt_bf16["action_time_mlp_in_b"].view(1, EXP_D)
            .expand(cs, EXP_D).contiguous())

        # ── RoPE tables (pre-computed copy, not shared with ckpt) ──
        self._bufs["vlm_rope"] = self._ckpt_bf16["vlm_rope"].clone()
        self._bufs["expert_rope"] = self._ckpt_bf16["expert_rope"].clone()
        # expert_rope base for expert self-attention: qkv_split_rope_devpos
        # reads rope_base = local row 0..49 to apply global positions
        # 193+P..242+P. Default below is P=48 (241..290); _update_lang_len
        # re-creates the view (and re-captures the graph) when P differs.
        self._bufs["expert_rope_sa"] = (
            self._bufs["expert_rope"][S_PREFIX:].contiguous())
        # devpos for the SA branch: K/V write at rows devpos[0]+row.
        # Default P=48 → 241; refreshed per prompt by _update_lang_len.
        self._bufs["expert_kv_offset"] = torch.tensor(
            [S_PREFIX], dtype=torch.int32, device=d)
        # Cross-attn Q RoPE scratch (chunk, EXP_HD) — rope_apply also writes
        # a single-head K whose result is discarded; route it here
        self._bufs["expert_rope_scratch"] = torch.empty(
            cs, EXP_HD, dtype=bf16, device=d)

        # ── Position embedding (expanded to match tiled camera views) ──
        pos_emb = self._ckpt_bf16["vision_position_embedding"]  # (1024, 768)
        self._bufs["vision_position_embedding"] = pos_emb.repeat(nv, 1).contiguous()

        # ── Input staging buffers (host-side for predict()) ──
        self._img_staging = torch.empty(
            nv, 3, 512, 512, dtype=f32, device=d)

        # ── Output buffers ──
        self._z_out = torch.empty(1, S_PREFIX, VLM_D, dtype=f32, device=d)
        self._actions_out = torch.empty(
            1, cs, self.action_dim, dtype=f32, device=d)

        # ── Noise staging buffer ──
        self._noise_staging = torch.empty(
            1, cs, MAX_ACTION_DIM, dtype=bf16, device=d)

        logger.debug("Allocated %d GPU buffers", len(self._bufs))

    # ──────────────────────────────────────────────────────────────
    # Tokenizer
    # ──────────────────────────────────────────────────────────────

    def _load_tokenizer(self):
        """Load the SmolVLM2 tokenizer.

        The LeRobot/RLT reference tokenizes prompts with the SmolVLM2
        processor tokenizer (``tokenizer_name`` in the checkpoint's
        ``tokenizer_processor`` step, e.g. HuggingFaceTB/SmolVLM2-500M-
        Video-Instruct; vocab 49280 — the checkpoint embedding table is
        ``(49280, 960)``). transformers ``AutoTokenizer`` reproduces the
        reference token IDs exactly (same tokenizer.json, right padding
        to ``tokenizer_max_length``). PaliGemma fallbacks (vocab 257152)
        are kept only as a last resort — their IDs are not valid against
        the 49280-row embedding table.
        """
        embedding_vocab = self.embedding_weight.shape[0]
        for local_only in (True, False):
            try:
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(
                    self._tokenizer_id, local_files_only=local_only)
                if getattr(tok, "vocab_size", 0) > embedding_vocab:
                    raise ValueError(
                        f"tokenizer {self._tokenizer_id} vocab "
                        f"{tok.vocab_size} exceeds the checkpoint embedding "
                        f"table ({embedding_vocab} rows) — cannot produce "
                        f"in-vocab token IDs")
                return tok
            except Exception:
                pass
        try:
            from openpi.models.tokenizer import PaligemmaTokenizer
            return PaligemmaTokenizer(max_len=S_LANG)
        except ImportError:
            pass
        try:
            from flash_rt.utils.paligemma_tokenizer import (
                load_paligemma_sentencepiece)
            return load_paligemma_sentencepiece()
        except ImportError:
            raise ImportError(
                "Could not load a SmolVLM2-compatible tokenizer. "
                "Install transformers (AutoTokenizer for %s), openpi, "
                "or ensure flash_rt.utils.paligemma_tokenizer is "
                "available." % self._tokenizer_id)

    def _tokenize_prompt(self, prompt_text: str) -> tuple[torch.Tensor, int]:
        """Tokenize prompt text, return token IDs and length.

        Returns (token_ids, prompt_len) where token_ids is (prompt_len,)
        int64 on CUDA and prompt_len <= S_LANG.
        """
        if isinstance(self._tokenizer, type(lambda: None)):
            # Placeholder — re-raise if called
            raise RuntimeError("Tokenizer not loaded")
        if callable(getattr(self._tokenizer, "__call__", None)) and hasattr(
                self._tokenizer, "pad_token_id"):
            # transformers tokenizer (SmolVLM2 — reference-matching).
            # Same call contract as the RLT reference / LeRobot SmolVLA
            # preprocessor: trailing newline, padding="max_length",
            # truncation=True, max_length=48, right padding. Real tokens
            # occupy rows 0..prompt_len-1; the remainder never enter the
            # graph (compacted prefix).
            if not prompt_text.endswith("\n"):
                prompt_text = f"{prompt_text}\n"
            enc = self._tokenizer(
                prompt_text,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=self._tokenizer_max_length,
            )
            mask = enc["attention_mask"][0].bool()
            prompt_len = int(mask.sum().item())
            token_ids = enc["input_ids"][0][:prompt_len].to(self.device)
            return token_ids, prompt_len
        try:
            # openpi tokenizer returns (tokens, mask)
            tokens_np, mask_np = self._tokenizer.tokenize(prompt_text)
            prompt_len = int(mask_np.sum())
            token_ids = torch.tensor(
                tokens_np[:prompt_len], dtype=torch.long, device=self.device)
            return token_ids, prompt_len
        except (AttributeError, TypeError):
            # SentencePiece tokenizer
            sp = self._tokenizer
            if hasattr(sp, 'bos_id'):
                tokens = [sp.bos_id()] + sp.Encode(prompt_text) + [108]
            else:
                tokens = sp.Encode(prompt_text, add_bos=True)
            token_ids = torch.tensor(tokens, dtype=torch.long,
                                     device=self.device)
            prompt_len = len(token_ids)
            # Truncate to max prompt length
            if prompt_len > S_LANG:
                token_ids = token_ids[:S_LANG]
                prompt_len = S_LANG
            return token_ids, prompt_len

    # ──────────────────────────────────────────────────────────────
    # Prompt embedding
    # ──────────────────────────────────────────────────────────────

    def _embed_prompt(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Embed token IDs using the VLM embedding table.

        Returns (prompt_len, VLM_D) BF16 tensor on CUDA.
        """
        embeds = F.embedding(token_ids, self.embedding_weight)
        embeds = embeds * float(embeds.shape[-1] ** 0.5)
        return embeds.to(bf16)

    # ──────────────────────────────────────────────────────────────
    # State projection
    # ──────────────────────────────────────────────────────────────

    def _project_state(self, state: Optional[np.ndarray]) -> torch.Tensor:
        """Project robot state to VLM dimension via state_proj Linear.

        Args:
            state: (state_dim,) numpy array, or None (uses zeros).

        Returns:
            (1, VLM_D) BF16 tensor on CUDA.
        """
        if state is None:
            state_vec = torch.zeros(1, 32, dtype=f32, device=self.device)
        else:
            # Pad/truncate to 32-dim
            s = np.asarray(state, dtype=np.float32).ravel()
            # MEAN_STD normalization when the checkpoint ships state
            # stats (LeRobot SmolVLA normalizes state before state_proj;
            # checkpoints without state stats pass it through raw).
            state_stats = (self._norm_stats["state"]
                           if self._norm_stats is not None else None)
            if state_stats is not None:
                mean = np.asarray(state_stats["mean"], dtype=np.float32)
                std = np.asarray(state_stats["std"], dtype=np.float32)
                dim = min(len(s), len(mean))
                s = s.copy()
                s[:dim] = (s[:dim] - mean[:dim]) / std[:dim]
            if len(s) > 32:
                s = s[:32]
            elif len(s) < 32:
                s = np.pad(s, (0, 32 - len(s)))
            state_vec = torch.from_numpy(s).to(
                self.device, f32).reshape(1, -1)

        # Project via state_proj Linear(32 → 960). Converter stores
        # weights in (in, out) layout (GEMM B=(K,N) convention), so the
        # matmul is state_vec @ w with no transpose.
        w = self._ckpt_bf16["state_proj_w"]   # (32, 960)
        b = self._ckpt_bf16["state_proj_b"]   # (960,)
        projected = (state_vec.to(bf16) @ w + b).to(bf16)
        return projected  # (1, 960)

    # ──────────────────────────────────────────────────────────────
    # Image preprocessing
    # ──────────────────────────────────────────────────────────────

    def _preprocess_images(self, images) -> torch.Tensor:
        """Preprocess images: resize to 512x512, normalize to [-1, 1].

        Args:
            images: list of (H, W, 3) numpy arrays (uint8 or float).

        Returns:
            (num_views, 3, 512, 512) BF16 tensor on CUDA.
        """
        nv = self.num_views
        result = torch.empty(nv, 3, 512, 512, dtype=bf16, device=self.device)

        for v in range(min(len(images), nv)):
            img = np.asarray(images[v])
            if img.dtype == np.uint8:
                # uint8 [0, 255] → [-1, 1]
                img = img.astype(np.float32) / 127.5 - 1.0
            else:
                # float images (e.g. LeRobot MockManipEnv renders float
                # [0, 1]) → [-1, 1], matching the reference preprocessing
                img = img.astype(np.float32) * 2.0 - 1.0
            if img.shape[:2] != (512, 512):
                # Resize if needed (simple bilinear via torch)
                img_t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
                img_t = F.interpolate(img_t, (512, 512), mode="bilinear",
                                      align_corners=False)
                img = img_t.squeeze(0).permute(1, 2, 0).numpy()

            t = torch.from_numpy(img.astype(np.float32)).to(self.device)
            # Ensure we have (H, W, C) → (C, H, W)
            if t.ndim == 3 and t.shape[2] in (1, 3):
                t = t.permute(2, 0, 1)
            result[v] = t.to(bf16)

        return result

    # ──────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────

    def set_prompt(self, prompt: str, state=None) -> None:
        """Tokenize and embed a fixed prompt (useful for deployment).

        Pre-computes and uploads prompt embeddings to the lang_embeds
        buffer so ``predict()`` can skip tokenization.
        """
        token_ids, prompt_len = self._tokenize_prompt(prompt)
        embeds = self._embed_prompt(token_ids)
        # Copy into lang_embeds buffer
        self._bufs["lang_embeds"][:prompt_len].copy_(embeds)
        self._fixed_prompt_len = prompt_len
        self._fixed_prompt_embeds = embeds.detach().clone()
        logger.info("Set prompt: '%s' (%d tokens)", prompt, prompt_len)

    def predict(self, images, prompt: str, state=None) -> dict:
        """Run SmolVLA inference: vision → VLM → denoised action.

        Args:
            images: list of (H, W, 3) numpy uint8 images (one per camera view).
            prompt: task description string.
            state: optional (state_dim,) numpy array of robot state.

        Returns:
            dict with keys:
                "actions": (chunk_size, action_dim) numpy float32 array
                    (denormalized to data space when the checkpoint
                    ships MEAN_STD stats).
                "z": (1, S_PREFIX, VLM_D) numpy float32 array of VLM
                     prefix hidden states.
        """
        token_ids, prompt_len = self._tokenize_prompt(prompt)
        lang_embeds = self._embed_prompt(token_ids)
        return self._run(images, lang_embeds, prompt_len, state)

    def infer(self, observation, debug: bool = False) -> dict:
        """VLAModel contract — run inference from an observation dict.

        ``observation`` carries ``"images"`` (list of HWC numpy arrays,
        one per camera view — or a dict, whose values are used in
        insertion order) and optionally ``"state"`` ((state_dim,)
        numpy). The prompt comes from a prior :meth:`set_prompt` call —
        this is exactly what ``flash_rt.load_model(...).predict()``
        does. Returns the same dict as :meth:`predict`.

        Raises:
            RuntimeError: if ``set_prompt`` was not called first.
        """
        if self._fixed_prompt_embeds is None:
            raise RuntimeError(
                "SmolVLA infer() requires set_prompt(prompt) to be "
                "called first (flash_rt.load_model(...).predict() does "
                "this for you); got no cached prompt embeddings.")
        images = observation["images"]
        if isinstance(images, dict):
            images = list(images.values())
        state = observation.get("state")
        return self._run(images, self._fixed_prompt_embeds,
                         self._fixed_prompt_len, state, debug=debug)

    def _update_lang_len(self, prompt_len: int) -> None:
        """Adopt the compacted-prefix geometry for ``prompt_len``.

        The reference mask ``att_2d[q,k] = cumsum[k] <= cumsum[q] & pad[q]
        & pad[k]`` excludes padded language positions from every attention
        (VLM prefix, expert cross- and self-attention). FlashRT mirrors
        that by physically omitting padded rows: the prefix stream is
        ``[img 192 | lang P | state]`` (193+P rows) and the expert suffix
        K/V start at row 193+P — exactly the reference's
        ``prefix_offsets = sum(pad_masks)`` (241 at P=48). Padded rows
        therefore never exist in any buffer, so no attention can see them.

        All seqlens, the expert devpos and the expert RoPE base are
        captured into the CUDA graph, so a change of ``prompt_len``
        invalidates the graph (re-captured on the next replay). Called
        once per prompt from ``_run``.
        """
        if prompt_len == self._lang_len:
            return
        self._lang_len = int(prompt_len)
        self._prefix_len = S_IMG + self._lang_len + S_STATE  # 193 + P
        self._dims["lang_len"] = self._lang_len
        self._dims["prefix_len"] = self._prefix_len
        # Suffix K/V devpos + RoPE base for expert self-attention
        # (positions 193+P..242+P per the reference's position_ids).
        # Device-side, on the caller's (graph) stream. rope_sa is only
        # re-created here (P changed), and its pointer is baked into the
        # graph — which the invalidation below drops first.
        self._bufs["expert_kv_offset"].fill_(self._prefix_len)
        self._bufs["expert_rope_sa"] = (
            self._bufs["expert_rope"][
                self._prefix_len:self._prefix_len + self.chunk_size]
            .contiguous())
        # Seqlens and the rope/devpos pointers above are baked into the
        # captured graph — drop it so the next replay re-captures.
        self.graph_recorded = False
        self._graph = None
        logger.info(
            "SmolVLA prompt geometry: lang_len=%d prefix=%d "
            "(CUDA graph will re-capture)",
            self._lang_len, self._prefix_len)

    def _run(self, images, lang_embeds, prompt_len, state,
             debug: bool = False) -> dict:
        """Shared inference body: upload → graph replay → download."""
        # 1. Preprocess images
        img_tensor = self._preprocess_images(images)

        # 2. Project state
        state_embeds = self._project_state(state)

        # 3. Upload all inputs to GPU buffers
        with torch.cuda.stream(self._get_graph_stream()):
            stream = self._graph_torch_stream.cuda_stream

            # Adopt the compacted prefix geometry for this prompt length
            # (re-captures the graph on change; see _update_lang_len).
            self._update_lang_len(prompt_len)

            # Upload images
            self._bufs["observation_images_normalized"].copy_(img_tensor)

            # Upload language embeddings (padded to S_LANG)
            self._bufs["lang_embeds"].zero_()
            self._bufs["lang_embeds"][:prompt_len].copy_(lang_embeds)

            # Upload state embeddings
            self._bufs["state_embeds"].copy_(state_embeds)

            # Upload per-step timestep embeddings (num_steps, chunk, EXP_D)
            self._bufs["timestep_emb"].copy_(self._time_emb)

            # Sample initial noise
            self._noise_staging.normal_()
            self._bufs["diffusion_noise"].copy_(self._noise_staging)

        # 4. Capture CUDA Graph on first call
        if not self.graph_recorded:
            self._capture_graph()

        # 5. Replay graph
        with torch.cuda.stream(self._graph_torch_stream):
            stream = self._graph_torch_stream.cuda_stream
            if self._graph is not None:
                self._graph.replay()
            else:
                self.pipeline.forward(
                    self._gemm_runner(), self.fvk, stream=stream,
                    attn=self.attn_backend)

        # 6. Download outputs
        torch.cuda.synchronize()

        # VLM hidden states -> z_out (final-normed — the reference z is the
        # output of the VLM's final RMSNorm, not the last layer's raw output).
        # The reference z is (1, 241, 960): rows 0..191+P real, rows
        # 192+P..239 exactly zero (masked padding), row 240 the state token.
        # The compacted stream holds [img | lang | state] so the state row
        # is moved to 240 and the padding rows are zeroed.
        vxn = self._bufs["vlm_x_norm"]
        self._z_out.zero_()
        self._z_out[0, :self._prefix_len - 1].copy_(
            vxn[:self._prefix_len - 1].float())
        self._z_out[0, S_PREFIX - 1].copy_(
            vxn[self._prefix_len - 1].float())

        # Diffusion noise -> actions_out
        noise_buf = self._bufs["diffusion_noise"].squeeze(0).float()
        self._actions_out[0].copy_(
            noise_buf[:, :self.action_dim])

        # 7. Denormalize + return numpy
        actions_np = self._actions_out[0].cpu().numpy()
        if self._norm_stats is not None:
            actions_np = unnormalize_actions_mean_std(
                actions_np,
                self._norm_stats["actions"]["mean"],
                self._norm_stats["actions"]["std"])
        return {
            "actions": actions_np,
            "z": self._z_out.cpu().numpy(),
        }

    # ──────────────────────────────────────────────────────────────
    # CUDA Graph capture
    # ──────────────────────────────────────────────────────────────

    def _get_graph_stream(self) -> torch.cuda.Stream:
        if self._graph_torch_stream is None:
            self._graph_torch_stream = torch.cuda.Stream()
        return self._graph_torch_stream

    def _gemm_runner(self):
        """Process-lifetime GemmRunner shared by capture and replay."""
        if getattr(self, "_gemm", None) is None:
            from flash_rt import flash_rt_kernels as fvk
            self.fvk = fvk
            self._gemm = fvk.GemmRunner()
        return self._gemm

    def _capture_graph(self) -> None:
        """Capture the full SmolVLA forward as a single CUDA Graph."""
        logger.info("Capturing CUDA Graph for SmolVLA forward...")

        stream = self._graph_torch_stream
        stream_int = stream.cuda_stream

        # Import fvk for pipeline forward. The GemmRunner is cached on the
        # frontend: its 256 MB cuBLASLt workspace is cudaFree'd in the
        # destructor, and a graph captured with a transient runner would
        # replay into freed memory (illegal access, timing-dependent).
        gemm = self._gemm_runner()

        with torch.cuda.stream(stream):
            # Warmup: one forward pass outside the graph so cuBLAS picks
            # tactics (otherwise the graph captures cuBLAS handshake too).
            self.pipeline.forward(gemm, self.fvk, stream=stream_int,
                                  attn=self.attn_backend)
            # The denoiser's Euler step accumulates into diffusion_noise
            # (F6 residual_add), so the warmup leaves that buffer holding
            # the final denoised output — the capture would otherwise start
            # its denoiser from the warmup's output, corrupting exactly the
            # predict that performs the capture. Re-stage the noise so the
            # captured graph observes the same input state as any replay.
            self._bufs["diffusion_noise"].copy_(self._noise_staging)
            torch.cuda.current_stream().wait_stream(stream)

            # Now capture
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=stream):
                self.pipeline.forward(gemm, self.fvk, stream=stream_int,
                                      attn=self.attn_backend)

        self.graph_recorded = True
        logger.info("CUDA Graph capture complete")

    # ──────────────────────────────────────────────────────────────
    # Latency stats
    # ──────────────────────────────────────────────────────────────

    def get_latency_stats(self) -> dict:
        """Return latency statistics for debugging.

        Requires a ``latency_records`` list attribute (populated by
        ``predict()`` if tracking is enabled).
        """
        records = getattr(self, "latency_records", None)
        if not records:
            return {}
        lat = np.array(records)
        return {
            "count": len(lat),
            "mean_ms": float(np.mean(lat)),
            "std_ms": float(np.std(lat)),
            "min_ms": float(np.min(lat)),
            "max_ms": float(np.max(lat)),
            "p50_ms": float(np.percentile(lat, 50)),
            "p95_ms": float(np.percentile(lat, 95)),
            "hz": float(1000 / np.mean(lat)),
        }
