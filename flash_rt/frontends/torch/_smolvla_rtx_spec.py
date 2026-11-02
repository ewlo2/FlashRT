"""Declarative weight spec for SmolVLA on RTX (torch frontend).

Maps SmolVLA safetensors keys to FlashRT weight slots across three
architectural blocks:

  1. SmolVLM vision encoder   — 12-layer SigLIP encoder (768-dim, MHA)
  2. VLM text backbone        — 16-layer SmolLM2 decoder (960-dim, GQA 15/5)
  3. Action expert            — 16-layer decoder (720-dim, alternating SA/CA)

Plus singletons for action head, embeddings, connector, and final norms.

All weights are loaded as BF16 round-trip (no FP8 quant yet — Quant()
transforms land in a later stage once calibration data is available).
"""

from __future__ import annotations

from flash_rt.executors.torch_weights import (
    Attr,
    Cat,
    FusedGateUp,
    FusedQKV,
    TensorList,
    ToFp16,
)
from flash_rt.executors.weight_loader import Item, LayerBlock, ModelWeightSpec

# ═══════════════════════════════════════════════════════════════════════
#  Dimensions
# ═══════════════════════════════════════════════════════════════════════
VIS_L = 12       # vision encoder layers
VLM_L = 16       # VLM text backbone layers
EXP_L = 16       # action expert layers
VLM_D = 960      # VLM hidden width
EXP_D = 720      # expert hidden width
VLM_NH = 15      # VLM query heads
VLM_NKV = 5      # VLM key/value heads (GQA)
EXP_NH = 15      # expert query heads
EXP_NKV = 5      # expert key/value heads
HD = 64          # head dimension
VLM_FFN = 2560   # VLM FFN intermediate
EXP_FFN = 2048   # expert FFN intermediate

# Checkpoint key prefixes (safetensors-native, including lerobot ``model.``)
_VLM = "model.vlm_with_expert.vlm.model"
_EXP = "model.vlm_with_expert.lm_expert"


# ═══════════════════════════════════════════════════════════════════════
#  1. Vision encoder block  (12 layers, SmolVLM SigLIP)
# ═══════════════════════════════════════════════════════════════════════
# Each layer: LayerNorm1 → MHA (Q/K/V/O with bias) → LayerNorm2 → MLP
# (fc1/fc2 with bias).  12 heads × 64 = 768, no GQA, no RoPE interleave.

def _vision_block() -> LayerBlock:
    vvp = f"{_VLM}.vision_model.encoder.layers.{{i}}"
    items = [
        # Pre-attention LayerNorm
        Item("ln_attn_w", f"{vvp}.layer_norm1.weight", [ToFp16()],
             TensorList("_vis_ln_attn_w")),
        Item("ln_attn_b", f"{vvp}.layer_norm1.bias", [ToFp16()],
             TensorList("_vis_ln_attn_b")),
        # Fused QKV (MHA, same shape for all heads → simple Cat)
        Item("qkv_w",
             Cat([f"{vvp}.self_attn.q_proj.weight",
                  f"{vvp}.self_attn.k_proj.weight",
                  f"{vvp}.self_attn.v_proj.weight"], dim=0),
             [ToFp16()], TensorList("_vis_qkv_w")),
        Item("qkv_b",
             Cat([f"{vvp}.self_attn.q_proj.bias",
                  f"{vvp}.self_attn.k_proj.bias",
                  f"{vvp}.self_attn.v_proj.bias"], dim=0),
             [ToFp16()], TensorList("_vis_qkv_b")),
        # Attention output
        Item("o_w", f"{vvp}.self_attn.out_proj.weight", [ToFp16()],
             TensorList("_vis_o_w")),
        Item("o_b", f"{vvp}.self_attn.out_proj.bias", [ToFp16()],
             TensorList("_vis_o_b")),
        # Post-attention LayerNorm
        Item("ln_ffn_w", f"{vvp}.layer_norm2.weight", [ToFp16()],
             TensorList("_vis_ln_ffn_w")),
        Item("ln_ffn_b", f"{vvp}.layer_norm2.bias", [ToFp16()],
             TensorList("_vis_ln_ffn_b")),
        # MLP (fc1/fc2 — SigLIP convention)
        Item("up_w", f"{vvp}.mlp.fc1.weight", [ToFp16()],
             TensorList("_vis_up_w")),
        Item("up_b", f"{vvp}.mlp.fc1.bias", [ToFp16()],
             TensorList("_vis_up_b")),
        Item("down_w", f"{vvp}.mlp.fc2.weight", [ToFp16()],
             TensorList("_vis_down_w")),
        Item("down_b", f"{vvp}.mlp.fc2.bias", [ToFp16()],
             TensorList("_vis_down_b")),
    ]
    return LayerBlock(prefix_fmt="", num_layers=VIS_L, items=items,
                      name="vision")


# ═══════════════════════════════════════════════════════════════════════
#  2. VLM text backbone  (16 layers, SmolLM2 decoder)
# ═══════════════════════════════════════════════════════════════════════
# Each layer: RMSNorm → GQA (15Q/5KV, with RoPE interleave) → RMSNorm →
# SwiGLU MLP (gate/up/down).  No biases on any linear.

def _vlm_block() -> LayerBlock:
    vtp = f"{_VLM}.text_model.layers.{{i}}"
    items = [
        # Pre-attention RMSNorm (no bias)
        Item("in_ln_w", f"{vtp}.input_layernorm.weight", [ToFp16()],
             TensorList("_vlm_in_ln_w")),
        # Fused QKV with RoPE pair-interleave
        Item("qkv_w",
             FusedQKV(
                 q=f"{vtp}.self_attn.q_proj.weight",
                 k=f"{vtp}.self_attn.k_proj.weight",
                 v=f"{vtp}.self_attn.v_proj.weight",
                 interleave_q_heads=VLM_NH,
                 interleave_k_heads=VLM_NKV,
             ),
             [ToFp16()], TensorList("_vlm_qkv_w")),
        # Attention output projection
        Item("o_w", f"{vtp}.self_attn.o_proj.weight", [ToFp16()],
             TensorList("_vlm_o_w")),
        # Post-attention RMSNorm (no bias)
        Item("po_ln_w", f"{vtp}.post_attention_layernorm.weight", [ToFp16()],
             TensorList("_vlm_po_ln_w")),
        # Fused gate+up + down for SwiGLU
        Item("gu_w",
             FusedGateUp(gate=f"{vtp}.mlp.gate_proj.weight",
                         up=f"{vtp}.mlp.up_proj.weight"),
             [ToFp16()], TensorList("_vlm_gu_w")),
        Item("down_w", f"{vtp}.mlp.down_proj.weight", [ToFp16()],
             TensorList("_vlm_down_w")),
    ]
    return LayerBlock(prefix_fmt="", num_layers=VLM_L, items=items,
                      name="vlm")


# ═══════════════════════════════════════════════════════════════════════
#  3. Action expert  (16 layers, alternating SA/CA)
# ═══════════════════════════════════════════════════════════════════════
# Odd layers (1,3,5,…,15): cross-attention to VLM backbone.
#   k_proj / v_proj: Linear(320, 320) — input is VLM KV cache.
# Even layers (0,2,4,…,14): self-attention over expert hidden.
#   k_proj / v_proj: Linear(320, 720) — input is expert hidden.
#
# q_proj is always Linear(960, 720)  (15 heads × 64).
# o_proj is always Linear(720, 960).
#
# We load q/k/v separately (no FusedQKV) because the k/v weight shapes
# differ between layer types.  Fusible items (norm, MLP gate+up, down)
# follow the standard pattern.

def _expert_block() -> LayerBlock:
    ep = f"{_EXP}.layers.{{i}}"
    items = [
        # Pre-attention RMSNorm (no bias)
        Item("in_ln_w", f"{ep}.input_layernorm.weight", [ToFp16()],
             TensorList("_exp_in_ln_w")),
        # Q projection (same across all layers)
        Item("q_w", f"{ep}.self_attn.q_proj.weight", [ToFp16()],
             TensorList("_exp_q_w")),
        # K projection (shape differs: SA vs CA — handled by checkpoint)
        Item("k_w", f"{ep}.self_attn.k_proj.weight", [ToFp16()],
             TensorList("_exp_k_w")),
        # V projection (shape differs: SA vs CA — handled by checkpoint)
        Item("v_w", f"{ep}.self_attn.v_proj.weight", [ToFp16()],
             TensorList("_exp_v_w")),
        # Attention output projection
        Item("o_w", f"{ep}.self_attn.o_proj.weight", [ToFp16()],
             TensorList("_exp_o_w")),
        # Post-attention RMSNorm (no bias)
        Item("po_ln_w", f"{ep}.post_attention_layernorm.weight", [ToFp16()],
             TensorList("_exp_po_ln_w")),
        # Fused gate+up + down for SwiGLU
        Item("gu_w",
             FusedGateUp(gate=f"{ep}.mlp.gate_proj.weight",
                         up=f"{ep}.mlp.up_proj.weight"),
             [ToFp16()], TensorList("_exp_gu_w")),
        Item("down_w", f"{ep}.mlp.down_proj.weight", [ToFp16()],
             TensorList("_exp_down_w")),
    ]
    return LayerBlock(prefix_fmt="", num_layers=EXP_L, items=items,
                      name="expert")


# ═══════════════════════════════════════════════════════════════════════
#  Singletons  (action head, embeddings, connector, final norms)
# ═══════════════════════════════════════════════════════════════════════

def _singletons() -> list[Item]:
    items: list[Item] = []

    # -- Action head linears (all have weight + bias) -------------------
    for name in ("state_proj", "action_in_proj",
                 "action_out_proj", "action_time_mlp_in",
                 "action_time_mlp_out"):
        items.append(Item(
            f"{name}.weight",
            f"model.{name}.weight",
            [ToFp16()], Attr(f"{name}_weight"),
        ))
        items.append(Item(
            f"{name}.bias",
            f"model.{name}.bias",
            [ToFp16()], Attr(f"{name}_bias"),
        ))

    # -- VLM vision embeddings -----------------------------------------
    items.extend([
        Item("patch_embed",
             f"{_VLM}.vision_model.embeddings.patch_embedding.weight",
             [ToFp16()], Attr("patch_embedding_weight")),
        Item("pos_embed",
             f"{_VLM}.vision_model.embeddings.position_embedding.weight",
             [ToFp16()], Attr("position_embedding_weight")),
    ])

    # -- Connector (modality projection: vision→text space) ------------
    # The real checkpoint key carries the extra ``.proj.`` segment
    # (``nn.Sequential(proj=Linear(...))`` in SmolVLM2).
    items.append(Item(
        "modality_proj",
        f"{_VLM}.connector.modality_projection.proj.weight",
        [ToFp16()], Attr("modality_projection_weight"),
    ))

    # -- VLM text embeddings + final RMSNorm ---------------------------
    items.extend([
        Item("embed_tokens",
             f"{_VLM}.text_model.embed_tokens.weight",
             [ToFp16()], Attr("embed_tokens_weight")),
        Item("vlm_norm",
             f"{_VLM}.text_model.norm.weight",
             [ToFp16()], Attr("vlm_norm_weight")),
    ])

    # -- Expert final RMSNorm ------------------------------------------
    items.append(Item(
        "expert_norm",
        f"{_EXP}.norm.weight",
        [ToFp16()], Attr("expert_norm_weight"),
    ))

    return items


# ═══════════════════════════════════════════════════════════════════════
#  Spec builder
# ═══════════════════════════════════════════════════════════════════════

def build_spec() -> ModelWeightSpec:
    """Build the SmolVLA RTX weight spec.

    Returns a ``ModelWeightSpec`` whose enumerated keys cover all tensors
    in a SmolVLA safetensors checkpoint (vision encoder + VLM backbone +
    action expert + singletons).
    """
    return ModelWeightSpec(
        framework="torch",
        singletons=_singletons(),
        blocks=[
            _vision_block(),
            _vlm_block(),
            _expert_block(),
        ],
    )


# Pre-built spec instance for direct import by the frontend.
SPEC: ModelWeightSpec = build_spec()

__all__ = ["SPEC", "build_spec"]
