// ================================================================
// FlashRT — Patch embedding kernel declarations
// GPU im2col + fused bias + positional embedding
// ================================================================
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

// GPU im2col: (nv, 224, 224, 3) → (nv*256, 588)
// Pure strided copy, bit-exact, no computation.
void patch_im2col(const half* input, half* output, int nv,
                  cudaStream_t stream = 0);

// GPU im2col for SmolVLM2 vision: (nv, 3, 512, 512) BF16 NCHW →
// (nv*1024, 768), 16×16 patches, patch-pixel order (ph, pw, c).
void patch_im2col_bf16(const __nv_bfloat16* input, __nv_bfloat16* output,
                       int nv, cudaStream_t stream = 0);

// Add bias + positional embedding to patch GEMM output (FP16)
// output[i,j] += bias[j] + pos_emb[i % S_per_view, j]
void patch_embed_bias_pos(half* output, const half* bias, const half* pos_emb,
                          int S, int D, int S_per_view,
                          cudaStream_t stream = 0);
