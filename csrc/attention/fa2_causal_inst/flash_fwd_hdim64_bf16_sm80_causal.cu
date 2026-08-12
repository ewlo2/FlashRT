// FlashRT — FA2 causal instantiation for (bf16, head_dim=64).
//
// Add-only sibling of csrc/attention/flash_attn_2_src/flash_attn/
// flash_fwd_hdim64_bf16_sm80.cu (which only specializes
// run_mha_fwd_<bf16, 64, false>). The vendored launch template
// already supports Is_causal=true (flash_fwd_launch_template.h),
// so this file just adds the matching specialization for the
// causal path. The vendored tree is not edited.
//
// Used by csrc/attention/fa2_wrapper_causal.cu — the SmolVLA expert
// self-attention (even layers) runs causal FA2 at head_dim=64 with
// seqlen_k > seqlen_q (prefix + suffix), which reproduces the
// reference [full prefix | causal suffix] mask. No split-KV variant:
// hdim64 always takes the no-split path (mirrors the non-causal
// wrapper's hdim64 rule).
#include "namespace_config.h"
#include "flash_fwd_launch_template.h"

namespace FLASH_NAMESPACE {

template<>
void run_mha_fwd_<cutlass::bfloat16_t, 64, true>(Flash_fwd_params &params, cudaStream_t stream) {
    run_mha_fwd_hdim64<cutlass::bfloat16_t, true>(params, stream);
}

}  // namespace FLASH_NAMESPACE
