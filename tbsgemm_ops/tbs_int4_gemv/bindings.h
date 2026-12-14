#ifndef TBS_INT4_GEMV_BINDINGS_H
#define TBS_INT4_GEMV_BINDINGS_H

#include <torch/types.h>


/* INT4 GeMV with per-token + per-channel fp16 scales.
 *
 * Drop-in replacement for QuaRot's ``Linear4bit.forward`` at decode (M ≤ 8):
 *
 *   out[m, n] = a_scale[m] * b_scale[n] * Σ_k A_int[m,k] * B_int[n,k] + bias[n]
 *
 * Args (all CUDA, contiguous):
 *   out      [M, N]      float16   pre-allocated output
 *   a        [M, K/2]    uint8     INT4 packed input (low nibble = even index)
 *   b        [N, K/2]    uint8     INT4 packed weight
 *   a_scale  [M] or [M,1] float16  per-token absmax/7
 *   b_scale  [N] or [N,1] float16  per-channel weight scale
 *   bias     [N]          float16  optional
 */
void int4_per_token_gemv_host(
    torch::Tensor& out,
    torch::Tensor const& a,
    torch::Tensor const& b,
    torch::Tensor const& a_scale,
    torch::Tensor const& b_scale,
    c10::optional<torch::Tensor> const& bias);

#endif  // TBS_INT4_GEMV_BINDINGS_H
