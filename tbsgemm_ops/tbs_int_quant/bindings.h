#ifndef TBS_INT_QUANT_BINDINGS_H
#define TBS_INT_QUANT_BINDINGS_H

#include <torch/types.h>


/* Fused TBS-int input quantization (block-Hadamard + per-(token,block)
 * absmax + INT-ratio + INT4 pack) for `down_proj` input.
 *
 * Inputs:
 *   x         [M, K]            fp16, contiguous
 *   ratio_max int (typ. 1023)
 *
 * Outputs (in-place):
 *   x_packed  [M, K/2]          uint8 (INT4 packed)
 *   ratio     [M, K/128]        int16, in [0, ratio_max]
 *   a_global  [M]               fp32  = token_max / 7 / ratio_max
 *
 * block_size is hardcoded to 128.
 */
void tbs_int_quant_pack_host(
    torch::Tensor const& x,
    torch::Tensor& x_packed,
    torch::Tensor& ratio,
    torch::Tensor& a_global,
    int ratio_max);

#endif  // TBS_INT_QUANT_BINDINGS_H
