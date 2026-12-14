#ifndef BINGDING_FLOAT_H
#define BINGDING_FLOAT_H
#include <torch/types.h>
#include <c10/cuda/CUDAGuard.h>

void cutlass_scaled_mm_blockint(
    torch::Tensor& c, torch::Tensor const& a,
    torch::Tensor const& b,
    torch::Tensor const& int_ratios,
    int block_size,
    torch::Tensor const& a_scales,
    torch::Tensor const& b_scales,
    c10::optional<torch::Tensor> const& bias);

void cutlass_scaled_mv_blockint(
    torch::Tensor& c, torch::Tensor const& a,
    torch::Tensor const& b,
    torch::Tensor const& int_ratios,
    int block_size,
    torch::Tensor const& a_scales,
    torch::Tensor const& b_scales,
    c10::optional<torch::Tensor> const& bias);

void cutlass_scaled_mm_blockint_fast(
    torch::Tensor& c, torch::Tensor const& a,
    torch::Tensor const& b,
    torch::Tensor const& int_ratios,
    int block_size,
    torch::Tensor const& a_scales,
    torch::Tensor const& b_scales,
    c10::optional<torch::Tensor> const& bias);

void cutlass_scaled_mv_blockint_fast(
    torch::Tensor& c, torch::Tensor const& a,
    torch::Tensor const& b,
    torch::Tensor const& int_ratios,
    int block_size,
    torch::Tensor const& a_scales,
    torch::Tensor const& b_scales,
    c10::optional<torch::Tensor> const& bias);

#endif
