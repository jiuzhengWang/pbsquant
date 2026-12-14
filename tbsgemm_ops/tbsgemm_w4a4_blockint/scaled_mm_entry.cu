#include <cudaTypedefs.h>

#include <c10/cuda/CUDAGuard.h>
#include <torch/all.h>
#include "bindings.h"

void cutlass_scaled_mm_blockint_sm80(
    torch::Tensor& c, torch::Tensor const& a,
    torch::Tensor const& b,
    torch::Tensor const& int_ratios,
    int block_size,
    torch::Tensor const& a_scales,
    torch::Tensor const& b_scales,
    c10::optional<torch::Tensor> const& bias);

void cutlass_scaled_mm_blockint_sm80_fast(
    torch::Tensor& c, torch::Tensor const& a,
    torch::Tensor const& b,
    torch::Tensor const& int_ratios,
    int block_size,
    torch::Tensor const& a_scales,
    torch::Tensor const& b_scales,
    c10::optional<torch::Tensor> const& bias);

void cutlass_scaled_mm_blockint(
    torch::Tensor& c, torch::Tensor const& a,
    torch::Tensor const& b,
    torch::Tensor const& int_ratios,
    int block_size,
    torch::Tensor const& a_scales,
    torch::Tensor const& b_scales,
    c10::optional<torch::Tensor> const& bias) {
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && c.dim() == 2);
  TORCH_CHECK(a.dtype() == b.dtype(),
              "a and b must have the same dtype");

  bool is_int4 = (a.dtype() == torch::kUInt8);
  bool is_int8 = (a.dtype() == torch::kInt8);
  TORCH_CHECK(is_int4 || is_int8,
              "a/b must be int8 (INT8) or uint8 (INT4 packed), got ", a.dtype());

  // For INT4 packed: a is [M, K/2] uint8, actual K = a.size(1) * 2
  // For INT8:        a is [M, K] int8,    actual K = a.size(1)
  int k_packed = a.size(1);                   // packed dim
  int k = is_int4 ? k_packed * 2 : k_packed;  // actual K in elements

  // Conformality
  TORCH_CHECK(c.size(0) == a.size(0) && a.size(1) == b.size(1) &&
              b.size(0) == c.size(1));
  TORCH_CHECK(a_scales.numel() == 1 || a_scales.numel() == a.size(0));
  TORCH_CHECK(b_scales.numel() == 1 || b_scales.numel() == b.size(0));

  // Strides and alignment
  TORCH_CHECK(a.stride(1) == 1 && c.stride(1) == 1);  // Row-major
  TORCH_CHECK(b.stride(1) == 1);                       // Column-major
  TORCH_CHECK(c.stride(0) % 16 == 0 &&
              b.stride(0) % 16 == 0);  // 16 Byte Alignment
  TORCH_CHECK(a_scales.is_contiguous() && b_scales.is_contiguous());

  // INT ratios: int16, 2D [M, K/block_size] (per-(token,block)) only.
  TORCH_CHECK(int_ratios.dtype() == torch::kInt16,
              "int_ratios must be int16, got ", int_ratios.dtype());
  TORCH_CHECK(int_ratios.is_contiguous());
  TORCH_CHECK(block_size > 0 && k % block_size == 0,
              "K (", k, ") must be divisible by block_size (", block_size, ")");
  int num_blocks = k / block_size;
  TORCH_CHECK(int_ratios.dim() == 2,
              "int_ratios must be 2D [M, K/block_size], got dim=", int_ratios.dim());
  TORCH_CHECK(int_ratios.size(0) == a.size(0) && int_ratios.size(1) == num_blocks,
              "2D int_ratios shape must be [M=", a.size(0),
              ", K/bs=", num_blocks, "], got [",
              int_ratios.size(0), ", ", int_ratios.size(1), "]");

  if (bias) {
    TORCH_CHECK(bias->numel() == b.size(0) && bias->is_contiguous() &&
                bias->dim() == 1);
  }

  at::cuda::OptionalCUDAGuard const device_guard(device_of(a));

  cutlass_scaled_mm_blockint_sm80(c, a, b, int_ratios, block_size,
                                  a_scales, b_scales, bias);
}

void cutlass_scaled_mm_blockint_fast(
    torch::Tensor& c, torch::Tensor const& a,
    torch::Tensor const& b,
    torch::Tensor const& int_ratios,
    int block_size,
    torch::Tensor const& a_scales,
    torch::Tensor const& b_scales,
    c10::optional<torch::Tensor> const& bias) {
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && c.dim() == 2);
  TORCH_CHECK(a.dtype() == b.dtype(),
              "a and b must have the same dtype, got ", a.dtype(), " and ", b.dtype());

  bool is_int4 = (a.dtype() == torch::kUInt8);
  bool is_int8 = (a.dtype() == torch::kInt8);
  TORCH_CHECK(is_int4 || is_int8,
              "a/b must be int8 (INT8) or uint8 (INT4 packed), got ", a.dtype());

  int k_packed = a.size(1);
  int k = is_int4 ? k_packed * 2 : k_packed;

  TORCH_CHECK(c.size(0) == a.size(0) && a.size(1) == b.size(1) &&
              b.size(0) == c.size(1));
  TORCH_CHECK(a_scales.numel() == 1 || a_scales.numel() == a.size(0));
  TORCH_CHECK(b_scales.numel() == 1 || b_scales.numel() == b.size(0));

  TORCH_CHECK(a.stride(1) == 1 && c.stride(1) == 1);
  TORCH_CHECK(b.stride(1) == 1);
  TORCH_CHECK(c.stride(0) % 16 == 0 &&
              b.stride(0) % 16 == 0);
  TORCH_CHECK(a_scales.is_contiguous() && b_scales.is_contiguous());

  TORCH_CHECK(int_ratios.dtype() == torch::kInt16,
              "int_ratios must be int16, got ", int_ratios.dtype());
  TORCH_CHECK(int_ratios.is_contiguous());
  TORCH_CHECK(block_size > 0 && k % block_size == 0,
              "K (", k, ") must be divisible by block_size (", block_size, ")");
  int num_blocks = k / block_size;
  TORCH_CHECK(int_ratios.dim() == 2,
              "int_ratios must be 2D [M, K/block_size]");
  TORCH_CHECK(int_ratios.size(0) == a.size(0) && int_ratios.size(1) == num_blocks,
              "2D int_ratios shape must be [M=", a.size(0),
              ", K/bs=", num_blocks, "]");

  if (bias) {
    TORCH_CHECK(bias->numel() == b.size(0) && bias->is_contiguous() &&
                bias->dim() == 1);
  }

  at::cuda::OptionalCUDAGuard const device_guard(device_of(a));

  cutlass_scaled_mm_blockint_sm80_fast(c, a, b, int_ratios, block_size,
                                       a_scales, b_scales, bias);
}
