#include <stddef.h>
#include <torch/all.h>
#include "cutlass/cutlass.h"
#include "cutlass/integer_subbyte.h"

#include "scaled_mm_c2x.cuh"
#include "scaled_mm_c2x_sm80_dispatch.cuh"

/*
   Float-scale variant of the quantized GEMM using CUTLASS 2.x API.
   Supports both INT8 (a/b dtype=int8) and INT4 (a/b dtype=uint8, packed).
*/

template <typename ElementAB,
          template <typename, typename> typename Epilogue,
          typename... EpilogueArgs>
void cutlass_scaled_mm_blockint_sm80_dispatch_out(
    torch::Tensor& out, torch::Tensor const& a,
    torch::Tensor const& b,
    torch::Tensor const& int_ratios,
    int block_size,
    EpilogueArgs&&... epilogue_args) {
  if (out.dtype() == torch::kBFloat16) {
    return cutlass_gemm_blockint_sm80_dispatch<ElementAB, cutlass::bfloat16_t, Epilogue>(
        out, a, b, int_ratios, block_size,
        std::forward<EpilogueArgs>(epilogue_args)...);
  } else {
    TORCH_CHECK(out.dtype() == torch::kFloat16);
    return cutlass_gemm_blockint_sm80_dispatch<ElementAB, cutlass::half_t, Epilogue>(
        out, a, b, int_ratios, block_size,
        std::forward<EpilogueArgs>(epilogue_args)...);
  }
}

template <typename ElementAB,
          template <typename, typename> typename Epilogue,
          typename... EpilogueArgs>
void cutlass_scaled_mm_blockint_sm80_dispatch_fast_out(
    torch::Tensor& out, torch::Tensor const& a,
    torch::Tensor const& b,
    torch::Tensor const& int_ratios,
    int block_size,
    EpilogueArgs&&... epilogue_args) {
  if (out.dtype() == torch::kBFloat16) {
    return cutlass_gemm_blockint_sm80_dispatch_fast<ElementAB, cutlass::bfloat16_t, Epilogue>(
        out, a, b, int_ratios, block_size,
        std::forward<EpilogueArgs>(epilogue_args)...);
  } else {
    TORCH_CHECK(out.dtype() == torch::kFloat16);
    return cutlass_gemm_blockint_sm80_dispatch_fast<ElementAB, cutlass::half_t, Epilogue>(
        out, a, b, int_ratios, block_size,
        std::forward<EpilogueArgs>(epilogue_args)...);
  }
}

void cutlass_scaled_mm_blockint_sm80(
    torch::Tensor& out, torch::Tensor const& a,
    torch::Tensor const& b,
    torch::Tensor const& int_ratios,
    int block_size,
    torch::Tensor const& a_scales,
    torch::Tensor const& b_scales,
    c10::optional<torch::Tensor> const& bias) {
  TORCH_CHECK(a_scales.dtype() == torch::kFloat32);
  TORCH_CHECK(b_scales.dtype() == torch::kFloat32);
  TORCH_CHECK(a.dtype() == b.dtype(),
              "a and b must have the same dtype, got ", a.dtype(), " and ", b.dtype());

  bool is_int4 = (a.dtype() == torch::kUInt8);
  bool is_int8 = (a.dtype() == torch::kInt8);
  TORCH_CHECK(is_int4 || is_int8,
              "a/b must be int8 (INT8) or uint8 (INT4 packed), got ", a.dtype());

  if (is_int8) {
    // INT8 path
    if (bias) {
      TORCH_CHECK(bias->dtype() == out.dtype());
      return cutlass_scaled_mm_blockint_sm80_dispatch_out<int8_t, ScaledEpilogueBias>(
          out, a, b, int_ratios, block_size, a_scales, b_scales, *bias);
    } else {
      return cutlass_scaled_mm_blockint_sm80_dispatch_out<int8_t, ScaledEpilogue>(
          out, a, b, int_ratios, block_size, a_scales, b_scales);
    }
  } else {
    // INT4 packed path
    if (bias) {
      TORCH_CHECK(bias->dtype() == out.dtype());
      return cutlass_scaled_mm_blockint_sm80_dispatch_out<cutlass::int4b_t, ScaledEpilogueBias>(
          out, a, b, int_ratios, block_size, a_scales, b_scales, *bias);
    } else {
      return cutlass_scaled_mm_blockint_sm80_dispatch_out<cutlass::int4b_t, ScaledEpilogue>(
          out, a, b, int_ratios, block_size, a_scales, b_scales);
    }
  }
}

// Fast path for small M (<=64) with larger N-tiles
void cutlass_scaled_mm_blockint_sm80_fast(
    torch::Tensor& out, torch::Tensor const& a,
    torch::Tensor const& b,
    torch::Tensor const& int_ratios,
    int block_size,
    torch::Tensor const& a_scales,
    torch::Tensor const& b_scales,
    c10::optional<torch::Tensor> const& bias) {
  TORCH_CHECK(a_scales.dtype() == torch::kFloat32);
  TORCH_CHECK(b_scales.dtype() == torch::kFloat32);
  TORCH_CHECK(a.dtype() == b.dtype(),
              "a and b must have the same dtype, got ", a.dtype(), " and ", b.dtype());

  bool is_int4 = (a.dtype() == torch::kUInt8);
  bool is_int8 = (a.dtype() == torch::kInt8);
  TORCH_CHECK(is_int4 || is_int8,
              "a/b must be int8 (INT8) or uint8 (INT4 packed), got ", a.dtype());

  if (is_int8) {
    if (bias) {
      TORCH_CHECK(bias->dtype() == out.dtype());
      return cutlass_scaled_mm_blockint_sm80_dispatch_fast_out<int8_t, ScaledEpilogueBias>(
          out, a, b, int_ratios, block_size, a_scales, b_scales, *bias);
    } else {
      return cutlass_scaled_mm_blockint_sm80_dispatch_fast_out<int8_t, ScaledEpilogue>(
          out, a, b, int_ratios, block_size, a_scales, b_scales);
    }
  } else {
    if (bias) {
      TORCH_CHECK(bias->dtype() == out.dtype());
      return cutlass_scaled_mm_blockint_sm80_dispatch_fast_out<cutlass::int4b_t, ScaledEpilogueBias>(
          out, a, b, int_ratios, block_size, a_scales, b_scales, *bias);
    } else {
      return cutlass_scaled_mm_blockint_sm80_dispatch_fast_out<cutlass::int4b_t, ScaledEpilogue>(
          out, a, b, int_ratios, block_size, a_scales, b_scales);
    }
  }
}
