#pragma once

#include "scaled_mm_c2x.cuh"

/**
 * SM80 Gemm kernel configurations for the float-scale variant.
 *
 * All configs enforce kPartitionsK=1 (WarpK = TileK) so that no cross-warp
 * accumulator reduction is performed on the bit-cast FP32 accum values.
 *
 * INT8:  InstructionShape 16x8x32,  alignment 16
 * INT4:  InstructionShape 16x8x64,  alignment 32
 * Both share the same TileShape/WarpShape (only InstructionK differs).
 */

// ============================================================
// InstructionShape selector: INT8 -> 16x8x32, INT4 -> 16x8x64
// ============================================================
template <typename ElementAB>
struct InstructionShapeSelector;

template <>
struct InstructionShapeSelector<int8_t> {
  using Shape = cutlass::gemm::GemmShape<16, 8, 32>;
};

template <>
struct InstructionShapeSelector<cutlass::int4b_t> {
  using Shape = cutlass::gemm::GemmShape<16, 8, 64>;
};

// ============================================================
// Tile configurations (shared by INT8 and INT4)
// ============================================================

template <typename InType, typename OutType,
          template <typename, typename> typename Epilogue>
struct sm80_config_default {
  // M in (128, inf) or M in (64, 128] with large N
  // 8 warps = 256 threads, accum = 64/thread, dual = 128 regs
  using TileShape = typename cutlass::gemm::GemmShape<128, 128, 128>;
  using WarpShape = typename cutlass::gemm::GemmShape<32, 64, 128>;
  using InstructionShape = typename InstructionShapeSelector<InType>::Shape;
  using Cutlass2xGemm =
      cutlass_2x_gemm<cutlass::arch::Sm80, enable_sm80_plus, InType, OutType,
                      Epilogue, TileShape, WarpShape, InstructionShape, 5>;
};

template <typename InType, typename OutType,
          template <typename, typename> typename Epilogue>
struct sm80_config_M64 {
  // M in (32, 64] or M in (64, 128] with small N
  // 4 warps = 128 threads
  using TileShape = typename cutlass::gemm::GemmShape<64, 128, 128>;
  using WarpShape = typename cutlass::gemm::GemmShape<32, 64, 128>;
  using InstructionShape = typename InstructionShapeSelector<InType>::Shape;
  using Cutlass2xGemm =
      cutlass_2x_gemm<cutlass::arch::Sm80, enable_sm80_plus, InType, OutType,
                      Epilogue, TileShape, WarpShape, InstructionShape, 5>;
};

template <typename InType, typename OutType,
          template <typename, typename> typename Epilogue>
struct sm80_config_M32 {
  // M in (16, 32]
  // 1 warp = 32 threads
  using TileShape = typename cutlass::gemm::GemmShape<32, 64, 128>;
  using WarpShape = typename cutlass::gemm::GemmShape<32, 64, 128>;
  using InstructionShape = typename InstructionShapeSelector<InType>::Shape;
  using Cutlass2xGemm =
      cutlass_2x_gemm<cutlass::arch::Sm80, enable_sm80_plus, InType, OutType,
                      Epilogue, TileShape, WarpShape, InstructionShape, 5>;
};

template <typename InType, typename OutType,
          template <typename, typename> typename Epilogue>
struct sm80_config_M16 {
  // M in [1, 16]
  // 1 warp = 32 threads
  using TileShape = typename cutlass::gemm::GemmShape<16, 64, 128>;
  using WarpShape = typename cutlass::gemm::GemmShape<16, 64, 128>;
  using InstructionShape = typename InstructionShapeSelector<InType>::Shape;
  using Cutlass2xGemm =
      cutlass_2x_gemm<cutlass::arch::Sm80, enable_sm80_plus, InType, OutType,
                      Epilogue, TileShape, WarpShape, InstructionShape, 5>;
};

// ============================================================
// Fast tile configurations for small M with moderate/large N
// Larger N-tiles improve occupancy on A800 (108 SMs)
// ============================================================

template <typename InType, typename OutType,
          template <typename, typename> typename Epilogue>
struct sm80_config_M16_fast {
  // M in [1, 16], N-tile = 128 (2x larger than base M16)
  // 2 warps = 64 threads
  // Shared memory (INT4): A=16*128*0.5=1K, B=128*128*0.5=8K, accum=16*128*4=8K
  // Total ~17KB << 164KB/SM (A800)
  using TileShape = typename cutlass::gemm::GemmShape<16, 128, 128>;
  using WarpShape = typename cutlass::gemm::GemmShape<16, 64, 128>;
  using InstructionShape = typename InstructionShapeSelector<InType>::Shape;
  using Cutlass2xGemm =
      cutlass_2x_gemm<cutlass::arch::Sm80, enable_sm80_plus, InType, OutType,
                      Epilogue, TileShape, WarpShape, InstructionShape, 5>;
};

template <typename InType, typename OutType,
          template <typename, typename> typename Epilogue>
struct sm80_config_M32_fast {
  // M in (16, 32], N-tile = 128 (2x larger than base M32)
  // 4 warps = 128 threads
  // Shared memory (INT4): A=32*128*0.5=2K, B=128*128*0.5=8K, accum=32*128*4=16K
  // Total ~26KB << 164KB/SM (A800)
  using TileShape = typename cutlass::gemm::GemmShape<32, 128, 128>;
  using WarpShape = typename cutlass::gemm::GemmShape<32, 64, 128>;
  using InstructionShape = typename InstructionShapeSelector<InType>::Shape;
  using Cutlass2xGemm =
      cutlass_2x_gemm<cutlass::arch::Sm80, enable_sm80_plus, InType, OutType,
                      Epilogue, TileShape, WarpShape, InstructionShape, 5>;
};

template <typename InType, typename OutType,
          template <typename, typename> typename Epilogue>
struct sm80_config_M64_fast {
  // M in (32, 64], N-tile = 256 (2x larger than base M64)
  // 8 warps = 256 threads
  // Shared memory (INT4): A=64*128*0.5=4K, B=256*128*0.5=16K, accum=64*256*4=64K
  // Total ~84KB < 164KB/SM (A800)
  using TileShape = typename cutlass::gemm::GemmShape<64, 256, 128>;
  using WarpShape = typename cutlass::gemm::GemmShape<32, 128, 128>;
  using InstructionShape = typename InstructionShapeSelector<InType>::Shape;
  using Cutlass2xGemm =
      cutlass_2x_gemm<cutlass::arch::Sm80, enable_sm80_plus, InType, OutType,
                      Epilogue, TileShape, WarpShape, InstructionShape, 5>;
};

// ============================================================
// Dispatch by M dimension (works for both INT8 and INT4)
// ============================================================

template <typename InType, typename OutType,
          template <typename, typename> typename Epilogue,
          typename... EpilogueArgs>
inline void cutlass_gemm_blockint_sm80_dispatch(torch::Tensor& out,
                                       torch::Tensor const& a,
                                       torch::Tensor const& b,
                                       torch::Tensor const& int_ratios,
                                       int block_size,
                                       EpilogueArgs&&... args) {
  using Cutlass2xGemmDefault =
      typename sm80_config_default<InType, OutType, Epilogue>::Cutlass2xGemm;
  using Cutlass2xGemmM128BigN =
      typename sm80_config_default<InType, OutType, Epilogue>::Cutlass2xGemm;
  using Cutlass2xGemmM128SmallN =
      typename sm80_config_M64<InType, OutType, Epilogue>::Cutlass2xGemm;
  using Cutlass2xGemmM64 =
      typename sm80_config_M64<InType, OutType, Epilogue>::Cutlass2xGemm;
  using Cutlass2xGemmM32 =
      typename sm80_config_M32<InType, OutType, Epilogue>::Cutlass2xGemm;
  using Cutlass2xGemmM16 =
      typename sm80_config_M16<InType, OutType, Epilogue>::Cutlass2xGemm;

  using FallbackGemm =
      typename sm80_config_M32<InType, OutType, Epilogue>::Cutlass2xGemm;

  uint32_t const m = a.size(0);
  uint32_t const mp2 =
      std::max(static_cast<uint32_t>(16), next_pow_2(m));
  if (mp2 <= 16) {
    return fallback_cutlass_gemm_caller<Cutlass2xGemmM16, FallbackGemm>(
        out, a, b, int_ratios, block_size,
        std::forward<EpilogueArgs>(args)...);
  } else if (mp2 <= 32) {
    return fallback_cutlass_gemm_caller<Cutlass2xGemmM32, FallbackGemm>(
        out, a, b, int_ratios, block_size,
        std::forward<EpilogueArgs>(args)...);
  } else if (mp2 <= 64) {
    return fallback_cutlass_gemm_caller<Cutlass2xGemmM64, FallbackGemm>(
        out, a, b, int_ratios, block_size,
        std::forward<EpilogueArgs>(args)...);
  } else if (mp2 <= 128) {
    uint32_t const n = out.size(1);
    bool const small_n = n < 8192;
    if (small_n) {
      return fallback_cutlass_gemm_caller<Cutlass2xGemmM128SmallN,
                                          FallbackGemm>(
          out, a, b, int_ratios, block_size,
          std::forward<EpilogueArgs>(args)...);
    } else {
      return fallback_cutlass_gemm_caller<Cutlass2xGemmM128BigN, FallbackGemm>(
          out, a, b, int_ratios, block_size,
          std::forward<EpilogueArgs>(args)...);
    }
  } else {
    return fallback_cutlass_gemm_caller<Cutlass2xGemmDefault, FallbackGemm>(
        out, a, b, int_ratios, block_size,
        std::forward<EpilogueArgs>(args)...);
  }
}

// ============================================================
// Fast dispatch for small M (<=64) with larger N-tiles
// Falls back to default config for M > 64
// ============================================================

template <typename InType, typename OutType,
          template <typename, typename> typename Epilogue,
          typename... EpilogueArgs>
inline void cutlass_gemm_blockint_sm80_dispatch_fast(torch::Tensor& out,
                                       torch::Tensor const& a,
                                       torch::Tensor const& b,
                                       torch::Tensor const& int_ratios,
                                       int block_size,
                                       EpilogueArgs&&... args) {
  using Cutlass2xGemmM16Fast =
      typename sm80_config_M16_fast<InType, OutType, Epilogue>::Cutlass2xGemm;
  using Cutlass2xGemmM32Fast =
      typename sm80_config_M32_fast<InType, OutType, Epilogue>::Cutlass2xGemm;
  using Cutlass2xGemmDefault =
      typename sm80_config_default<InType, OutType, Epilogue>::Cutlass2xGemm;

  using FallbackGemm =
      typename sm80_config_M32_fast<InType, OutType, Epilogue>::Cutlass2xGemm;

  uint32_t const m = a.size(0);
  uint32_t const mp2 =
      std::max(static_cast<uint32_t>(16), next_pow_2(m));
  if (mp2 <= 16) {
    return fallback_cutlass_gemm_caller<Cutlass2xGemmM16Fast, FallbackGemm>(
        out, a, b, int_ratios, block_size,
        std::forward<EpilogueArgs>(args)...);
  } else if (mp2 <= 32) {
    return fallback_cutlass_gemm_caller<Cutlass2xGemmM32Fast, FallbackGemm>(
        out, a, b, int_ratios, block_size,
        std::forward<EpilogueArgs>(args)...);
  } else {
    return fallback_cutlass_gemm_caller<Cutlass2xGemmDefault, FallbackGemm>(
        out, a, b, int_ratios, block_size,
        std::forward<EpilogueArgs>(args)...);
  }
}
