#pragma once
#include <stddef.h>
#include <torch/all.h>

#include <ATen/cuda/CUDAContext.h>

// clang-format off
#include "cute/tensor.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cutlass/numeric_types.h"

#include "cutlass/cutlass.h"
#include "cutlass/gemm_coord.h"
#include "cutlass/arch/mma_sm75.h"
#include "cutlass/arch/arch.h"
#include "cutlass/arch/mma.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"

#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"

#include "broadcast_load_epilogue_c2x.hpp"
#include "visitor_acc_fetch_int32cast.hpp"
#include "common.hpp"
// clang-format on

using namespace cute;

/*
   INT-ratio variant of the fused W4A4 GEMM.

   The mainloop holds a single INT32 accumulator. Every K-block boundary
   (every tiles_per_group K-tiles), the partial INT32 sum is multiplied
   by the per-group INT16 ratio (via IMAD on CUDA cores) and added to a
   running INT32 main accumulator.  No FP32 ops in the mainloop.

   Epilogue: int32 → fp32 cast (NOT bit-cast), then scaled by per-token
   a_global (= max_block_amax[m] / qmax / RATIO_MAX) and per-channel
   b_scales[n], + bias.
*/

template <typename Kernel>
struct enable_sm80_plus : Kernel {
  template <typename... Args>
  CUTLASS_DEVICE static void invoke(Args&&... args) {
#if defined __CUDA_ARCH__ && __CUDA_ARCH__ >= 800
    Kernel::invoke(std::forward<Args>(args)...);
#endif
  }
};

/*
 * Base class with common load descriptors.
 * Uses VisitorAccFetchAsFloat32Cast — int32 -> fp32 numerical cast.
 */
template <typename ElementD, typename OutputTileThreadMap>
struct ScaledEpilogueBase {
 protected:
  // ★ Use cast (not bit-cast) for the INT-mainloop variant
  using Accum = cutlass::epilogue::threadblock::VisitorAccFetchAsFloat32Cast;

  template <typename T>
  using ColOrScalarLoad =
      cutlass::epilogue::threadblock::VisitorColOrScalarBroadcast<
          OutputTileThreadMap, T, Stride<Int<1>, Int<0>, Int<0>>>;

  template <typename T>
  using RowOrScalarLoad =
      cutlass::epilogue::threadblock::VisitorRowOrScalarBroadcast<
          OutputTileThreadMap, T, Stride<Int<0>, Int<1>, Int<0>>>;

  template <typename T>
  using ColLoad = cutlass::epilogue::threadblock::VisitorColBroadcast<
      OutputTileThreadMap, T, Stride<Int<1>, Int<0>, Int<0>>>;

  template <typename T>
  using RowLoad = cutlass::epilogue::threadblock::VisitorRowBroadcast<
      OutputTileThreadMap, T, Stride<Int<0>, Int<1>, Int<0>>>;

  template <typename T>
  using RowOrZeroLoad =
      cutlass::epilogue::threadblock::VisitorRowOrZeroBroadcast<
          OutputTileThreadMap, T, Stride<Int<0>, Int<1>, Int<0>>>;

  template <typename Descriptor, typename T>
  static auto args_from_tensor(torch::Tensor const& tensor) {
    using Arguments = typename Descriptor::Arguments;
    auto* data_ptr = static_cast<T*>(tensor.data_ptr());
    if constexpr (std::is_same_v<Descriptor, ColOrScalarLoad<T>> ||
                  std::is_same_v<Descriptor, RowOrScalarLoad<T>>) {
      return Arguments{data_ptr, tensor.numel() != 1};
    } else {
      static_assert(!std::is_same_v<Descriptor, RowOrZeroLoad<T>>);
      return Arguments{data_ptr};
    }
  }

  template <typename Descriptor, typename T>
  static auto args_from_tensor(c10::optional<torch::Tensor> const& tensor) {
    static_assert(std::is_same_v<Descriptor, RowOrZeroLoad<T>>);
    using Arguments = typename Descriptor::Arguments;
    auto* data_ptr = tensor ? static_cast<T*>(tensor->data_ptr()) : nullptr;
    return Arguments{data_ptr};
  }
};

/*
 * ScaledEpilogue: accum (float via bit-cast) * b_scales * a_scales → output
 *
 * Since Accum now returns Array<float, N>, VisitorCompute's
 * NumericArrayConverter<float, float> is identity — values pass through
 * correctly.
 */
template <typename ElementD, typename OutputTileThreadMap>
struct ScaledEpilogue
    : private ScaledEpilogueBase<ElementD, OutputTileThreadMap> {
 private:
  using SUPER = ScaledEpilogueBase<ElementD, OutputTileThreadMap>;
  using Accum = typename SUPER::Accum;
  using ScaleA = typename SUPER::template ColOrScalarLoad<float>;
  using ScaleB = typename SUPER::template RowOrScalarLoad<float>;

  using Compute0 = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::multiplies, float, float,
      cutlass::FloatRoundStyle::round_to_nearest>;

  using EVTCompute0 =
      cutlass::epilogue::threadblock::Sm80EVT<Compute0, ScaleB, Accum>;

  using Compute1 = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::multiplies, ElementD, float,
      cutlass::FloatRoundStyle::round_to_nearest>;

 public:
  using EVTCompute =
      cutlass::epilogue::threadblock::Sm80EVT<Compute1, ScaleA, EVTCompute0>;
  using ArgumentType = typename EVTCompute::Arguments;

  static ArgumentType prepare_args(torch::Tensor const& a_scales,
                                   torch::Tensor const& b_scales) {
    auto a_args = SUPER::template args_from_tensor<ScaleA, float>(a_scales);
    auto b_args = SUPER::template args_from_tensor<ScaleB, float>(b_scales);

    typename EVTCompute0::Arguments evt0_args{b_args};
    return ArgumentType{a_args, evt0_args};
  }
};

/*
 * ScaledEpilogueBias: accum * b_scales * a_scales + bias → output
 */
template <typename ElementD, typename OutputTileThreadMap>
struct ScaledEpilogueBias
    : protected ScaledEpilogueBase<ElementD, OutputTileThreadMap> {
 protected:
  using SUPER = ScaledEpilogueBase<ElementD, OutputTileThreadMap>;
  using Accum = typename SUPER::Accum;
  using ScaleA = typename SUPER::template ColOrScalarLoad<float>;
  using ScaleB = typename SUPER::template RowOrScalarLoad<float>;
  using Bias = typename SUPER::template RowLoad<ElementD>;
  using Compute0 = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::multiplies, float, float,
      cutlass::FloatRoundStyle::round_to_nearest>;

  using EVTCompute0 =
      cutlass::epilogue::threadblock::Sm80EVT<Compute0, ScaleB, Accum>;

  using Compute1 = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::multiply_add, ElementD, float,
      cutlass::FloatRoundStyle::round_to_nearest>;

 public:
  using EVTCompute = cutlass::epilogue::threadblock::Sm80EVT<Compute1, ScaleA,
                                                             EVTCompute0, Bias>;
  using ArgumentType = typename EVTCompute::Arguments;
  static ArgumentType prepare_args(torch::Tensor const& a_scales,
                                   torch::Tensor const& b_scales,
                                   torch::Tensor const& bias) {
    auto a_args = SUPER::template args_from_tensor<ScaleA, float>(a_scales);
    auto b_args = SUPER::template args_from_tensor<ScaleB, float>(b_scales);
    auto bias_args = SUPER::template args_from_tensor<Bias, ElementD>(bias);

    typename EVTCompute0::Arguments evt0_args{b_args};
    return ArgumentType{a_args, evt0_args, bias_args};
  }
};

template <typename Arch, template <typename> typename ArchGuard,
          typename ElementAB_, typename ElementD_,
          template <typename, typename> typename Epilogue_, typename TileShape,
          typename WarpShape, typename InstructionShape, int32_t MainLoopStages,
          typename FP8MathOperator = cutlass::arch::OpMultiplyAdd>
struct cutlass_2x_gemm {
  using ElementAB = ElementAB_;
  using ElementD = ElementD_;

  // MMA accumulator is always int32 for integer types (INT8/INT4)
  static constexpr bool kIsInteger =
      std::is_same_v<ElementAB, int8_t> ||
      std::is_same_v<ElementAB, cutlass::int4b_t>;

  using ElementAcc =
      typename std::conditional<kIsInteger, int32_t, float>::type;

  using Operator =
      typename std::conditional<kIsInteger,
                                cutlass::arch::OpMultiplyAddSaturate,
                                FP8MathOperator>::type;

  // Alignment: 128 bits / element_bits
  static constexpr int kAlignmentAB =
      128 / cutlass::sizeof_bits<ElementAB>::value;

  using OutputTileThreadMap =
      cutlass::epilogue::threadblock::OutputTileThreadLayout<
          TileShape, WarpShape, float, 4, 1 /* epilogue stages */
          >;

  using Epilogue = Epilogue_<ElementD, OutputTileThreadMap>;
  using EVTCompute = typename Epilogue::EVTCompute;

  using D = cutlass::epilogue::threadblock::VisitorAuxStore<
      OutputTileThreadMap, ElementD, cutlass::FloatRoundStyle::round_to_nearest,
      Stride<int64_t, Int<1>, Int<0>>>;

  using EVTD = cutlass::epilogue::threadblock::Sm80EVT<D, EVTCompute>;

  // clang-format off
  using RowMajor = typename cutlass::layout::RowMajor;
  using ColumnMajor = typename cutlass::layout::ColumnMajor;
  using KernelType =
    ArchGuard<typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      ElementAB, RowMajor, cutlass::ComplexTransform::kNone, kAlignmentAB,
      ElementAB, ColumnMajor, cutlass::ComplexTransform::kNone, kAlignmentAB,
      float, cutlass::layout::RowMajor, 4,
      ElementAcc, float, cutlass::arch::OpClassTensorOp,
      Arch,
      TileShape, WarpShape, InstructionShape,
      EVTD,
      cutlass::gemm::threadblock::ThreadblockSwizzleStreamK,
      MainLoopStages, Operator,
      1 /* epilogue stages */
      >::GemmKernel>;
  // clang-format on

  using Op = cutlass::gemm::device::GemmUniversalAdapter<KernelType>;
};

template <typename Gemm, typename... EpilogueArgs>
inline void cutlass_gemm_caller(torch::Tensor& out, torch::Tensor const& a,
                                torch::Tensor const& b,
                                torch::Tensor const& int_ratios,
                                int block_size,
                                EpilogueArgs&&... epilogue_params) {
  using ElementAB = typename Gemm::ElementAB;
  using ElementD = typename Gemm::ElementD;

  int32_t m = a.size(0);
  int32_t n = b.size(0);
  int32_t k;
  int64_t lda, ldb;

  // INT4: a/b are packed uint8 [M, K/2] / [N, K/2], 2 int4 per byte
  // INT8: a/b are int8 [M, K] / [N, K]
  if constexpr (std::is_same_v<ElementAB, cutlass::int4b_t>) {
    k = a.size(1) * 2;            // actual K in int4 elements
    lda = a.stride(0) * 2;        // stride in int4 elements
    ldb = b.stride(0) * 2;
  } else {
    k = a.size(1);
    lda = a.stride(0);
    ldb = b.stride(0);
  }

  int64_t ldc = out.stride(0);
  cutlass::gemm::GemmCoord problem_size{m, n, k};

  using StrideC = Stride<int64_t, Int<1>, Int<0>>;
  StrideC c_stride{ldc, Int<1>{}, Int<0>{}};

  auto a_ptr = reinterpret_cast<ElementAB const*>(a.data_ptr());
  auto b_ptr = reinterpret_cast<ElementAB const*>(b.data_ptr());
  auto c_ptr = static_cast<ElementD*>(out.data_ptr());

  // INT-ratio tensor: int16 (signed 16-bit). cutlass expects int16_t const*.
  auto int_ratios_ptr = reinterpret_cast<int16_t const*>(int_ratios.data_ptr<int16_t>());

  // TileK = 128 elements for both INT8 and INT4 configs
  constexpr int kTileK = 128;
  TORCH_CHECK(block_size % kTileK == 0,
              "block_size (", block_size, ") must be a multiple of kTileK (", kTileK, ")");
  int tiles_per_group = block_size / kTileK;

  typename Gemm::D::Arguments d_args{c_ptr, c_stride};

  using Epilogue = typename Gemm::Epilogue;
  auto evt_args =
      Epilogue::prepare_args(std::forward<EpilogueArgs>(epilogue_params)...);

  typename Gemm::EVTD::Arguments epilogue_args{
      evt_args,
      d_args,
  };

  // Build Arguments: idx/scale/group_size are unused (nullptr, nullptr, 0),
  // int_ratios and tiles_per_group carry the new parameters.
  // MUST use kGemm (not kGemmSplitKParallel): StreamK reduction would re-add
  // partials at int32 boundaries, but our partial sums are pre-scaled.
  typename Gemm::Op::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      problem_size,
      1,
      epilogue_args,
      a_ptr,
      b_ptr,
      nullptr,
      nullptr,
      0, 0, 0, 0,
      lda, ldb, ldc, ldc,
      nullptr,            // idx (unused)
      nullptr,            // scale (unused)
      0};                 // group_size (unused)

  // int_ratios: 2D [M, num_blocks] per-(token, block) path only
  TORCH_CHECK(int_ratios.dim() == 2,
              "int_ratios must be 2D [M, K/block_size]");
  TORCH_CHECK(int_ratios.size(0) == m && int_ratios.size(1) == k / block_size,
              "2D int_ratios shape must be [M, K/block_size]");
  args.int_ratios_2d = int_ratios_ptr;
  args.M_total = m;
  args.num_blocks = k / block_size;
  args.tiles_per_group = tiles_per_group;

  // Launch the CUTLASS GEMM kernel.
  typename Gemm::Op gemm_op;
  size_t workspace_size = gemm_op.get_workspace_size(args);
  auto const workspace_options =
      torch::TensorOptions().dtype(torch::kUInt8).device(a.device());
  auto workspace = torch::empty(workspace_size, workspace_options);

  auto stream = at::cuda::getCurrentCUDAStream(a.get_device());

  CUTLASS_CHECK(gemm_op.can_implement(args));
  cutlass::Status status = gemm_op(args, workspace.data_ptr(), stream);
  CUTLASS_CHECK(status);
}

template <typename Gemm, typename FallbackGemm, typename... EpilogueArgs>
inline void fallback_cutlass_gemm_caller(torch::Tensor& out,
                                         torch::Tensor const& a,
                                         torch::Tensor const& b,
                                         torch::Tensor const& int_ratios,
                                         int block_size,
                                         EpilogueArgs&&... args) {
  static const int max_shared_mem_per_block_opt_in =
      get_cuda_max_shared_memory_per_block_opt_in(0);

  size_t const gemm_shared_mem_size =
      sizeof(typename Gemm::KernelType::SharedStorage);
  size_t const fallback_gemm_shared_mem_size =
      sizeof(typename FallbackGemm::KernelType::SharedStorage);

  if (gemm_shared_mem_size <= max_shared_mem_per_block_opt_in) {
    return cutlass_gemm_caller<Gemm>(out, a, b, int_ratios, block_size,
                                     std::forward<EpilogueArgs>(args)...);
  } else {
    TORCH_CHECK(fallback_gemm_shared_mem_size <=
                max_shared_mem_per_block_opt_in);
    return cutlass_gemm_caller<FallbackGemm>(
        out, a, b, int_ratios, block_size,
        std::forward<EpilogueArgs>(args)...);
  }
}
