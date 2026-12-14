#pragma once

#include "cutlass/epilogue/threadblock/fusion/visitor_load.hpp"

namespace cutlass {
namespace epilogue {
namespace threadblock {

/// VisitorAccFetchAsFloat32Cast
///
/// Casts the INT32 accumulator to FP32 (same numerical value, *not* a bit-cast
/// like VisitorAccFetchAsFloat). This is the right fetcher for the integer-
/// mainloop variant where the accumulator already holds the final scaled
/// INT32 partial sum (= Σ_g ratio[g] * partial_int32[g]).
struct VisitorAccFetchAsFloat32Cast : VisitorImpl2x<> {

  using VisitorImpl2x<>::VisitorImpl2x;

  struct Callbacks : EmptyCallbacks {
    template <class ElementAccumulator, int FragmentSize>
    CUTLASS_DEVICE Array<float, FragmentSize>
    visit(int iter_idx, int row_idx, int column_idx, int frg_idx,
          Array<ElementAccumulator, FragmentSize> const& frg_acc) {
      Array<float, FragmentSize> result;
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < FragmentSize; ++i) {
        result[i] = static_cast<float>(static_cast<int32_t>(frg_acc[i]));
      }
      return result;
    }
  };

  template <class ProblemShape>
  CUTLASS_DEVICE auto
  get_callbacks(
    gemm::GemmCoord threadblock_tile_offset,
    int thread_idx,
    ProblemShape problem_shape
  ) {
    return Callbacks{};
  }
};

}  // namespace threadblock
}  // namespace epilogue
}  // namespace cutlass
