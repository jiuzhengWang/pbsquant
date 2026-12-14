#include "bindings.h"
#include <torch/extension.h>
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mm", &cutlass_scaled_mm_blockint,
          "Fused INT8 GEMM with float per-group dequant + per-token/channel scales");
    m.def("mv", &cutlass_scaled_mv_blockint,
          "Decode (GeMV) for W4A4 with per-(token, block) INT16 ratio (M <= 8)");
    m.def("mm_fast", &cutlass_scaled_mm_blockint_fast,
          "Fast CUTLASS GEMM for small M (M <= 64) with larger N-tiles");
    m.def("mv_fast", &cutlass_scaled_mv_blockint_fast,
          "Fast decode (GeMV) for M <= 16 with CtaN=8, Threads=256");
}
