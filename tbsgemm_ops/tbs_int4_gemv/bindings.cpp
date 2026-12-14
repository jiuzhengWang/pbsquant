#include "bindings.h"
#include <torch/extension.h>


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemv", &int4_per_token_gemv_host,
        "INT4 GeMV with per-token fp16 a_scale + per-channel fp16 b_scale + "
        "optional bias. M ≤ 8, K multiple of 32, N multiple of CtaN ∈ {4, 8, 16}.");
}
