#include "bindings.h"
#include <torch/extension.h>


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("quant_pack", &tbs_int_quant_pack_host,
        "Fused block-128 Hadamard + per-(token, block) INT4 quant + pack. "
        "Writes x_packed/ratio/a_global in place.");
}
