#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include <gemm.h>
#include <quant.h>


/*
 * Bundled QuaRot kernel bindings (e2e/quarot/_CUDA).
 *
 * This is a slimmed-down version of QuaRot/quarot/kernels/bindings.cpp:
 *   - keeps  matmul / sym_quant / sym_dequant   (used by the QuaRot Linear4bit path)
 *   - drops  flashinfer batch_decode / init_kv / append_kv  (we don't quantize the
 *            KV cache in this e2e — KV stays FP16, see e2e/README.md)
 *   - adds   fused_sym_quant_pack                (per-token absmax + INT4
 *            quant + pack in one kernel; replaces the PyTorch chain in
 *            quarot.nn.Quantizer.forward)
 *
 * Stream handling: every host function pulls the PyTorch current CUDA stream
 * via c10::cuda::getCurrentCUDAStream() and forwards it down. Default-stream
 * launches break torch.cuda.CUDAGraph capture (the captured stream wouldn't
 * see the work).
 */


// Declared in fused_quant.cu.
std::vector<torch::Tensor> fused_sym_quant_pack(
    torch::Tensor const& x,
    double clip_ratio);


torch::Tensor matmul(const torch::Tensor &A, const torch::Tensor &B)
{
    torch::checkAllContiguous("matmul", {{A, "A", 0}, {B, "B", 1}});
    torch::checkDeviceType("matmul", {A, B}, at::DeviceType::CUDA);
    torch::checkAllSameGPU("matmul", {{A, "A", 0}, {B, "B", 1}});

    uint32_t M = A.size(0);
    uint32_t N = B.size(0);
    uint32_t K = A.size(1) * kElementsPerVector;  // 4-bit packing on the columns
    auto C = torch::empty({M, N}, torch::dtype(torch::kInt32).device(A.device()));

    auto stream = c10::cuda::getCurrentCUDAStream(A.device().index());
    matmul_host(
        A.data_ptr<Int4Storage>(),
        B.data_ptr<Int4Storage>(),
        M, N, K,
        C.data_ptr<int32_t>(),
        stream.stream());

    return C;
}


torch::Tensor sym_quant(const torch::Tensor &x, const torch::Tensor &scale)
{
    torch::checkAllContiguous("sym_quant", {{x, "x", 0}, {scale, "scale", 1}});
    torch::checkDeviceType("sym_quant", {x, scale}, at::DeviceType::CUDA);
    torch::checkSameGPU("sym_quant", {x, "x", 0}, {scale, "scale", 1});
    torch::checkSize("sym_quant", torch::TensorArg{scale, "scale", 1}, 0, x.size(0));

    uint32_t rows = x.size(0);
    uint32_t colsSrc = x.size(1);
    uint32_t colsDst = cdiv(colsSrc, kElementsPerVector);

    auto q = torch::empty(
        {rows, colsDst},
        torch::dtype(torch::kUInt8).device(x.device()));

    auto stream = c10::cuda::getCurrentCUDAStream(x.device().index());
    sym_quant_host(
        (half *)x.data_ptr(),
        (half *)scale.data_ptr(),
        rows, colsSrc, colsDst,
        q.data_ptr<Int4Storage>(),
        stream.stream());

    return q;
}


torch::Tensor sym_dequant(const torch::Tensor &q,
                          const torch::Tensor &scale_row,
                          const torch::Tensor &scale_col,
                          const int bits)
{
    torch::checkAllContiguous("sym_dequant",
        {{q, "q", 0}, {scale_row, "scale_row", 1}, {scale_col, "scale_col", 2}});
    torch::checkDeviceType("sym_dequant", {q, scale_row, scale_col}, at::DeviceType::CUDA);
    torch::checkAllSameGPU("sym_dequant",
        {{q, "q", 0}, {scale_row, "scale_row", 1}, {scale_col, "scale_col", 2}});

    uint32_t rows = q.size(0);
    uint32_t cols = q.size(1);
    torch::checkSize("sym_dequant", torch::TensorArg{scale_row, "scale_row", 1}, 0, rows);
    torch::checkSize("sym_dequant", torch::TensorArg{scale_col, "scale_col", 2}, 0, cols);

    auto x = torch::empty(q.sizes(), torch::dtype(torch::kHalf).device(q.device()));

    auto stream = c10::cuda::getCurrentCUDAStream(q.device().index());
    switch (bits)
    {
        case 32:
            sym_dequant_host(
                q.data_ptr<int32_t>(),
                (half *)scale_row.data_ptr(),
                (half *)scale_col.data_ptr(),
                rows, cols,
                (half *)x.data_ptr(),
                stream.stream());
            break;
        default:
            TORCH_CHECK(false, "Unsupported data type")
    }

    return x;
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("matmul", &matmul,
          "input: (A: torch.Tensor(M x K, UINT8, CUDA), "
          "B: torch.Tensor(N x K, UINT8, CUDA))\n"
          "output: torch.Tensor(M x N, INT32, CUDA)\n"
          "output = int4Unpacking(A) @ int4Unpacking(B)^T",
          py::arg("A"), py::arg("B"));

    m.def("sym_quant", &sym_quant,
          "input: (src: torch.Tensor(M x N, FP16, CUDA), "
          "scale: torch.Tensor(M x 1, FP16, CUDA))\n"
          "output: torch.Tensor(M x ceil(N / 2), UINT8, CUDA)",
          py::arg("x"), py::arg("scale"));

    m.def("sym_dequant", &sym_dequant,
          "input: (q: torch.Tensor(M x N, INT32), "
          "scale_row: torch.Tensor(M x 1, FP16), "
          "scale_col: torch.Tensor(1 x N, FP16), bits: int)\n"
          "output: torch.Tensor(M x N, FP16)\n"
          "output = q * scale_row * scale_col",
          py::arg("q"), py::arg("scale_row"), py::arg("scale_col"), py::arg("bits"));

    m.def("fused_sym_quant_pack", &fused_sym_quant_pack,
          "input: (x: torch.Tensor(M x K, FP16, CUDA), clip_ratio: float)\n"
          "returns [x_packed (M x K/2 UINT8), scales_x (M x 1 FP16)]\n"
          "Fused per-token absmax + symmetric INT4 quantization + pack.",
          py::arg("x"), py::arg("clip_ratio"));
}
