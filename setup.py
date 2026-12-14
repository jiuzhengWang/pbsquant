import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import torch.utils.cpp_extension as torch_cpp_ext


# QuaRot's gemm.cu/quant.cu use raw half * half / int → int4b_t conversions
# that PyTorch's default nvcc flags forbid (see QuaRot/setup.py).
def _allow_half_operators_for_quarot():
    for flag in (
        "-D__CUDA_NO_HALF_OPERATORS__",
        "-D__CUDA_NO_HALF_CONVERSIONS__",
        "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-D__CUDA_NO_HALF2_OPERATORS__",
    ):
        try:
            torch_cpp_ext.COMMON_NVCC_FLAGS.remove(flag)
        except ValueError:
            pass


_allow_half_operators_for_quarot()

setup_dir = os.path.dirname(os.path.abspath(__file__))

cutlass_include_dir = os.path.join(setup_dir, "third_party/cutlass/include")
cutlass_util_dir = os.path.join(setup_dir, "third_party/cutlass/tools/util/include")
tbsgemm_w4a4_blockint_src_dir = os.path.join(
    setup_dir, "tbsgemm_ops/tbsgemm_w4a4_blockint"
)
tbs_int_quant_src_dir = os.path.join(setup_dir, "tbsgemm_ops/tbs_int_quant")
tbs_int4_gemv_src_dir = os.path.join(setup_dir, "tbsgemm_ops/tbs_int4_gemv")

# QuaRot kernel sources, bundled into e2e/quarot/kernels/ for the e2e pipeline.
e2e_quarot_kernels_inc_dir = os.path.join(setup_dir, "e2e/quarot/kernels/include")

ext_modules = [
    CUDAExtension(
        name="tbsgemm_ops._tbsgemm_w4a4_blockint",
        sources=[
            "./tbsgemm_ops/tbsgemm_w4a4_blockint/scaled_mm_c2x.cu",
            "./tbsgemm_ops/tbsgemm_w4a4_blockint/scaled_mm_entry.cu",
            "./tbsgemm_ops/tbsgemm_w4a4_blockint/decode_kernel.cu",
            "./tbsgemm_ops/tbsgemm_w4a4_blockint/bindings.cpp",
        ],
        include_dirs=[
            cutlass_include_dir,
            cutlass_util_dir,
            tbsgemm_w4a4_blockint_src_dir,
        ],
        extra_link_args=[],
        extra_compile_args={
            "cxx": ["-std=c++20"],
            # Only sm_80 (A800 target). sm_90 doubles compile time.
            "nvcc": ["-std=c++20", "-arch=sm_80"],
        },
    ),
    # Bundled QuaRot kernels (matmul / sym_quant / sym_dequant only). Built as
    # e2e.quarot._CUDA so the e2e pipeline does not depend on a separate
    # ``quarot`` install. flashinfer (KV-cache decode) is intentionally omitted
    # — the e2e keeps KV in FP16. See e2e/README.md.
    CUDAExtension(
        name="e2e.quarot._CUDA",
        sources=[
            "./e2e/quarot/kernels/bindings.cpp",
            "./e2e/quarot/kernels/gemm.cu",
            "./e2e/quarot/kernels/quant.cu",
            "./e2e/quarot/kernels/fused_quant.cu",
        ],
        include_dirs=[
            cutlass_include_dir,
            cutlass_util_dir,
            e2e_quarot_kernels_inc_dir,
        ],
        extra_link_args=[],
        extra_compile_args={
            "cxx": ["-std=c++20"],
            "nvcc": [
                "-std=c++20",
                "-gencode",
                "arch=compute_75,code=sm_75",
                "-gencode",
                "arch=compute_80,code=sm_80",
                "-gencode",
                "arch=compute_86,code=sm_86",
            ],
        },
    ),
    # Fused TBS-int input quantization: block-128 Hadamard + per-(token,block)
    # absmax + INT-ratio + INT4 pack. Replaces the PyTorch op chain in
    # e2e/tbs/nn.py:TbsIntDownProj.forward.
    CUDAExtension(
        name="tbsgemm_ops._tbs_int_quant",
        sources=[
            "./tbsgemm_ops/tbs_int_quant/kernel.cu",
            "./tbsgemm_ops/tbs_int_quant/bindings.cpp",
        ],
        include_dirs=[tbs_int_quant_src_dir],
        extra_link_args=[],
        extra_compile_args={
            "cxx": ["-std=c++20"],
            "nvcc": ["-std=c++20", "-arch=sm_80"],
        },
    ),
    # Hand-written INT4 GeMV for M ≤ 8 at small K (q/k/v/o/up/gate decode).
    # Replaces ``quarot._CUDA.matmul + sym_dequant`` two-step path with a
    # single fused dp4a + LDG.128 kernel; tuned for K=4096.
    CUDAExtension(
        name="tbsgemm_ops._tbs_int4_gemv",
        sources=[
            "./tbsgemm_ops/tbs_int4_gemv/gemv.cu",
            "./tbsgemm_ops/tbs_int4_gemv/bindings.cpp",
        ],
        include_dirs=[tbs_int4_gemv_src_dir],
        extra_link_args=[],
        extra_compile_args={
            "cxx": ["-std=c++20"],
            "nvcc": ["-std=c++20", "-arch=sm_80"],
        },
    ),
]

setup(ext_modules=ext_modules, cmdclass={"build_ext": BuildExtension})
