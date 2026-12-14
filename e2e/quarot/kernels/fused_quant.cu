/*
 * Fused per-token symmetric INT4 quantization + pack.
 *
 * Replaces the PyTorch op chain in quarot.nn.Quantizer.forward —
 *
 *     scales_x = (torch.max(torch.abs(x), dim=-1)[0].unsqueeze(1) / 7)
 *                  .to(torch.float16) * input_clip_ratio
 *     quantized_x = quarot._CUDA.sym_quant(x, scales_x)
 *
 * — into a single CUDA kernel.
 *
 * Layout:
 *   grid  = (M,)   1 CTA per token
 *   block = 256 threads (8 warps), single-pass, smem-buffered input
 *
 * Per CTA:
 *   1. Cooperative load x[m, :] into smem (vectorized fp16x8 = float4).
 *      Each thread also tracks its local absmax during the load.
 *   2. Warp shuffle reduce → CTA reduce → token_amax.
 *   3. ``scales_x[m] = (token_amax / 7) * clip_ratio`` (fp16).
 *   4. Compute ``inv_scale = 7 / (token_amax * clip_ratio)`` (fp32).
 *   5. Quantize from smem in pairs (2 elements / thread / step) → INT4 nibble
 *      pairs → uint8 byte → store.
 *
 * Pack convention (matches sym_quant in quant.cu and pack_i4):
 *   byte k = (q[2k] & 0x0F) | (q[2k+1] << 4)   (low nibble = even index)
 *
 * Constraints:
 *   - K must be multiple of 32 (vector load/store alignment)
 *   - K * sizeof(half) <= 100KB (smem budget on A100/A800 with opt-in)
 *   - x dtype = float16
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include "common.h"
#include "int4.h"


namespace {

constexpr int kQMin = -8;
constexpr int kQMax = 7;
constexpr int kThreads = 256;


__device__ __forceinline__ float warp_amax(float v) {
  for (int o = 16; o > 0; o >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
  }
  return v;
}


// Read 8 fp16 elements as a float4, accumulate absmax, and copy to smem.
__device__ __forceinline__ void load_chunk(
    half const* __restrict__ row_in,
    half* __restrict__ smem,
    int idx,
    float& my_amax) {
  float4 v = *reinterpret_cast<float4 const*>(row_in + idx);
  *reinterpret_cast<float4*>(smem + idx) = v;
  __half2 const* h2 = reinterpret_cast<__half2 const*>(&v);
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    float a = __half2float(__low2half(h2[j]));
    float b = __half2float(__high2half(h2[j]));
    my_amax = fmaxf(my_amax, fmaxf(fabsf(a), fabsf(b)));
  }
}


__launch_bounds__(kThreads, 4)
__global__ void fused_sym_quant_pack_kernel(
    half const* __restrict__ x,         // [M, K] fp16
    uint8_t* __restrict__ x_packed,     // [M, K/2] uint8
    half* __restrict__ scales_out,      // [M] fp16 (caller views as [M, 1])
    int M, int K, float clip_ratio) {

  int m = blockIdx.x;
  if (m >= M) return;
  int tid = threadIdx.x;
  int warp_id = tid / 32;
  int lane = tid % 32;
  constexpr int kWarpsPerCta = kThreads / 32;

  half const* row_in = x + static_cast<size_t>(m) * K;
  uint8_t* row_out = x_packed + static_cast<size_t>(m) * (K / 2);

  extern __shared__ half smem_x[];

  // ── Pass 1: load x to smem, accumulate absmax ──
  // Each thread reads 8 fp16 = 16 bytes per step (LDG.128).
  float my_amax = 0.0f;
  for (int idx = tid * 8; idx < K; idx += kThreads * 8) {
    load_chunk(row_in, smem_x, idx, my_amax);
  }

  my_amax = warp_amax(my_amax);

  __shared__ float s_warp_amax[kWarpsPerCta];
  if (lane == 0) s_warp_amax[warp_id] = my_amax;
  __syncthreads();

  __shared__ float s_token_amax;
  __shared__ float s_inv_scale;
  if (warp_id == 0) {
    float t = (lane < kWarpsPerCta) ? s_warp_amax[lane] : 0.0f;
    t = warp_amax(t);
    if (lane == 0) {
      // Match QuaRot: scale = (absmax / 7) * clip_ratio.
      // Cast through fp16 for a faithful reproduction (the original Quantizer
      // does ``.to(torch.float16) * clip_ratio``, so the clip multiply is
      // done in fp16 on the post-cast value).
      half abs_h = __float2half_rn(t);
      half scale_h = __float2half_rn(__half2float(abs_h) / 7.0f);
      scale_h = __hmul(scale_h, __float2half_rn(clip_ratio));
      scales_out[m] = scale_h;
      // Reciprocal in fp32 for precision in the quantize step.
      float scale_f = __half2float(scale_h);
      s_token_amax = t;
      s_inv_scale = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;
    }
  }
  __syncthreads();

  float inv_scale = s_inv_scale;

  // ── Pass 2: read smem, quantize+pack into bytes ──
  // Each thread handles 2 contiguous elements per step → 1 byte / step.
  for (int idx = tid * 2; idx < K; idx += kThreads * 2) {
    float a = __half2float(smem_x[idx]);
    float b = __half2float(smem_x[idx + 1]);
    int qa = __float2int_rn(a * inv_scale);
    int qb = __float2int_rn(b * inv_scale);
    qa = max(kQMin, min(kQMax, qa));
    qb = max(kQMin, min(kQMax, qb));
    uint8_t byte = static_cast<uint8_t>((qa & 0x0F) | ((qb & 0x0F) << 4));
    row_out[idx >> 1] = byte;
  }
}


}  // namespace


// Host wrapper. Allocates outputs and dispatches the kernel.
//
// Returns (x_packed, scales_x) where:
//   x_packed [M, K/2] uint8  (INT4 packed, low nibble = even index)
//   scales_x [M, 1]   fp16   (per-token scale, = absmax/7 * clip_ratio)
std::vector<torch::Tensor> fused_sym_quant_pack(
    torch::Tensor const& x,
    double clip_ratio) {
  TORCH_CHECK(x.is_cuda(), "x must be CUDA");
  TORCH_CHECK(x.dim() == 2, "x must be 2D [M, K]");
  TORCH_CHECK(x.dtype() == torch::kFloat16,
              "x dtype must be float16, got ", x.dtype());

  int M = x.size(0);
  int K = x.size(1);
  TORCH_CHECK(K % 32 == 0, "K (", K, ") must be a multiple of 32");
  TORCH_CHECK(x.is_contiguous(), "x must be contiguous");

  // Allocate outputs.
  auto x_packed = torch::empty({M, K / 2},
      torch::dtype(torch::kUInt8).device(x.device()));
  auto scales = torch::empty({M, 1},
      torch::dtype(torch::kFloat16).device(x.device()));

  size_t smem_bytes = K * sizeof(half);
  // Need to opt in to smem >48KB.
  if (smem_bytes > 48 * 1024) {
    cudaFuncSetAttribute(
        fused_sym_quant_pack_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        100 * 1024);
  }

  at::cuda::OptionalCUDAGuard const guard(device_of(x));
  auto stream = at::cuda::getCurrentCUDAStream();

  dim3 grid(M);
  dim3 block(kThreads);
  fused_sym_quant_pack_kernel<<<grid, block, smem_bytes, stream>>>(
      reinterpret_cast<half const*>(x.data_ptr<at::Half>()),
      x_packed.data_ptr<uint8_t>(),
      reinterpret_cast<half*>(scales.data_ptr<at::Half>()),
      M, K, static_cast<float>(clip_ratio));

  return {x_packed, scales};
}
