/*
 * Fused TBS-int input quantization kernel.
 *
 * Replaces the PyTorch op chain in e2e/tbs/nn.py:TbsIntDownProj.forward —
 *
 *     fast_hadamard_transform(x.view(M, num_blocks, block_size))     [block-128 H]
 *  -> per-(token, block) absmax → [M, num_blocks]                    [block_amax]
 *  -> per-token amax → [M]                                           [token_max]
 *  -> ratio[m, g] = round(block_amax / token_max * R).clamp(0, R)    [int16]
 *  -> a_global[m] = token_max / 7 / R                                [fp32]
 *  -> x_int[m, g, k] = clamp(round(x_blk / (block_amax / 7)), -8, 7) [int8]
 *  -> pack_int4 → x_packed                                           [uint8]
 *
 * — into a single CUDA kernel.
 *
 * Kernel layout:
 *   grid  = (M,)               — 1 CTA per token
 *   block = 128 (4 warps)      — each warp handles num_blocks/4 blocks
 *
 * Per warp, per block (single-pass, no buffering):
 *   1. LDG.128 of 128 fp16 → 4 fp32 per lane (a0..a3)
 *   2. Walsh–Hadamard butterfly in registers (2 in-register + 5 __shfl_xor_sync stages)
 *   3. Warp-reduce abs-max → block_amax (broadcast within warp)
 *   4. Quantize: q_i = clamp(round(a_i / (block_amax / 7)), -8, 7) → int8
 *   5. Pack 4 nibbles → 2 bytes; STG.16 per lane (contiguous bytes 2*lane, 2*lane+1)
 *   6. Lane 0 writes block_amax to smem[g]
 *
 * After all blocks done (CTA sync):
 *   - First warp reduces smem → token_max
 *   - tid==0 writes a_global[m] = token_max / 7 / R
 *   - Threads cooperatively write ratio[m, :] = round(amax/token_max * R)
 *
 * Pack convention (matches e2e/quarot/functional/quantization.py:pack_i4 and
 * tests/test_w4a4_blockint_ref.py:pack_int4):
 *   byte k = (q[2k] & 0x0F) | (q[2k+1] << 4)
 *
 * Constraints:
 *   - block_size == 128 (hardcoded; matches BLOCK_SIZE in e2e/tbs/nn.py)
 *   - K must be multiple of block_size
 *   - num_blocks <= 256 (smem budget)
 *   - x dtype = float16
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>


namespace {

constexpr int kBlockSize = 128;       // Walsh-Hadamard block size
constexpr int kQMax      = 7;         // signed INT4 range = [-8, 7]
constexpr int kThreads   = 128;       // CTA size (4 warps)
constexpr int kWarpSize  = 32;
constexpr int kMaxBlocks = 256;       // smem budget

// 1 / sqrt(128); fold of the WH normalization.
__device__ __forceinline__ float inv_sqrt_block_size() {
  return 1.0f / 11.313708498984760f;
}


// Walsh–Hadamard butterfly for a 128-element block, distributed as
// 4 elements per lane × 32 lanes per warp.
//
// Lane `lane` holds positions [4*lane, 4*lane+1, 4*lane+2, 4*lane+3] of the
// block on entry. Stage s pairs each position k with k XOR 2^s and replaces
// each pair with (low + high, low - high) — the standard Sylvester WH form.
//
// Stages 0–1 are within-thread (XOR 1, XOR 2). Stages 2–6 are cross-thread
// via __shfl_xor_sync (shfl mask = element XOR mask >> 2).
__device__ __forceinline__ void wh128_inplace(
    float& a0, float& a1, float& a2, float& a3, int lane) {
  // ── Stage 0: XOR 1 → pairs (a0,a1), (a2,a3) ──
  float t = a0 + a1; a1 = a0 - a1; a0 = t;
  t       = a2 + a3; a3 = a2 - a3; a2 = t;

  // ── Stage 1: XOR 2 → pairs (a0,a2), (a1,a3) ──
  t = a0 + a2; a2 = a0 - a2; a0 = t;
  t = a1 + a3; a3 = a1 - a3; a1 = t;

  // ── Stages 2–6: cross-thread butterfly via __shfl_xor_sync ──
  // shfl mask = 1 << (s - 2)  for s = 2..6  →  1, 2, 4, 8, 16
  #pragma unroll
  for (int s = 0; s < 5; ++s) {
    unsigned int sm = 1u << s;
    bool low = (lane & sm) == 0;

    float p0 = __shfl_xor_sync(0xFFFFFFFFu, a0, sm);
    float p1 = __shfl_xor_sync(0xFFFFFFFFu, a1, sm);
    float p2 = __shfl_xor_sync(0xFFFFFFFFu, a2, sm);
    float p3 = __shfl_xor_sync(0xFFFFFFFFu, a3, sm);

    if (low) {
      a0 += p0; a1 += p1; a2 += p2; a3 += p3;
    } else {
      a0 = p0 - a0; a1 = p1 - a1; a2 = p2 - a2; a3 = p3 - a3;
    }
  }

  // Walsh-Hadamard normalization: divide by sqrt(N).
  float s = inv_sqrt_block_size();
  a0 *= s; a1 *= s; a2 *= s; a3 *= s;
}


// Warp-level absmax reduce. Returns the same value to all lanes.
__device__ __forceinline__ float warp_amax(float v) {
  for (int o = 16; o > 0; o >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
  }
  return v;
}


// Quantize one fp value to a 4-bit signed nibble in [-8, 7] (two's-complement
// stored in low 4 bits of returned byte).
__device__ __forceinline__ uint8_t quant_nibble(float v, float inv_scale) {
  int q = __float2int_rn(v * inv_scale);
  q = max(-8, min(7, q));
  return static_cast<uint8_t>(q & 0x0F);
}


__launch_bounds__(kThreads, 4)
__global__ void tbs_int_quant_kernel(
    __half const* __restrict__ x,      // [M, K]
    uint8_t* __restrict__ x_packed,    // [M, K/2]
    int16_t* __restrict__ ratio,       // [M, num_blocks]
    float*   __restrict__ a_global,    // [M]
    int M, int K, int num_blocks, int ratio_max) {

  int m = blockIdx.x;
  if (m >= M) return;

  int tid     = threadIdx.x;
  int warp_id = tid / kWarpSize;        // 0..3
  int lane    = tid % kWarpSize;        // 0..31

  __half  const* row_in  = x          + static_cast<size_t>(m) * K;
  uint8_t*       row_out = x_packed   + static_cast<size_t>(m) * (K / 2);
  int16_t*       row_rat = ratio      + static_cast<size_t>(m) * num_blocks;

  __shared__ float smem_amax[kMaxBlocks];
  __shared__ float s_token_max;

  // ── Stage A: per-block H + amax + quantize + pack (1 warp per block,
  //   cycling through num_blocks blocks) ──
  for (int g = warp_id; g < num_blocks; g += 4) {
    // Load 128 fp16 elements via 2× LDG.64 per lane (one half2 = 4 bytes).
    // Lane `lane` reads positions [4*lane, 4*lane+1, 4*lane+2, 4*lane+3].
    __half2 const* h2_ptr = reinterpret_cast<__half2 const*>(
        row_in + g * kBlockSize);
    __half2 v01 = h2_ptr[2 * lane];           // (a0, a1) as fp16
    __half2 v23 = h2_ptr[2 * lane + 1];       // (a2, a3) as fp16

    float a0 = __half2float(__low2half(v01));
    float a1 = __half2float(__high2half(v01));
    float a2 = __half2float(__low2half(v23));
    float a3 = __half2float(__high2half(v23));

    // Block Walsh-Hadamard.
    wh128_inplace(a0, a1, a2, a3, lane);

    // Per-block absmax over all 128 lanes×elements via warp reduce.
    float my_amax = fmaxf(fmaxf(fabsf(a0), fabsf(a1)),
                          fmaxf(fabsf(a2), fabsf(a3)));
    float blk_amax = fmaxf(warp_amax(my_amax), 1e-9f);

    // Quantize against scale = blk_amax / 7  →  inv_scale = 7 / blk_amax.
    float inv_scale = static_cast<float>(kQMax) / blk_amax;
    uint8_t q0 = quant_nibble(a0, inv_scale);
    uint8_t q1 = quant_nibble(a1, inv_scale);
    uint8_t q2 = quant_nibble(a2, inv_scale);
    uint8_t q3 = quant_nibble(a3, inv_scale);

    // Pack: byte `2*lane`     = (q0) | (q1 << 4)
    //       byte `2*lane + 1` = (q2) | (q3 << 4)
    uint8_t byte_lo = q0 | (q1 << 4);
    uint8_t byte_hi = q2 | (q3 << 4);
    uint16_t two_bytes = (uint16_t)byte_lo | ((uint16_t)byte_hi << 8);
    *reinterpret_cast<uint16_t*>(row_out + g * (kBlockSize / 2) + 2 * lane)
        = two_bytes;

    // Lane 0 writes block_amax to smem.
    if (lane == 0) {
      smem_amax[g] = blk_amax;
    }
  }
  __syncthreads();

  // ── Stage B: token_max via first warp + a_global write ──
  if (warp_id == 0) {
    float t_max = 1e-9f;
    for (int g = lane; g < num_blocks; g += kWarpSize) {
      t_max = fmaxf(t_max, smem_amax[g]);
    }
    t_max = warp_amax(t_max);
    if (lane == 0) {
      s_token_max = t_max;
      a_global[m] = t_max / static_cast<float>(kQMax)
                          / static_cast<float>(ratio_max);
    }
  }
  __syncthreads();

  // ── Stage C: ratio[m, g] = round(block_amax / token_max * R).clamp(0, R) ──
  float t_max = s_token_max;
  float R     = static_cast<float>(ratio_max);
  for (int g = tid; g < num_blocks; g += kThreads) {
    float r = roundf(smem_amax[g] / t_max * R);
    r = fminf(fmaxf(r, 0.0f), R);
    row_rat[g] = static_cast<int16_t>(r);
  }
}

}  // namespace


// Host wrapper. Returns nothing — fills the three pre-allocated output
// tensors in place.
void tbs_int_quant_pack_host(
    torch::Tensor const& x,         // [M, K] fp16
    torch::Tensor& x_packed,        // [M, K/2] uint8
    torch::Tensor& ratio,           // [M, num_blocks] int16
    torch::Tensor& a_global,        // [M] fp32
    int ratio_max) {
  TORCH_CHECK(x.is_cuda(), "x must be CUDA");
  TORCH_CHECK(x.dim() == 2, "x must be 2D [M, K]");
  TORCH_CHECK(x.dtype() == torch::kFloat16,
              "x dtype must be float16, got ", x.dtype());

  int M = x.size(0);
  int K = x.size(1);
  TORCH_CHECK(K % kBlockSize == 0,
              "K (", K, ") must be a multiple of block_size (", kBlockSize, ")");
  int num_blocks = K / kBlockSize;
  TORCH_CHECK(num_blocks <= kMaxBlocks,
              "num_blocks (", num_blocks, ") exceeds kMaxBlocks (", kMaxBlocks, ")");

  TORCH_CHECK(x_packed.dtype() == torch::kUInt8 && x_packed.dim() == 2);
  TORCH_CHECK(x_packed.size(0) == M && x_packed.size(1) == K / 2);
  TORCH_CHECK(x_packed.is_contiguous());

  TORCH_CHECK(ratio.dtype() == torch::kInt16 && ratio.dim() == 2);
  TORCH_CHECK(ratio.size(0) == M && ratio.size(1) == num_blocks);
  TORCH_CHECK(ratio.is_contiguous());

  TORCH_CHECK(a_global.dtype() == torch::kFloat32 && a_global.dim() == 1);
  TORCH_CHECK(a_global.size(0) == M);
  TORCH_CHECK(a_global.is_contiguous());

  TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
  TORCH_CHECK(x.stride(0) % 16 == 0,
              "x row stride must be 16-byte aligned (LDG.128 requirement)");

  TORCH_CHECK(ratio_max > 0 && ratio_max <= 32767,
              "ratio_max must fit in int16 positive range, got ", ratio_max);

  at::cuda::OptionalCUDAGuard const guard(device_of(x));
  auto stream = at::cuda::getCurrentCUDAStream();

  dim3 grid(M);
  dim3 block(kThreads);
  tbs_int_quant_kernel<<<grid, block, 0, stream>>>(
      reinterpret_cast<__half const*>(x.data_ptr<at::Half>()),
      x_packed.data_ptr<uint8_t>(),
      ratio.data_ptr<int16_t>(),
      a_global.data_ptr<float>(),
      M, K, num_blocks, ratio_max);
}
