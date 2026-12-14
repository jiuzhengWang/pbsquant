/*
 * Decode (GeMV) kernel for W4A4 with per-(token, block) INT16 ratio.
 *
 * Targets the M <= 4 path (autoregressive decode). Uses one CUDA-core warp
 * pipeline per CTA — no tensor cores, no CUTLASS.
 *
 * Layout (matches scaled_mm_entry.cu):
 *   A: [M, K/2]                uint8, INT4 packed (low nibble = even index)
 *   B: [N, K/2]                uint8, INT4 packed
 *   ratio_2d: [M, K/block_size] int16
 *   a_scales: [M] or [1]       float32 (per-token amplifier)
 *   b_scales: [N] or [1]       float32 (per-channel weight scale)
 *   out: [M, N]                float16
 *   bias: [N] or null          float16
 *
 * Math (matches test_w4a4_blockint_ref.py):
 *   acc[m, n] = sum_g  ratio[m, g] * (sum_{k in block g} A[m,k] * B[n,k])
 *   out[m, n] = a_scales[m] * b_scales[n] * float(acc[m, n]) + bias[n]
 *
 * Strategy:
 *   - 32 INT4 / thread / step (= 16-byte LDG.128) for A and B
 *   - Sign-extend INT4 → INT8 via lop3 + prmt, then __dp4a (CUDA cores)
 *   - Per-CTA shared-memory cache of ratio_2d[CtaM, num_blocks]
 *     (decoder's M is tiny, so the entire ratio slab fits in <2 KB)
 *   - Warp reduction across the K-axis, smem reduction across warps
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>

namespace {

// Max num_blocks supported (K <= 32768 with bs=128 covers all practical decode).
constexpr int kMaxBlocks = 256;

// 8 packed INT4 nibbles (4 bytes) -> 8 sign-extended INT8 in two uint32.
//
//   in   = | b3.hi b3.lo | b2.hi b2.lo | b1.hi b1.lo | b0.hi b0.lo |
//   out_lo bytes (LE) = [b0.lo, b0.hi, b1.lo, b1.hi]
//   out_hi bytes (LE) = [b2.lo, b2.hi, b3.lo, b3.hi]
//
// where each nibble has been sign-extended via the (n^8)-8 trick so that
// 0..7 stays as 0..7 and 8..15 maps to -8..-1 (signed INT4 semantics).
__device__ __forceinline__ void int4x8_to_int8x8(uint32_t in,
                                                  uint32_t& out_lo,
                                                  uint32_t& out_hi) {
  uint32_t lo_n = in & 0x0F0F0F0F;            // low nibble of each byte
  uint32_t hi_n = (in >> 4) & 0x0F0F0F0F;     // high nibble of each byte

  constexpr uint32_t mask = 0x08080808;
  // Per-byte (n ^ 8) - 8.  __vsub4 wraps modulo per byte (no inter-byte carry).
  uint32_t lo_e = __vsub4(lo_n ^ mask, mask);
  uint32_t hi_e = __vsub4(hi_n ^ mask, mask);

  // Interleave low/high nibbles back into K-position order using prmt.
  //   selectors 0..3 source from src1 (lo_e), 4..7 source from src2 (hi_e)
  //   nibble selector 0x5140 -> bytes (lo_e[0], hi_e[0], lo_e[1], hi_e[1])
  //   nibble selector 0x7362 -> bytes (lo_e[2], hi_e[2], lo_e[3], hi_e[3])
  asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(out_lo) : "r"(lo_e), "r"(hi_e));
  asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(out_hi) : "r"(lo_e), "r"(hi_e));
}

// ---------------------------------------------------------------------------
// Decode kernel
// ---------------------------------------------------------------------------
template <int CtaM, int CtaN, int Threads>
__global__ __launch_bounds__(Threads, 2)
void w4a4_decode_kernel(
    uint8_t const* __restrict__ A_packed,    // [M, K/2]
    uint8_t const* __restrict__ B_packed,    // [N, K/2]
    int16_t const* __restrict__ ratio_2d,    // [M, num_blocks]
    float const* __restrict__ a_scales,      // [M] or [1]
    float const* __restrict__ b_scales,      // [N] or [1]
    __half const* __restrict__ bias,         // [N] or null
    __half* __restrict__ output,             // [M, N]
    int M, int N, int K,                      // K in INT4 elements
    int num_blocks, int block_size,
    int a_scales_stride,                      // 1 = per-token, 0 = scalar
    int b_scales_stride                       // 1 = per-channel, 0 = scalar
) {
  // ── Per-thread / per-CTA constants ──
  constexpr int kInt4PerStep = 32;            // 32 INT4 = 16 bytes per LDG.128
  constexpr int kCtaInt4 = kInt4PerStep * Threads;  // INT4/CTA/outer-iter
  constexpr int kWarpSize = 32;
  constexpr int kWarpNum = Threads / kWarpSize;

  int tile_m = blockIdx.x * CtaM;
  int tile_n = blockIdx.y * CtaN;
  int tid = threadIdx.x;

  int K_bytes = K / 2;                        // bytes per row

  A_packed += tile_m * K_bytes;
  B_packed += tile_n * K_bytes;
  output += tile_m * N + tile_n;

  // ── Cooperative load of ratio slab into shared memory ──
  __shared__ int16_t s_ratios[CtaM * kMaxBlocks];
  int slab = CtaM * num_blocks;
  for (int i = tid; i < slab; i += Threads) {
    int m_local = i / num_blocks;
    int g = i - m_local * num_blocks;
    s_ratios[i] = ratio_2d[(tile_m + m_local) * num_blocks + g];
  }
  __syncthreads();

  // ── Output accumulator (int32, persists across the K loop) ──
  int acc[CtaM * CtaN];
#pragma unroll
  for (int i = 0; i < CtaM * CtaN; ++i) acc[i] = 0;

  // ── Main K loop (each thread strides by Threads * 32 INT4) ──
  for (int idx_k = tid * kInt4PerStep; idx_k < K; idx_k += kCtaInt4) {
    int idx_byte = idx_k >> 1;                // 16-byte aligned (since 32 INT4 = 16B)

    // 16-byte vector loads — int4 ensures LDG.128.
    int4 a_v[CtaM];
    int4 b_v[CtaN];
#pragma unroll
    for (int i = 0; i < CtaM; ++i) {
      a_v[i] = *reinterpret_cast<int4 const*>(A_packed + i * K_bytes + idx_byte);
    }
#pragma unroll
    for (int j = 0; j < CtaN; ++j) {
      b_v[j] = *reinterpret_cast<int4 const*>(B_packed + j * K_bytes + idx_byte);
    }

    // Per-(m, n) chunk dot accumulator: 32-INT4 dot product result.
    int chunk_dot[CtaM * CtaN];
#pragma unroll
    for (int t = 0; t < CtaM * CtaN; ++t) chunk_dot[t] = 0;

    // Sweep the four uint32 limbs of the 16-byte vector. Each limb = 8 INT4
    // elements per row. For each limb we unpack to 2 uint32 (8 INT8) and run
    // a __dp4a pair, accumulating into chunk_dot.
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      uint32_t a_lo[CtaM], a_hi[CtaM];
#pragma unroll
      for (int i = 0; i < CtaM; ++i) {
        uint32_t a_in = reinterpret_cast<uint32_t const*>(&a_v[i])[p];
        int4x8_to_int8x8(a_in, a_lo[i], a_hi[i]);
      }
#pragma unroll
      for (int j = 0; j < CtaN; ++j) {
        uint32_t b_in = reinterpret_cast<uint32_t const*>(&b_v[j])[p];
        uint32_t b_lo, b_hi;
        int4x8_to_int8x8(b_in, b_lo, b_hi);
#pragma unroll
        for (int i = 0; i < CtaM; ++i) {
          int& cd = chunk_dot[i * CtaN + j];
          cd = __dp4a(static_cast<int>(a_lo[i]), static_cast<int>(b_lo), cd);
          cd = __dp4a(static_cast<int>(a_hi[i]), static_cast<int>(b_hi), cd);
        }
      }
    }

    // Multiply by per-(m, block) ratio and accumulate into acc.
    int g = idx_k / block_size;
#pragma unroll
    for (int i = 0; i < CtaM; ++i) {
      int r = static_cast<int>(s_ratios[i * num_blocks + g]);
#pragma unroll
      for (int j = 0; j < CtaN; ++j) {
        acc[i * CtaN + j] += r * chunk_dot[i * CtaN + j];
      }
    }
  }

  // ── Warp reduction along K (within a warp) ──
  __shared__ int s_warp[CtaM * CtaN * kWarpNum];
  int warp_id = tid / kWarpSize;
  int lane_id = tid % kWarpSize;
#pragma unroll
  for (int i = 0; i < CtaM; ++i) {
#pragma unroll
    for (int j = 0; j < CtaN; ++j) {
      int v = acc[i * CtaN + j];
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
      if (lane_id == 0) {
        s_warp[warp_id * CtaM * CtaN + i * CtaN + j] = v;
      }
    }
  }
  __syncthreads();

  // ── Cross-warp reduction + dequant + write ──
  for (int ii = tid; ii < CtaM * CtaN; ii += Threads) {
    int mid = ii / CtaN;
    int nid = ii - mid * CtaN;

    int v = 0;
#pragma unroll
    for (int w = 0; w < kWarpNum; ++w) {
      v += s_warp[w * CtaM * CtaN + ii];
    }

    float a_s = a_scales[(tile_m + mid) * a_scales_stride];
    float b_s = b_scales[(tile_n + nid) * b_scales_stride];
    float out_f = static_cast<float>(v) * a_s * b_s;
    if (bias != nullptr) {
      out_f += __half2float(bias[tile_n + nid]);
    }
    output[mid * N + nid] = __float2half_rn(out_f);
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Host wrapper (original, M=1~8, CtaN=4, Threads=128)
// ---------------------------------------------------------------------------
void cutlass_scaled_mv_blockint(
    torch::Tensor& c, torch::Tensor const& a,
    torch::Tensor const& b,
    torch::Tensor const& int_ratios,
    int block_size,
    torch::Tensor const& a_scales,
    torch::Tensor const& b_scales,
    c10::optional<torch::Tensor> const& bias) {
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && c.dim() == 2);
  TORCH_CHECK(a.dtype() == torch::kUInt8,
              "decode kernel: A must be uint8 (INT4 packed), got ", a.dtype());
  TORCH_CHECK(b.dtype() == torch::kUInt8,
              "decode kernel: B must be uint8 (INT4 packed), got ", b.dtype());
  TORCH_CHECK(c.dtype() == torch::kFloat16,
              "decode kernel: output must be float16, got ", c.dtype());

  int M = a.size(0);
  int K = a.size(1) * 2;          // INT4 element count
  int N = b.size(0);

  TORCH_CHECK(M >= 1 && M <= 8,
              "decode kernel: M must be in [1, 8], got ", M);
  TORCH_CHECK(b.size(1) * 2 == K, "K mismatch between A and B");
  TORCH_CHECK(c.size(0) == M && c.size(1) == N, "out shape mismatch");
  TORCH_CHECK(K % block_size == 0,
              "K (", K, ") must be divisible by block_size (", block_size, ")");
  TORCH_CHECK(block_size % 32 == 0,
              "block_size must be a multiple of 32 (got ", block_size, ")");
  int num_blocks = K / block_size;
  TORCH_CHECK(num_blocks <= 256, "decode kernel: num_blocks (", num_blocks,
              ") exceeds compile-time max 256");

  TORCH_CHECK(int_ratios.dtype() == torch::kInt16,
              "int_ratios must be int16, got ", int_ratios.dtype());
  TORCH_CHECK(int_ratios.is_contiguous());
  TORCH_CHECK(int_ratios.dim() == 2 && int_ratios.size(0) == M &&
                  int_ratios.size(1) == num_blocks,
              "int_ratios must be 2D [M=", M, ", K/bs=", num_blocks,
              "], got dim=", int_ratios.dim(), ", shape=[",
              int_ratios.dim() >= 1 ? int_ratios.size(0) : -1, ", ",
              int_ratios.dim() >= 2 ? int_ratios.size(1) : -1, "]");

  TORCH_CHECK(a_scales.dtype() == torch::kFloat32 &&
              b_scales.dtype() == torch::kFloat32);
  TORCH_CHECK(a_scales.is_contiguous() && b_scales.is_contiguous());
  TORCH_CHECK(a_scales.numel() == 1 || a_scales.numel() == M);
  TORCH_CHECK(b_scales.numel() == 1 || b_scales.numel() == N);

  TORCH_CHECK(a.stride(1) == 1 && b.stride(1) == 1 && c.stride(1) == 1,
              "decode kernel expects row-major A, B, C");

  // 16-byte alignment for the vector loads we emit.
  TORCH_CHECK(reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(b.data_ptr()) % 16 == 0);
  TORCH_CHECK(a.stride(0) % 16 == 0 && b.stride(0) % 16 == 0,
              "row strides of A/B must be 16-byte aligned (INT4 K-axis must "
              "give bytes/row a multiple of 16)");

  __half const* bias_ptr = nullptr;
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->dtype() == torch::kFloat16);
    TORCH_CHECK(bias->numel() == N && bias->is_contiguous() &&
                bias->dim() == 1);
    bias_ptr = reinterpret_cast<__half const*>(bias->data_ptr<at::Half>());
  }

  int a_stride = (a_scales.numel() == 1) ? 0 : 1;
  int b_stride = (b_scales.numel() == 1) ? 0 : 1;

  at::cuda::OptionalCUDAGuard const device_guard(device_of(a));
  auto stream = at::cuda::getCurrentCUDAStream();

  auto* A_ptr = a.data_ptr<uint8_t>();
  auto* B_ptr = b.data_ptr<uint8_t>();
  auto* C_ptr = reinterpret_cast<__half*>(c.data_ptr<at::Half>());
  auto* R_ptr = int_ratios.data_ptr<int16_t>();
  auto* AS_ptr = a_scales.data_ptr<float>();
  auto* BS_ptr = b_scales.data_ptr<float>();

  constexpr int kThreads = 128;

#define LAUNCH(MTarget, CtaN)                                                  \
  do {                                                                          \
    TORCH_CHECK(N % (CtaN) == 0, "decode: N (", N, ") must divide CtaN (",     \
                CtaN, ")");                                                    \
    dim3 grid(M / (MTarget), N / (CtaN));                                      \
    dim3 block(kThreads);                                                      \
    w4a4_decode_kernel<MTarget, CtaN, kThreads><<<grid, block, 0, stream>>>(   \
        A_ptr, B_ptr, R_ptr, AS_ptr, BS_ptr, bias_ptr, C_ptr, M, N, K,         \
        num_blocks, block_size, a_stride, b_stride);                           \
    return;                                                                    \
  } while (0)

  // CtaN=4 amortizes A loads + ratio-slab fetch over more outputs while
  // keeping enough CTAs (N/4 = 896 for N=3584) to fill an A800.
  if (M == 1) LAUNCH(1, 4);
  if (M == 2) LAUNCH(2, 4);
  if (M == 3) LAUNCH(3, 4);
  if (M == 4) LAUNCH(4, 4);
  if (M == 5) LAUNCH(5, 4);
  if (M == 6) LAUNCH(6, 4);
  if (M == 7) LAUNCH(7, 4);
  if (M == 8) LAUNCH(8, 4);
#undef LAUNCH

  TORCH_CHECK(false, "decode kernel: unsupported M=", M);
}

// ---------------------------------------------------------------------------
// Fast host wrapper (M=1~16, CtaN=8, Threads=256)
// ---------------------------------------------------------------------------
void cutlass_scaled_mv_blockint_fast(
    torch::Tensor& c, torch::Tensor const& a,
    torch::Tensor const& b,
    torch::Tensor const& int_ratios,
    int block_size,
    torch::Tensor const& a_scales,
    torch::Tensor const& b_scales,
    c10::optional<torch::Tensor> const& bias) {
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && c.dim() == 2);
  TORCH_CHECK(a.dtype() == torch::kUInt8,
              "decode kernel: A must be uint8 (INT4 packed), got ", a.dtype());
  TORCH_CHECK(b.dtype() == torch::kUInt8,
              "decode kernel: B must be uint8 (INT4 packed), got ", b.dtype());
  TORCH_CHECK(c.dtype() == torch::kFloat16,
              "decode kernel: output must be float16, got ", c.dtype());

  int M = a.size(0);
  int K = a.size(1) * 2;          // INT4 element count
  int N = b.size(0);

  TORCH_CHECK(M >= 1 && M <= 16,
              "decode kernel fast: M must be in [1, 16], got ", M);
  TORCH_CHECK(b.size(1) * 2 == K, "K mismatch between A and B");
  TORCH_CHECK(c.size(0) == M && c.size(1) == N, "out shape mismatch");
  TORCH_CHECK(K % block_size == 0,
              "K (", K, ") must be divisible by block_size (", block_size, ")");
  TORCH_CHECK(block_size % 32 == 0,
              "block_size must be a multiple of 32 (got ", block_size, ")");
  int num_blocks = K / block_size;
  TORCH_CHECK(num_blocks <= 256, "decode kernel: num_blocks (", num_blocks,
              ") exceeds compile-time max 256");

  TORCH_CHECK(int_ratios.dtype() == torch::kInt16,
              "int_ratios must be int16, got ", int_ratios.dtype());
  TORCH_CHECK(int_ratios.is_contiguous());
  TORCH_CHECK(int_ratios.dim() == 2 && int_ratios.size(0) == M &&
                  int_ratios.size(1) == num_blocks,
              "int_ratios must be 2D [M=", M, ", K/bs=", num_blocks,
              "], got dim=", int_ratios.dim(), ", shape=[",
              int_ratios.dim() >= 1 ? int_ratios.size(0) : -1, ", ",
              int_ratios.dim() >= 2 ? int_ratios.size(1) : -1, "]");

  TORCH_CHECK(a_scales.dtype() == torch::kFloat32 &&
              b_scales.dtype() == torch::kFloat32);
  TORCH_CHECK(a_scales.is_contiguous() && b_scales.is_contiguous());
  TORCH_CHECK(a_scales.numel() == 1 || a_scales.numel() == M);
  TORCH_CHECK(b_scales.numel() == 1 || b_scales.numel() == N);

  TORCH_CHECK(a.stride(1) == 1 && b.stride(1) == 1 && c.stride(1) == 1,
              "decode kernel expects row-major A, B, C");

  // 16-byte alignment for the vector loads we emit.
  TORCH_CHECK(reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(b.data_ptr()) % 16 == 0);
  TORCH_CHECK(a.stride(0) % 16 == 0 && b.stride(0) % 16 == 0,
              "row strides of A/B must be 16-byte aligned (INT4 K-axis must "
              "give bytes/row a multiple of 16)");

  __half const* bias_ptr = nullptr;
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->dtype() == torch::kFloat16);
    TORCH_CHECK(bias->numel() == N && bias->is_contiguous() &&
                bias->dim() == 1);
    bias_ptr = reinterpret_cast<__half const*>(bias->data_ptr<at::Half>());
  }

  int a_stride = (a_scales.numel() == 1) ? 0 : 1;
  int b_stride = (b_scales.numel() == 1) ? 0 : 1;

  at::cuda::OptionalCUDAGuard const device_guard(device_of(a));
  auto stream = at::cuda::getCurrentCUDAStream();

  auto* A_ptr = a.data_ptr<uint8_t>();
  auto* B_ptr = b.data_ptr<uint8_t>();
  auto* C_ptr = reinterpret_cast<__half*>(c.data_ptr<at::Half>());
  auto* R_ptr = int_ratios.data_ptr<int16_t>();
  auto* AS_ptr = a_scales.data_ptr<float>();
  auto* BS_ptr = b_scales.data_ptr<float>();

  constexpr int kThreads = 128;

#define LAUNCH(MTarget, CtaN)                                                  \
  do {                                                                          \
    TORCH_CHECK(N % (CtaN) == 0, "decode: N (", N, ") must divide CtaN (",     \
                CtaN, ")");                                                    \
    dim3 grid(M / (MTarget), N / (CtaN));                                      \
    dim3 block(kThreads);                                                      \
    w4a4_decode_kernel<MTarget, CtaN, kThreads><<<grid, block, 0, stream>>>(   \
        A_ptr, B_ptr, R_ptr, AS_ptr, BS_ptr, bias_ptr, C_ptr, M, N, K,         \
        num_blocks, block_size, a_stride, b_stride);                           \
    return;                                                                    \
  } while (0)

  // Keep CtaN=4, Threads=128 (same as original mv) — larger M is handled by
  // more CTAs on the M-dim, not by fatter CTAs on the N-dim.
  if (M == 1) LAUNCH(1, 4);
  if (M == 2) LAUNCH(2, 4);
  if (M == 3) LAUNCH(3, 4);
  if (M == 4) LAUNCH(4, 4);
  if (M == 5) LAUNCH(5, 4);
  if (M == 6) LAUNCH(6, 4);
  if (M == 7) LAUNCH(7, 4);
  if (M == 8) LAUNCH(8, 4);
  if (M == 9) LAUNCH(9, 4);
  if (M == 10) LAUNCH(10, 4);
  if (M == 11) LAUNCH(11, 4);
  if (M == 12) LAUNCH(12, 4);
  if (M == 13) LAUNCH(13, 4);
  if (M == 14) LAUNCH(14, 4);
  if (M == 15) LAUNCH(15, 4);
  if (M == 16) LAUNCH(16, 4);
#undef LAUNCH

  TORCH_CHECK(false, "decode kernel fast: unsupported M=", M);
}
