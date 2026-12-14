/*
 * Hand-written INT4 GeMV for the q/k/v/o/up/gate Linear4bit shapes (small K).
 *
 * Replaces the two-step path used by ``quarot.nn.Linear4bit``:
 *
 *     y_int32 = quarot._CUDA.matmul(a_packed, b_packed)        # CUTLASS GEMM
 *     y_fp16  = quarot._CUDA.sym_dequant(y_int32, a_s, b_s)    # epilogue kernel
 *
 * with a single fused kernel:
 *
 *     y_fp16 = a_scale[m] * b_scale[n] * Σ_k A_int[m,k] * B_int[n,k] + bias[n]
 *
 * where A_int / B_int are signed INT4 (two's-complement), packed two per byte.
 *
 * Why a separate kernel from ``tbsgemm_w4a4_blockint``:
 *
 *   * That kernel was tuned for ``K=14336`` (down_proj input), with
 *     ``CtaN=4`` and ``Threads=128`` — i.e. each CTA does ~3-4 outer-K
 *     iterations and there are N/4 ≈ 1024 CTAs at N=4096. At smaller K
 *     (q/k/v/o/up/gate inputs all use ``K=4096``), each CTA only does ~1
 *     outer-K iteration and the 1024 CTAs each pay the full launch cost.
 *
 *   * It also carries the per-(token, block) INT16 ratio path which q/k/v/o/
 *     up/gate don't need (they use simple per-token + per-channel scales).
 *
 * Design: same dp4a + LDG.128 inner loop, but ``CtaN=16`` (4× wider) so
 * the A-row LDG is amortized over 4× more output channels and the total
 * CTA count drops from 1024 to 256 at N=4096.
 *
 * Layout:
 *   grid  = (M / CtaM, N / CtaN)
 *   block = 128 threads (4 warps)
 *   Each thread keeps an INT32 acc of shape [CtaM, CtaN] (16 entries for
 *   CtaM=1, CtaN=16). After the K loop, warp-reduce + cross-warp-reduce
 *   yields the final acc, then fp32 epilogue applies a/b scales.
 *
 * Constraints:
 *   - INT4 only (uint8 packed, low nibble = even index)
 *   - Output fp16
 *   - K must be multiple of (CtaN * 32 / threads_per_warp / 1) — practically
 *     a multiple of 32 INT4 (= 16 bytes) per thread which is automatic if
 *     K is a multiple of (32 * Threads) / CtaM = 4096 for the M=1 path.
 *     For K=4096 / N=anything, this path always fits.
 *   - M in [1, 8]
 *   - N must be a multiple of CtaN (16 by default; falls back to mv kernel
 *     in the existing tbsgemm_w4a4_blockint for arbitrary N)
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>


namespace {

// 8 packed INT4 nibbles (4 bytes) -> 8 sign-extended INT8 in two uint32.
// (Same trick as tbsgemm_w4a4_blockint/decode_kernel.cu.)
__device__ __forceinline__ void int4x8_to_int8x8(uint32_t in,
                                                  uint32_t& out_lo,
                                                  uint32_t& out_hi) {
  uint32_t lo_n = in & 0x0F0F0F0F;
  uint32_t hi_n = (in >> 4) & 0x0F0F0F0F;
  constexpr uint32_t mask = 0x08080808;
  uint32_t lo_e = __vsub4(lo_n ^ mask, mask);
  uint32_t hi_e = __vsub4(hi_n ^ mask, mask);
  asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(out_lo) : "r"(lo_e), "r"(hi_e));
  asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(out_hi) : "r"(lo_e), "r"(hi_e));
}


template <int CtaM, int CtaN, int Threads>
__launch_bounds__(Threads, 4)
__global__ void int4_per_token_gemv_kernel(
    uint8_t const* __restrict__ A,        // [M, K/2]
    uint8_t const* __restrict__ B,        // [N, K/2]
    __half const*   __restrict__ a_scale, // [M]   — per-token absmax/7 (fp16)
    __half const*   __restrict__ b_scale, // [N]   — per-channel weight scale (fp16)
    __half const*   __restrict__ bias,    // [N] or null
    __half*         __restrict__ out,     // [M, N]
    int M, int N, int K) {
  static_assert((CtaM * CtaN) <= 64,
                "Per-thread acc[CtaM*CtaN] register file too large");
  constexpr int kInt4PerStep = 32;          // 32 INT4 = 16 bytes per LDG.128
  constexpr int kCtaInt4 = kInt4PerStep * Threads;   // INT4 / CTA / outer iter
  constexpr int kWarpSize = 32;
  constexpr int kWarpNum = Threads / kWarpSize;

  int tile_m = blockIdx.x * CtaM;
  int tile_n = blockIdx.y * CtaN;
  int tid = threadIdx.x;
  if (tile_m >= M) return;

  int K_bytes = K / 2;
  A += tile_m * K_bytes;
  B += tile_n * K_bytes;
  out += tile_m * N + tile_n;

  // Per-thread INT32 accumulator [CtaM, CtaN].
  int acc[CtaM * CtaN];
#pragma unroll
  for (int i = 0; i < CtaM * CtaN; ++i) acc[i] = 0;

  // Main K loop. Each thread processes 32 INT4 / step / row.
  for (int idx_k = tid * kInt4PerStep; idx_k < K; idx_k += kCtaInt4) {
    int idx_byte = idx_k >> 1;

    // 16-byte vector loads.
    int4 a_v[CtaM];
    int4 b_v[CtaN];
#pragma unroll
    for (int i = 0; i < CtaM; ++i) {
      a_v[i] = *reinterpret_cast<int4 const*>(A + i * K_bytes + idx_byte);
    }
#pragma unroll
    for (int j = 0; j < CtaN; ++j) {
      b_v[j] = *reinterpret_cast<int4 const*>(B + j * K_bytes + idx_byte);
    }

    // 4 limbs (uint32) per int4 vector.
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
          int& cd = acc[i * CtaN + j];
          cd = __dp4a(static_cast<int>(a_lo[i]), static_cast<int>(b_lo), cd);
          cd = __dp4a(static_cast<int>(a_hi[i]), static_cast<int>(b_hi), cd);
        }
      }
    }
  }

  // Warp reduction along K.
  int warp_id = tid / kWarpSize;
  int lane_id = tid % kWarpSize;
  __shared__ int s_warp[CtaM * CtaN * kWarpNum];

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

  // Cross-warp reduce + fp32 epilogue + fp16 store.
  for (int ii = tid; ii < CtaM * CtaN; ii += Threads) {
    int mid = ii / CtaN;
    int nid = ii - mid * CtaN;
    int v = 0;
#pragma unroll
    for (int w = 0; w < kWarpNum; ++w) {
      v += s_warp[w * CtaM * CtaN + ii];
    }

    // a_scale [M] fp16, b_scale [N] fp16. Cast to fp32 for the multiply
    // (close to fp16 range, but the INT32 acc can be ~10^6, so fp32 helps
    // preserve trailing bits before the final fp16 round).
    float a_s = __half2float(a_scale[tile_m + mid]);
    float b_s = __half2float(b_scale[tile_n + nid]);
    float y = static_cast<float>(v) * a_s * b_s;
    if (bias != nullptr) {
      y += __half2float(bias[tile_n + nid]);
    }
    out[mid * N + nid] = __float2half_rn(y);
  }
}


}  // namespace


// Host wrapper. Writes ``out`` in place. Falls back to error if the shape
// constraints aren't met (caller must ensure M ≤ 8, N % 16 == 0).
void int4_per_token_gemv_host(
    torch::Tensor& out,           // [M, N] fp16, contiguous
    torch::Tensor const& a,       // [M, K/2] uint8 (INT4 packed)
    torch::Tensor const& b,       // [N, K/2] uint8
    torch::Tensor const& a_scale, // [M] or [M, 1] fp16
    torch::Tensor const& b_scale, // [N] or [N, 1] fp16
    c10::optional<torch::Tensor> const& bias) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda() && out.is_cuda());
  TORCH_CHECK(a.dtype() == torch::kUInt8, "a must be uint8 (INT4 packed)");
  TORCH_CHECK(b.dtype() == torch::kUInt8, "b must be uint8 (INT4 packed)");
  TORCH_CHECK(out.dtype() == torch::kFloat16, "out must be float16");
  TORCH_CHECK(a_scale.dtype() == torch::kFloat16, "a_scale must be float16");
  TORCH_CHECK(b_scale.dtype() == torch::kFloat16, "b_scale must be float16");

  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && out.dim() == 2);
  int M = a.size(0);
  int K = a.size(1) * 2;       // INT4 element count
  int N = b.size(0);
  TORCH_CHECK(b.size(1) * 2 == K, "K mismatch between A and B");
  TORCH_CHECK(out.size(0) == M && out.size(1) == N, "out shape mismatch");
  TORCH_CHECK(K % 32 == 0, "K must be a multiple of 32 (LDG.128 alignment)");

  TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && out.is_contiguous());
  TORCH_CHECK(a_scale.numel() == M, "a_scale must have M elements");
  TORCH_CHECK(b_scale.numel() == N, "b_scale must have N elements");
  TORCH_CHECK(a_scale.is_contiguous() && b_scale.is_contiguous());

  // 16-byte alignment for LDG.128 vectorized reads.
  TORCH_CHECK(reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(b.data_ptr()) % 16 == 0);
  TORCH_CHECK(a.stride(0) % 16 == 0 && b.stride(0) % 16 == 0,
              "row strides of A/B must be 16-byte aligned");

  __half const* bias_ptr = nullptr;
  if (bias.has_value() && bias->defined()) {
    TORCH_CHECK(bias->dtype() == torch::kFloat16);
    TORCH_CHECK(bias->numel() == N && bias->is_contiguous() && bias->dim() == 1);
    bias_ptr = reinterpret_cast<__half const*>(bias->data_ptr<at::Half>());
  }

  at::cuda::OptionalCUDAGuard const guard(device_of(a));
  auto stream = c10::cuda::getCurrentCUDAStream(a.device().index());

  auto* A_ptr = a.data_ptr<uint8_t>();
  auto* B_ptr = b.data_ptr<uint8_t>();
  auto* O_ptr = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  auto* AS_ptr = reinterpret_cast<__half const*>(a_scale.data_ptr<at::Half>());
  auto* BS_ptr = reinterpret_cast<__half const*>(b_scale.data_ptr<at::Half>());

  constexpr int kThreads = 128;

#define LAUNCH(MTarget, NTarget)                                                     \
  do {                                                                                \
    TORCH_CHECK(N % (NTarget) == 0, "N (", N, ") must be divisible by CtaN=",        \
                NTarget);                                                             \
    dim3 grid(M / (MTarget), N / (NTarget));                                          \
    dim3 block(kThreads);                                                             \
    int4_per_token_gemv_kernel<MTarget, NTarget, kThreads>                            \
        <<<grid, block, 0, stream.stream()>>>(                                        \
            A_ptr, B_ptr, AS_ptr, BS_ptr, bias_ptr, O_ptr, M, N, K);                  \
    return;                                                                           \
  } while (0)

  // For now: only handle M=1 with CtaN=16 (the common q/k/v/o/up/gate
  // decode case). Extend to other M as needed.
  if (M == 1) {
    if (N % 16 == 0) LAUNCH(1, 16);
    if (N % 8 == 0)  LAUNCH(1, 8);
    if (N % 4 == 0)  LAUNCH(1, 4);
  } else if (M == 2) {
    if (N % 16 == 0) LAUNCH(2, 16);
    if (N % 8 == 0)  LAUNCH(2, 8);
  } else if (M == 4) {
    if (N % 8 == 0)  LAUNCH(4, 8);
  } else if (M == 8) {
    if (N % 8 == 0)  LAUNCH(8, 8);
  }
#undef LAUNCH
  TORCH_CHECK(false, "int4_per_token_gemv: unsupported (M=", M, ", N=", N, ")");
}
