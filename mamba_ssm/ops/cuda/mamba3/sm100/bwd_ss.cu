// Mamba-3 MIMO varlen backward, Blackwell (sm_100 / sm_103): the state sweeps of the Split Sequence backward
// (Chen et al., "GPU Hierarchy Meets Structured Matrices", App. A.2: forward-scan template for the
// states, reverse-scan template for the state gradients). They replace the LOCAL kernel of bwd_tc.cu and the two
// HBM state scans: a work item is one (sequence, head); the CTA walks the sequence's 32-token sub-blocks with the
// running state in tensor memory (fp32) and writes the bf16 state of every sub-block for the FUSED kernel.
//   DIR_H (forward):  hs[b] = h entering b;  h <- exp(tot_b) h + khat_b^T (PsiV_b exp(l_end - l) f)
//   DIR_D (reverse):  ds[b] = D leaving b;   D <- exp(tot_b) D + qhat_b^T (dO_b exp(l))
// (the decay applied in the epilogue, the local term accumulated by UMMA M=128 (n) x N=64 (p) x K=128 rows).
// Lockstep 8-warp CTAs, two per SM (the other CTA covers a CTA's load / MMA waits; a third CTA, without the
// staging tile of the TMA state store, measured slower).
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

namespace {
constexpr int R = 4, N = 128, P = 64, NQ = 32, C = 32, ROWS = C * R;
constexpr int THREADS = 256;
constexpr int TILE = ROWS * 64;   // one 128-row x 64-col bf16 tile (128B rows, SW128)
constexpr int TILE_B = TILE * 2;  // 16 KB
constexpr int CP = C + 1, NQP = NQ + 1, PP = P + 8;  // padded strides (bank-conflict-free columns / ranks)
constexpr int MODE_LOCAL = 0, MODE_FUSED = 1, SIDE_Q = 0, SIDE_KV = 1;
// tensor memory columns
// G | dP (fp32; the masked bf16 G*W / dP*W are written back over their first 64 columns) | O1 | O2 | dq (dk)
constexpr int TM_A = 0, TM_B = 128, TM_O1 = 256, TM_O2 = 320, TM_D = 384;

struct Maps { CUtensorMap q, k, v, dy, z, ang, sth, std_; };

__device__ __forceinline__ int swz(int row, int col) {  // 128B swizzle, 64-element rows
  return row * 64 + ((((col >> 3) ^ (row & 7))) << 3) + (col & 7);
}
__device__ __forceinline__ unsigned smem_u32(const void* p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(void* mbar, unsigned count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(mbar)), "r"(count));
}
__device__ __forceinline__ void mbar_wait(void* mbar, unsigned parity) {
  unsigned done = 0;
  while (!done) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done) : "r"(smem_u32(mbar)), "r"(parity) : "memory");
  }
}
__device__ __forceinline__ void mbar_arrive_expect_tx(void* mbar, unsigned bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(smem_u32(mbar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void tc_fence_before() { asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory"); }
__device__ __forceinline__ void tc_fence_after() { asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory"); }
__device__ __forceinline__ uint64_t udesc(const void* p, uint32_t lbo, uint32_t sbo) {
  uint64_t d = (uint64_t)((smem_u32(p) & 0x3FFFFu) >> 4);
  d |= (uint64_t)((lbo >> 4) & 0x3FFFu) << 16;
  d |= (uint64_t)((sbo >> 4) & 0x3FFFu) << 32;
  d |= (uint64_t)1 << 46;
  d |= (uint64_t)2 << 61;
  return d;
}
__device__ __forceinline__ uint64_t kdesc(const void* p) { return udesc(p, 16, 1024); }      // K-major SW128
__device__ __forceinline__ uint64_t mdesc(const void* p) { return udesc(p, TILE_B, 1024); }  // MN-major SW128
__host__ __device__ constexpr uint32_t idesc(int M, int Nn, int a_mn, int b_mn) {
  return (1u << 4) | (1u << 7) | (1u << 10) | ((uint32_t)a_mn << 15) | ((uint32_t)b_mn << 16) |
         ((uint32_t)(Nn >> 3) << 17) | ((uint32_t)(M >> 4) << 24);
}
__device__ __forceinline__ void umma(uint32_t tmem_d, uint64_t a, uint64_t b, uint32_t id, uint32_t accum) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
               "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}\n"
               :: "r"(tmem_d), "l"(a), "l"(b), "r"(id), "r"(accum) : "memory");
}
__device__ __forceinline__ void umma_ts(uint32_t tmem_d, uint32_t tmem_a, uint64_t b, uint32_t id, uint32_t accum) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
               "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n}\n"
               :: "r"(tmem_d), "r"(tmem_a), "l"(b), "r"(id), "r"(accum) : "memory");
}
__device__ __forceinline__ void umma_commit(void* mbar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n" :: "r"(smem_u32(mbar)) : "memory");
}
__device__ __forceinline__ void tmem_ld32(uint32_t taddr, float* v) {
  uint32_t* r = reinterpret_cast<uint32_t*>(v);
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                 "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
                 "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
                 "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
               : "r"(taddr));
}
__device__ __forceinline__ void tmem_ld16(uint32_t taddr, float* v) {
  uint32_t* r = reinterpret_cast<uint32_t*>(v);
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                 "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
               : "r"(taddr));
}
__device__ __forceinline__ void tmem_st16(uint32_t taddr, const uint32_t* r) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};\n"
               :: "r"(taddr), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]),
                  "r"(r[8]), "r"(r[9]), "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]));
}
__device__ __forceinline__ void tmem_ld8(uint32_t taddr, float* v) {
  uint32_t* r = reinterpret_cast<uint32_t*>(v);
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]) : "r"(taddr));
}
__device__ __forceinline__ void tmem_st8(uint32_t taddr, const uint32_t* r) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};\n"
               :: "r"(taddr), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]));
}
template <int W> __device__ __forceinline__ void tmem_ldw(uint32_t taddr, float* v) {
  if constexpr (W == 32) tmem_ld32(taddr, v);
  else if constexpr (W == 16) tmem_ld16(taddr, v);
  else { static_assert(W == 8); tmem_ld8(taddr, v); }
}
__device__ __forceinline__ void tmem_wait_ld() { asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory"); }
template <int W> __device__ __forceinline__ void tmem_stw(uint32_t taddr, const uint32_t* r) {
  if constexpr (W == 16) tmem_st16(taddr, r);
  else { static_assert(W == 8); tmem_st8(taddr, r); }
}
__device__ __forceinline__ void tmem_wait_st() { asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}
union U8 { uint4 u; __nv_bfloat16 h[8]; __nv_bfloat162 h2[4]; };
__device__ __forceinline__ void tma2d(void* dst, const CUtensorMap* m, int c0, int c1, void* mbar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               :: "r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(m)), "r"(c0), "r"(c1), "r"(smem_u32(mbar)) : "memory");
}
__device__ __forceinline__ void tma_store2d(const CUtensorMap* m, int c0, int c1, const void* src) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
               :: "l"(reinterpret_cast<uint64_t>(m)), "r"(c0), "r"(c1), "r"(smem_u32(src)) : "memory");
}
__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_read() { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
__device__ __forceinline__ void bulk_wait() { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void tma3d(void* dst, const CUtensorMap* m, int c0, int c1, int c2, void* mbar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n"
               :: "r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(m)), "r"(c0), "r"(c1), "r"(c2), "r"(smem_u32(mbar)) : "memory");
}
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ void cp16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void cp4z(void* dst, const void* src, bool ok) {  // zero-fill when !ok
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(smem_u32(dst)), "l"(src), "r"(ok ? 4 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void red_add(float* p, float v) {
  asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(p), "f"(v) : "memory");
}
__device__ __forceinline__ float silu_f(float x) { return __fdividef(x, 1.f + __expf(-x)); }
// Reduce-scatter step over the lanes `lane ^ MASK`: v[0 .. NV/2) <- the pair sums of the half this lane keeps (the
// upper half v[NV/2 ..) if lane & MASK); half the shuffles of a full butterfly per step.
template <int NV, int MASK>
__device__ __forceinline__ void rs_step(float* v, int lane) {
  const bool up = lane & MASK;
#pragma unroll
  for (int i = 0; i < NV / 2; ++i) {
    const float send = up ? v[i] : v[i + NV / 2], keep = up ? v[i + NV / 2] : v[i];
    v[i] = keep + __shfl_xor_sync(0xffffffffu, send, MASK);
  }
}

constexpr int CTAS = 2;  // CTAs per SM (items in flight per SM)
constexpr int DIR_H = 0, DIR_D = 1;
struct __align__(1024) Smem {
  __nv_bfloat16 x[2 * TILE];   // K -> khat (H) | Q -> qhat (D)   [n half][row][64]   (A operand, MN-major)
  __nv_bfloat16 y[TILE];       // PsiV exp(l_end - l) f (H) | dO exp(l) (D)   [row][p]   (B operand, MN-major)
  __nv_bfloat16 st[TILE];      // bf16 state [n][p], staged for the TMA store
  __nv_bfloat16 v[C * P], dy[C * P], z[C * P];  // raw [tok][p] (SW128); H: v; D: dy, z
  alignas(128) float angr[C * NQ];              // raw phases [tok][j] (TMA), relative to the forward chunk
  alignas(16) float cs[C * NQP];
  alignas(16) float sn[C * NQP];
  alignas(16) __nv_bfloat16 xb[R * N];           // k (H) | q (D) bias of the item's head
  alignas(16) float c1[R * PP], c2[R * PP];      // H: mimo_v | D: mimo_o, mimo_z
  alignas(16) float ell[C], ff[C], ainb[NQ];
  unsigned long long tL, mm;
  uint32_t tmem_base;
};
struct SArgs {
  const __nv_bfloat16* xbias;          // [H, R, N] bf16 (k bias for H, q bias for D)
  const float *c1, *c2;                // [H, R, P]: mimo_v (H) | mimo_o, mimo_z (D)
  const float *ell, *ff, *tot;         // [H, S], [H, S], [NB, H]
  const int *sb_start, *sb_len, *sb_chunk;
  const float* ain;                    // [*, H, NQ]
  const int* items;                    // [nitems, 6]: first sub-block, sub-block count, head, entering-state row
                                       // (-1: zero), summary row (-1: none), write the per-sub-block states (0 / 1)
  const float* st_in;                  // [*, H, N, P] fp32 states entering the segments
  float* st_out;                       // [*, H, N, P] fp32 segment summaries (the state leaving, from zero)
  float* dec_out;                      // [*, H] the segment's log-decay (sequential sum of the sub-block totals)
  int nitems, S, H;
  unsigned long long* prof;
};

template <int DIR>
__global__ void __launch_bounds__(THREADS, CTAS) bwd_ss_kernel(const __grid_constant__ Maps maps, const SArgs a) {
  extern __shared__ unsigned char smem_raw[];
  Smem& S = *reinterpret_cast<Smem*>(smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023));
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, H = a.H;
  if (blockIdx.x >= a.nitems) return;
  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n" :: "r"(smem_u32(&S.tmem_base)), "n"(64));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::);
  }
  if (tid == 0) {
    mbar_init(&S.tL, 1); mbar_init(&S.mm, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  const uint32_t tmem = S.tmem_base;
  constexpr unsigned TXL = 2 * TILE_B + (DIR == DIR_H ? 1 : 2) * C * P * 2 + C * NQ * 4;
  // epilogue geometry: TMEM lanes 32 (warp % 4) = state rows n, 32-column half warp / 4 of the 64 p columns
  const int q4 = warp & 3, ch = warp >> 2, row = 32 * q4 + lane;
  const uint32_t tl = tmem + ((uint32_t)(32 * q4) << 16);
  // producer geometry (rotation units) as bwd_tc.cu: fixed rank / column piece per thread
  const int cr = tid & 3, rr = (tid >> 3) & 3, cA = 8 * cr, cB = 32 + 8 * cr;
  auto unit_row = [](int u) { return (u >> 5) * 8 + ((u >> 2) & 1) * 4 + ((u >> 3) & 3); };
  int g = 0;  // sub-block steps of this CTA (barrier parities)
  for (int item = blockIdx.x; item < a.nitems; item += gridDim.x) {
    const int* it6 = a.items + 6 * item;
    const int b0 = it6[0], nsb = it6[1], h = it6[2], in_row = it6[3], out_row = it6[4], wr = it6[5];
    if (in_row >= 0) {  // the entering state -> tensor memory (rows n = lanes, this thread's 32 p columns)
      if (g > 0) mbar_wait(&S.mm, (g - 1) & 1);  // the previous item's last product is done
      tc_fence_after();
      const float* src = a.st_in + ((long)in_row * H + h) * N * P + (long)row * P + 32 * ch;
      uint32_t r0[16], r1[16];
#pragma unroll
      for (int e = 0; e < 16; ++e) { r0[e] = __float_as_uint(src[e]); r1[e] = __float_as_uint(src[16 + e]); }
      tmem_st16(tl + 32 * ch, r0);
      tmem_st16(tl + 32 * ch + 16, r1);
      tmem_wait_st();
      tc_fence_before();
    }
    const bool has_in = in_row >= 0;
    float dsum = 0.f;  // the segment's log-decay, summed in walk order (deterministic)
    // the item's head constants (cp.async, waited with the first sub-block's scalars)
    for (int j = tid; j < R * N / 8; j += THREADS) cp16(&S.xb[8 * j], a.xbias + h * R * N + 8 * j);
    for (int j = tid; j < R * P / 4; j += THREADS) {
      const int jj = (j >> 4) * PP + 4 * (j & 15);
      cp16(&S.c1[jj], a.c1 + h * R * P + 4 * j);
      if (DIR == DIR_D) cp16(&S.c2[jj], a.c2 + h * R * P + 4 * j);
    }
    for (int i = 0; i < nsb; ++i, ++g) {
      const int b = DIR == DIR_H ? b0 + i : b0 + nsb - 1 - i;
      const int t0 = a.sb_start[b], nv = a.sb_len[b];
      // the previous sub-block's product is done: its operand tiles are free, the state is complete
      if (g > 0) mbar_wait(&S.mm, (g - 1) & 1);
      tc_fence_after();
      if (tid == 0) {
        if (wr) bulk_wait_read();  // the previous state store has read the staging tile
        mbar_arrive_expect_tx(&S.tL, TXL);
        tma2d(&S.x[0], DIR == DIR_H ? &maps.k : &maps.q, 0, t0 * R, &S.tL);
        tma2d(&S.x[TILE], DIR == DIR_H ? &maps.k : &maps.q, 64, t0 * R, &S.tL);
        if (DIR == DIR_H) {
          tma3d(S.v, &maps.v, 0, h, t0, &S.tL);
        } else {
          tma3d(S.dy, &maps.dy, 0, h, t0, &S.tL);
          tma3d(S.z, &maps.z, 0, h, t0, &S.tL);
        }
        tma3d(S.angr, &maps.ang, 0, h, t0, &S.tL);
      }
      if (tid < C) {
        const bool ok = tid < nv;
        cp4z(&S.ell[tid], a.ell + (ok ? (long)h * a.S + t0 + tid : 0), ok);
        if (DIR == DIR_H) cp4z(&S.ff[tid], a.ff + (ok ? (long)h * a.S + t0 + tid : 0), ok);
      } else if (tid < C + NQ / 4) {
        const int j = tid - C;
        cp16(&S.ainb[4 * j], a.ain + ((long)a.sb_chunk[b] * H + h) * NQ + 4 * j);
      }
      cp_commit();
      const float totv = a.tot[(long)b * H + h];
      dsum += totv;
      __syncthreads();  // the staging tile is free (bulk_wait_read above)
      {  // epilogue: state of this sub-block -> bf16 staging; then the decay through it (first sub-block: zero)
        float s32[32];
        const bool live = i > 0 || has_in;  // the state is in tensor memory (else: zero)
        if (live) {
          tmem_ld32(tl + 32 * ch, s32);
          tmem_wait_ld();
        } else {
#pragma unroll
          for (int e = 0; e < 32; ++e) s32[e] = 0.f;
        }
#pragma unroll
        for (int m = 0; m < 4; ++m)
          if (wr) *reinterpret_cast<uint4*>(&S.st[swz(row, 32 * ch + 8 * m)]) =
              make_uint4(pack_bf16(s32[8 * m], s32[8 * m + 1]), pack_bf16(s32[8 * m + 2], s32[8 * m + 3]),
                         pack_bf16(s32[8 * m + 4], s32[8 * m + 5]), pack_bf16(s32[8 * m + 6], s32[8 * m + 7]));
        if (live) {
          const float dec = __expf(totv);
          uint32_t r0[16], r1[16];
#pragma unroll
          for (int e = 0; e < 16; ++e) {
            r0[e] = __float_as_uint(s32[e] * dec);
            r1[e] = __float_as_uint(s32[16 + e] * dec);
          }
          tmem_st16(tl + 32 * ch, r0);
          tmem_st16(tl + 32 * ch + 16, r1);
          tmem_wait_st();
        }
      }
      fence_async();
      cp_wait_all();
      mbar_wait(&S.tL, g & 1);
      __syncthreads();  // scalars, constants, raw tiles visible
      // ---------------------------------------------------------------- cos / sin table
      for (int idx = tid; idx < C * NQ; idx += THREADS) {
        float th = S.angr[idx] + S.ainb[idx & (NQ - 1)];
        th = th - 6.283185307179586f * floorf(th * 0.15915494309189535f);
        float sv, cv;
        __sincosf(th, &sv, &cv);
        S.cs[(idx >> 5) * NQP + (idx & 31)] = cv;
        S.sn[(idx >> 5) * NQP + (idx & 31)] = sv;
      }
      __syncthreads();
      // ---------------------------------------------------------------- operands
      {  // xhat in place: bias (bf16), rotation of the (n, n + 64) pairs, n < 32; rows past the sequence zeroed
        U8 bx[4];
        bx[0].u = *reinterpret_cast<const uint4*>(&S.xb[rr * N + cA]);
        bx[1].u = *reinterpret_cast<const uint4*>(&S.xb[rr * N + cA + 64]);
        bx[2].u = *reinterpret_cast<const uint4*>(&S.xb[rr * N + cB]);
        bx[3].u = *reinterpret_cast<const uint4*>(&S.xb[rr * N + cB + 64]);
#pragma unroll 1
        for (int u = tid; u < ROWS * 4; u += THREADS) {
          const int r_ = unit_row(u), tk = r_ >> 2;
          const bool ok = tk < nv;
          const int oA = swz(r_, cA), oB = swz(r_, cB);
          U8 xv[4];
          xv[0].u = *reinterpret_cast<const uint4*>(&S.x[oA]);
          xv[1].u = *reinterpret_cast<const uint4*>(&S.x[TILE + oA]);
          xv[2].u = *reinterpret_cast<const uint4*>(&S.x[oB]);
          xv[3].u = *reinterpret_cast<const uint4*>(&S.x[TILE + oB]);
#pragma unroll
          for (int x = 0; x < 4; ++x)
#pragma unroll
            for (int j = 0; j < 4; ++j) xv[x].h2[j] = __hadd2(xv[x].h2[j], bx[x].h2[j]);
          const float* cp = &S.cs[tk * NQP + cA];
          const float* sp = &S.sn[tk * NQP + cA];
#pragma unroll
          for (int j = 0; j < 4; ++j) {  // packed fp32 rotation (as bwd_tc.cu)
            const float2 c2 = make_float2(cp[2 * j], cp[2 * j + 1]), s2 = make_float2(sp[2 * j], sp[2 * j + 1]);
            const float2 ns2 = make_float2(-s2.x, -s2.y);
            const float2 x0 = __bfloat1622float2(xv[0].h2[j]), x1 = __bfloat1622float2(xv[1].h2[j]);
            xv[0].h2[j] = __float22bfloat162_rn(__ffma2_rn(ns2, x1, __fmul2_rn(c2, x0)));
            xv[1].h2[j] = __float22bfloat162_rn(__ffma2_rn(c2, x1, __fmul2_rn(s2, x0)));
          }
          if (!ok) {
#pragma unroll
            for (int x = 0; x < 4; ++x) xv[x].u = make_uint4(0, 0, 0, 0);
          }
          *reinterpret_cast<uint4*>(&S.x[oA]) = xv[0].u;
          *reinterpret_cast<uint4*>(&S.x[TILE + oA]) = xv[1].u;
          *reinterpret_cast<uint4*>(&S.x[oB]) = xv[2].u;
          *reinterpret_cast<uint4*>(&S.x[TILE + oB]) = xv[3].u;
        }
      }
      {  // y: PsiV exp(l_end - l) f (H) | dO exp(l) (D), (row, 16-byte piece) units with a fixed rank / piece
        static_assert((ROWS * 8) % THREADS == 0 && THREADS % 32 == 0, "fixed rank / piece per thread");
        const int rk = (tid >> 3) & 3, p0 = 8 * (tid & 7);
        float k1[8], k2[8];
        *reinterpret_cast<float4*>(k1) = *reinterpret_cast<const float4*>(&S.c1[rk * PP + p0]);
        *reinterpret_cast<float4*>(k1 + 4) = *reinterpret_cast<const float4*>(&S.c1[rk * PP + p0 + 4]);
        if (DIR == DIR_D) {
          *reinterpret_cast<float4*>(k2) = *reinterpret_cast<const float4*>(&S.c2[rk * PP + p0]);
          *reinterpret_cast<float4*>(k2 + 4) = *reinterpret_cast<const float4*>(&S.c2[rk * PP + p0 + 4]);
        }
#pragma unroll
        for (int u = tid; u < ROWS * 8; u += THREADS) {
          const int r_ = u >> 3, tk = r_ >> 2;
          const bool ok = tk < nv;
          U8 o;
          if (DIR == DIR_H) {
            U8 vv;
            vv.u = *reinterpret_cast<const uint4*>(&S.v[swz(tk, p0)]);
            const float ek = ok ? __expf(totv - S.ell[tk]) * S.ff[tk] : 0.f;
            const float2 ek2 = make_float2(ek, ek);
#pragma unroll
            for (int e = 0; e < 8; e += 2) {
              const float2 ps = __fmul2_rn(__bfloat1622float2(vv.h2[e >> 1]), make_float2(k1[e], k1[e + 1]));
              o.h2[e >> 1] = __float22bfloat162_rn(__fmul2_rn(ps, ek2));
            }
          } else {
            U8 dd, zz;
            dd.u = *reinterpret_cast<const uint4*>(&S.dy[swz(tk, p0)]);
            zz.u = *reinterpret_cast<const uint4*>(&S.z[swz(tk, p0)]);
            const float eq = ok ? __expf(S.ell[tk]) : 0.f;
            const float2 eq2 = make_float2(eq, eq);
#pragma unroll
            for (int e = 0; e < 8; e += 2) {
              const float2 zm = __fmul2_rn(__bfloat1622float2(zz.h2[e >> 1]), make_float2(k2[e], k2[e + 1]));
              const float2 dO = __fmul2_rn(__fmul2_rn(__bfloat1622float2(dd.h2[e >> 1]), make_float2(k1[e], k1[e + 1])),
                                           make_float2(silu_f(zm.x), silu_f(zm.y)));
              o.h2[e >> 1] = __float22bfloat162_rn(__fmul2_rn(dO, eq2));
            }
          }
          *reinterpret_cast<uint4*>(&S.y[swz(r_, p0)]) = o.u;
        }
      }
      fence_async();
      tc_fence_before();
      __syncthreads();
      if (tid == 0) {  // the state store of this sub-block, then its local term: state += xhat^T y
        if (wr) {
          tma_store2d(&maps.std_, 0, (b * H + h) * N, S.st);
          bulk_commit();
        }
        tc_fence_after();
        constexpr uint32_t ID = idesc(128, 64, 1, 1);
#pragma unroll
        for (int kk = 0; kk < 8; ++kk)
          umma(tmem, mdesc(&S.x[kk * 16 * 64]), mdesc(&S.y[kk * 16 * 64]), ID, (kk > 0 || i > 0 || has_in) ? 1u : 0u);
        umma_commit(&S.mm);
      }
    }
    if (out_row >= 0) {  // the segment summary: the state leaving it, fp32
      mbar_wait(&S.mm, (g - 1) & 1);
      tc_fence_after();
      float s32[32];
      tmem_ld32(tl + 32 * ch, s32);
      tmem_wait_ld();
      float* dst = a.st_out + ((long)out_row * H + h) * N * P + (long)row * P + 32 * ch;
#pragma unroll
      for (int e = 0; e < 32; e += 4) *reinterpret_cast<float4*>(dst + e) = make_float4(s32[e], s32[e + 1], s32[e + 2], s32[e + 3]);
      if (tid == 0) a.dec_out[(long)out_row * H + h] = dsum;
      tc_fence_before();
    }
  }
  if (g > 0) mbar_wait(&S.mm, (g - 1) & 1);
  if (tid == 0) bulk_wait();
  tc_fence_before();
  __syncthreads();
  if (warp == 0) {
    tc_fence_after();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" :: "r"(tmem), "n"(64));
  }
}
}  // namespace

// ---------------------------------------------------------------- host
typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                  const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                  CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeTiledFn get_encode_fn() {
  static EncodeTiledFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult qres;
    void* p = nullptr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &qres);
    TORCH_CHECK(p != nullptr, "cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<EncodeTiledFn>(p);
  }
  return fn;
}
static CUtensorMap make_map(const void* base, CUtensorMapDataType dt, int rank, const cuuint64_t* dims, const cuuint64_t* strides,
                            const cuuint32_t* box, CUtensorMapSwizzle sw) {
  CUtensorMap m;
  const cuuint32_t estr[3] = {1, 1, 1};
  const CUresult r = get_encode_fn()(&m, dt, rank, const_cast<void*>(base), dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                     sw, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}
static CUtensorMap state_map(const torch::Tensor& st) {
  TORCH_CHECK(st.is_contiguous() && st.scalar_type() == torch::kBFloat16 && st.size(-1) == P && st.size(-2) == N);
  const cuuint64_t d[2] = {(cuuint64_t)P, (cuuint64_t)(st.numel() / P)}, s[1] = {(cuuint64_t)P * 2};
  const cuuint32_t box[2] = {64, ROWS};
  return make_map(st.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, d, s, box, CU_TENSOR_MAP_SWIZZLE_128B);
}

static Maps build_maps(torch::Tensor Q, torch::Tensor K, torch::Tensor V, torch::Tensor DY, torch::Tensor Z,
                       torch::Tensor ang, const torch::Tensor* hs, const torch::Tensor* ds) {
  const int T = V.size(0), H = V.size(1);
  TORCH_CHECK(Q.is_contiguous() && K.is_contiguous() && Q.size(-1) == N && Q.numel() == (long)T * R * N);
  for (auto* x : {&V, &DY, &Z})
    TORCH_CHECK(x->size(0) == T && x->size(1) == H && x->size(2) == P && x->stride(2) == 1 && x->stride(1) == P &&
                x->stride(0) % 8 == 0 && (reinterpret_cast<uintptr_t>(x->data_ptr()) & 15) == 0);
  TORCH_CHECK(ang.is_contiguous() && ang.size(-1) == NQ && ang.numel() == (long)T * H * NQ);
  Maps M;
  {
    const cuuint64_t d[2] = {(cuuint64_t)N, (cuuint64_t)T * R}, s[1] = {(cuuint64_t)N * 2};
    const cuuint32_t box[2] = {64, ROWS};
    M.q = make_map(Q.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, d, s, box, CU_TENSOR_MAP_SWIZZLE_128B);
    M.k = make_map(K.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, d, s, box, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  {
    const cuuint32_t box[3] = {P, 1, C};
    const cuuint64_t d[3] = {(cuuint64_t)P, (cuuint64_t)H, (cuuint64_t)T};
    const cuuint64_t sv[2] = {(cuuint64_t)P * 2, (cuuint64_t)V.stride(0) * 2};
    const cuuint64_t sd[2] = {(cuuint64_t)P * 2, (cuuint64_t)DY.stride(0) * 2};
    const cuuint64_t sz[2] = {(cuuint64_t)P * 2, (cuuint64_t)Z.stride(0) * 2};
    M.v = make_map(V.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, d, sv, box, CU_TENSOR_MAP_SWIZZLE_128B);
    M.dy = make_map(DY.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, d, sd, box, CU_TENSOR_MAP_SWIZZLE_128B);
    M.z = make_map(Z.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, d, sz, box, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  {
    const cuuint64_t d[3] = {(cuuint64_t)NQ, (cuuint64_t)H, (cuuint64_t)T}, s[2] = {(cuuint64_t)NQ * 4, (cuuint64_t)H * NQ * 4};
    const cuuint32_t box[3] = {NQ, 1, C};
    M.ang = make_map(ang.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 3, d, s, box, CU_TENSOR_MAP_SWIZZLE_NONE);
  }
  M.sth = hs ? state_map(*hs) : M.q;
  M.std_ = ds ? state_map(*ds) : M.q;
  return M;
}

template <int DIR>
static void sweep(torch::Tensor Q, torch::Tensor K, torch::Tensor V, torch::Tensor DY, torch::Tensor Z, torch::Tensor ang,
                  torch::Tensor xb, torch::Tensor c1, torch::Tensor c2, torch::Tensor ell, torch::Tensor ff, torch::Tensor tot,
                  torch::Tensor sb_start, torch::Tensor sb_len, torch::Tensor ain, torch::Tensor sb_chunk, torch::Tensor items,
                  torch::Tensor st_in, torch::Tensor st_out, torch::Tensor dec_out, torch::Tensor out) {
  TORCH_CHECK(xb.scalar_type() == torch::kBFloat16 && xb.is_contiguous() && c1.is_contiguous() && c2.is_contiguous());
  TORCH_CHECK(items.scalar_type() == torch::kInt && items.is_contiguous() && ain.is_contiguous());
  TORCH_CHECK(st_in.scalar_type() == torch::kFloat && st_out.scalar_type() == torch::kFloat && st_in.is_contiguous() &&
              st_out.is_contiguous());
  Maps M = build_maps(Q, K, V, DY, Z, ang, &out, &out);
  SArgs a{};
  a.xbias = reinterpret_cast<const __nv_bfloat16*>(xb.data_ptr());
  a.c1 = c1.data_ptr<float>(); a.c2 = c2.data_ptr<float>();
  a.ell = ell.data_ptr<float>(); a.ff = ff.data_ptr<float>(); a.tot = tot.data_ptr<float>();
  a.sb_start = sb_start.data_ptr<int>(); a.sb_len = sb_len.data_ptr<int>(); a.sb_chunk = sb_chunk.data_ptr<int>();
  a.ain = ain.data_ptr<float>(); a.items = items.data_ptr<int>();
  a.st_in = st_in.data_ptr<float>(); a.st_out = st_out.data_ptr<float>(); a.dec_out = dec_out.data_ptr<float>();
  a.nitems = (int)(items.numel() / 6); a.S = V.size(0); a.H = V.size(1);
  if (a.nitems == 0) return;
  const int smem = (int)sizeof(Smem) + 1024;
  static bool attr = false;
  if (!attr) {
    TORCH_CHECK(cudaFuncSetAttribute(bwd_ss_kernel<DIR>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
                "bwd_ss: shared memory request too large: ", smem);
    attr = true;
  }
  static int nsm = 0;
  if (!nsm) cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, V.get_device());
  const int grid = std::min(a.nitems, CTAS * nsm);
  bwd_ss_kernel<DIR><<<grid, THREADS, smem, c10::cuda::getCurrentCUDAStream()>>>(M, a);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sweep_h", &sweep<DIR_H>);
  m.def("sweep_d", &sweep<DIR_D>);
  m.def("ctas", []() { return (int64_t)CTAS; });
  m.def("smem", []() { return (int64_t)sizeof(Smem) + 1024; });
}
