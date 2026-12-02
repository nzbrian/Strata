// src/minimax/m3_cuda.cuh - the CUDA kernels for the MiniMax-M3.1-Flash engine.
//
// Straightforward, correct kernels: the same math as the CPU forward (include/strata/minimax/forward.hpp, which
// matches the reference). Projections go through the existing quantised GEMM (iq_mmvq on Q8_1 activations); the
// elementwise and attention work is here. No batching, no graphs - a decode-shaped forward that must produce the
// same token as the CPU forward.
#pragma once
#include <cuda_fp16.h>

namespace m3k {

/// The largest power-of-two number of pool blocks a card can stage in the pool attention's dynamic shared
/// memory: tile*blk K and V floats plus an 8-float scratch, against that card's own opt-in ceiling. A card that
/// reports nothing gets the 48 KB ceiling every card has; a tile of 1 still runs (256 keys at a time), only slower.
inline int pool_tile_blocks(int blk, int smem_limit_bytes, int max_blocks) {
    const int fits = (smem_limit_bytes / (int) sizeof(float) - 8) / (2 * blk);   // whole pool blocks this card can stage
    int tile = 1;
    while (tile < max_blocks && tile * 2 <= fits) tile *= 2;
    return tile;
}

/// x = rms(y) * w, one row of n.
__global__ void k_rms(const float* __restrict__ y, const float* __restrict__ w, float* __restrict__ x, int n, float eps) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float* yv = y + (size_t) blockIdx.y * n;
    float* xv = x + (size_t) blockIdx.y * n;
    if (i >= n) return;
    float ss = 0.0f;
    for (int j = 0; j < n; ++j) { float v = yv[j]; ss += v * v; }
    const float r = rsqrtf(ss / n + eps);
    xv[i] = yv[i] * r * (w ? w[i] : 1.0f);
}

/// Add: x += y, one row of n.
__global__ void k_copy(float* __restrict__ x, const float* __restrict__ y, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = y[i];
}

__global__ void k_add(float* __restrict__ x, const float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // y is row-major like x (blockIdx.y rows) - decode launches with grid.y=1
    x[(size_t) blockIdx.y * n + i] += y[(size_t) blockIdx.y * n + i];
}

/// Partial RoPE, NEOX pairing, in place, on q (H heads) and k (HKV heads), head_dim HD, nrot pairs. t is the
/// position, base the frequency base. Matches strata::minimax::rope_partial.
__global__ void k_rope(float* __restrict__ q, float* __restrict__ k, int H, int HKV, int HD, int nrot, float t, float base) {
    const int head = blockIdx.x;      // 0..H+HKV-1: 0..H-1 are q heads, H..H+HKV-1 are k heads
    float* v = (head < H ? q + (size_t) head * HD : k + (size_t) (head - H) * HD);
    if (threadIdx.x >= nrot / 2) return;
    const int i = threadIdx.x;        // one thread per pair (i, i + nrot/2)
    const float fi = (float) i;
    const float ang = t * exp2f(-2.0f * fi / nrot * log2f(base));   // t * base^(-2i/nrot)
    const float cos = __cosf(ang), sin = __sinf(ang);
    const float a = v[i], b = v[i + nrot / 2];
    v[i] = a * cos - b * sin;
    v[i + nrot / 2] = b * cos + a * sin;
}

/// Append one position's K (or V) to the [heads, cap, HD] cache: for each KV head h, cache[h][pos] = src[h].
__global__ void k_kv_append(float* __restrict__ cache, const float* __restrict__ src, int HKV, int HD, int cap, int pos) {
    const int h = blockIdx.x;
    if (h >= HKV) return;
    float* dst = cache + (size_t) h * cap * HD + (size_t) pos * HD;
    const float* s = src + (size_t) h * HD;
    for (int j = threadIdx.x; j < HD; j += blockDim.x) dst[j] = s[j];
}

/// GQA causal attention, one query row (H heads) against the visible positions 0..qpos, out = H x HD. cap is the KV
/// row stride (the cache capacity). One thread per output element, an online softmax in double - the same order of
/// operations as strata::minimax::attn_one, so it matches the CPU recipe.
__global__ void k_attn(const float* __restrict__ q, const float* __restrict__ kv, const float* __restrict__ vv,
                       float* __restrict__ out, int H, int HKV, int HD, int npos, int cap, int qpos) {
    const int h = blockIdx.x;
    if (h >= H || threadIdx.x >= HD) return;
    const int hkv = h / (H / HKV);
    const float* qh = q + (size_t) h * HD;
    const float* kh = kv + (size_t) hkv * cap * HD;
    const float* vh = vv + (size_t) hkv * cap * HD;
    const int nvis = qpos + 1;
    const float scale = rsqrtf((float) HD);
    double m = -1e300, l = 0.0, acc = 0.0;
    for (int p = 0; p < nvis; ++p) {
        const float* kp = kh + (size_t) p * HD;
        double s = 0.0;
        for (int j = 0; j < HD; ++j) s += (double) qh[j] * kp[j];
        s *= scale;
        const double nm = s > m ? s : m;
        const double corr = (m == -1e300) ? 0.0 : exp(m - nm);
        const double w = exp(s - nm);
        m = nm;
        acc = acc * corr + w * vh[(size_t) p * HD + threadIdx.x];
        l = l * corr + w;
    }
    out[(size_t) h * HD + threadIdx.x] = (float) (acc * (l > 0.0 ? 1.0 / l : 0.0));
}

/// y[o] = sum_i W[o* n_in + i] * x[i], F32 weight (for the few F32 projections, e.g. the k/v of M3).
__global__ void k_f32_mm(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int n_in, int n_out) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;
    const float* row = W + (size_t) o * n_in;
    double acc = 0.0;   // double accumulation, matching the CPU reference's `linear` (F32 accum drifts over 60 layers)
    for (int i = 0; i < n_in; ++i) acc += (double) row[i] * (double) x[i];
    y[o] = (float) acc;
}

/// x += s * y, one row of n.
__global__ void k_scale_add(float* __restrict__ x, const float* __restrict__ y, float s, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t base = (size_t) blockIdx.y * n;
    if (i >= n) return;
    // y is row-major like x (the shared-expert add launches with grid.y=C); decode/expert
    // callers use grid.y=1 or per-row pointers, where base=0
    x[base + i] += s * y[base + i];
}

/// x *= s, one row of n.
__global__ void k_scale(float* __restrict__ x, float s, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t base = (size_t) blockIdx.y * n;
    if (i >= n) return;
    x[base + i] *= s;
}

/// MSA attention: GQA over an irregular set of visible positions (the indexer's selected blocks), one query row
/// (H heads). `vis` is HKV*npos bytes: `vis[hkv*npos+p]` is 1 when GQA group `hkv` may read position `p`.  Each
/// group reads only its OWN indexer head's selected blocks (llama.cpp gathers `tr = cell*HKV + h`), NOT the union,
/// so one shared mask would attend 4x too many keys and corrupt longer prompts.  One thread per output element,
/// an online softmax in double.
__global__ void k_msa_attn(const float* __restrict__ q, const float* __restrict__ kv, const float* __restrict__ vv,
                           const unsigned char* __restrict__ vis, float* __restrict__ out,
                           int H, int HKV, int HD, int npos, int cap) {
    const int h = blockIdx.x;
    if (h >= H || threadIdx.x >= HD) return;
    const int hkv = h / (H / HKV);
    const float* qh = q + (size_t) h * HD;
    const float* kh = kv + (size_t) hkv * cap * HD;
    const float* vh = vv + (size_t) hkv * cap * HD;
    const float scale = rsqrtf((float) HD);
    double m = -1e300, l = 0.0, acc = 0.0;
    for (int p = 0; p < npos; ++p) {
        if (!vis[(size_t) hkv * npos + p]) continue;
        const float* kp = kh + (size_t) p * HD;
        double s = 0.0;
        for (int j = 0; j < HD; ++j) s += (double) qh[j] * kp[j];
        s *= scale;
        const double nm = s > m ? s : m;
        const double corr = (m == -1e300) ? 0.0 : exp(m - nm);
        const double w = exp(s - nm);
        m = nm;
        acc = acc * corr + w * vh[(size_t) p * HD + threadIdx.x];
        l = l * corr + w;
    }
    out[(size_t) h * HD + threadIdx.x] = (float) (acc * (l > 0.0 ? 1.0 / l : 0.0));
}

/// swiglu_oai: h = min(gate,7)*sigmoid(1.702*min(gate,7)) * (1 + clamp(up,-7,7)), one row of nff.
__global__ void k_swiglu_oai(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ h, int nff) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t base = (size_t) blockIdx.y * nff;
    if (i >= nff) return;
    const float g = fminf(gate[base + i], 7.0f);
    const float u = fminf(fmaxf(up[base + i], -7.0f), 7.0f);
    const float sig = 1.0f / (1.0f + __expf(-1.702f * g));   // sigmoid(1.702 * g)
    h[base + i] = g * sig * (1.0f + u);
}

/// Convert one KV block of F16 (pinned-RAM staging, H2D'd) to the F32 pool slot. n = blk*HKV*HD.
__global__ void k_f16_to_f32(const __half* __restrict__ x, float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __half2float(x[i]);
}

/// The keys per pass the indexer GEMM can stage: KSUB keys plus the 32 query rows, against that card's block
/// ceiling. Halved until it fits; every stage stays a whole number of thread-group ranges (BLK/8 keys each), and
/// 8 keys is the floor because the row work is split over 8 lanes.
inline int idx_stage_keys(int dim, int blk, int smem_limit_bytes) {
    int ks = blk;
    while (ks > 8 && (ks + 32) * dim * (int) sizeof(float) > smem_limit_bytes) ks /= 2;
    return ks;
}

/// The KV tile the chunk FA can stage: CQ*HD queries + 2*TK*HD K/V + CQ*TK scores, against the same ceiling.
/// Halved until it fits, and never below 8: the row's columns are split over 8 lanes (TK/8 each).
inline int fa_tile_k(int cq, int hd, int smem_limit_bytes) {
    int tk = 64;
    while (tk > 8 && (cq * hd + 2 * tk * hd + cq * tk) * (int) sizeof(float) > smem_limit_bytes) tk /= 2;
    return tk;
}

/// MSA attention over a per-layer BLOCK POOL (F16, the RAM bytes H2D'd verbatim): the host selected top-k
/// blocks per GQA group (the union of groups always fits the pool) and built the per-group pool mask.  `sel`
/// is n_groups*B bytes: sel[g*B+b] = 1 when group g attends to pool block b.  `last_slot`/`last_valid` mark
/// the pool slot holding the in-progress block (positions past last_valid are padding) and -1 when none.
/// One thread per output element, online softmax in double, same recipe as k_msa_attn.
///
/// The pool is staged `tile` blocks at a time: the whole 64-block pool needs 64*128*2 + 8 floats = 65568 B of
/// dynamic shared memory, 32 B over the per-workgroup ceiling such a card reports (measured on a 24 GB RX 7900
/// XTX, gfx1100: 65536 B per block, 128 KiB per SM - the SM's total does not help one block, and cudaFuncSetAttribute
/// returns code 1 above it), so the caller asks the device for its own opt-in limit and passes the largest power-of-two
/// tile that fits (m3_engine.cu: pool_tile_blocks). A card that can hold all B blocks gets one tile, and the
/// arithmetic below then runs exactly as it did; across tiles the running max, the running sum and the output
/// are merged the way k_fa_dense does, rescaling by exp(prev_max - this_max) - a no-op on the first tile.
__global__ void k_msa_attn_pool(const float* __restrict__ q, const float* __restrict__ pk, const float* __restrict__ pv,
                                const unsigned char* __restrict__ sel, float* __restrict__ out,
                                int H, int HKV, int HD, int B, int blk, int last_slot, int last_valid, int tile) {
    // Flash-decode style: 128 threads per head split one tile's (block,position) pairs; scores and weights
    // live in dynamic shared memory (opt-in required above 48 KB). F32 throughout: F64 on consumer cards runs at
    // 1/64 rate and this kernel is on the hot path of every decode step.
    extern __shared__ float smem[];
    const int NT = tile * blk;              // the pairs a full tile holds: the shared-memory stride
    float* s_s = smem;                      // [NT] scores
    float* s_w = smem + NT;                 // [NT] softmax weights
    const int h = blockIdx.x;
    const int t = threadIdx.x;
    const int hkv = h / (H / HKV);
    const float* qh = q + (size_t) h * HD;
    const float scale = rsqrtf((float) HD);
    const float* vcol = pv + (size_t) hkv * HD + t;
    float m_run = -1e30f, l_run = 0.f, acc = 0.f;   // the online-softmax state across tiles
    for (int b0 = 0; b0 < B; b0 += tile) {
        const int nt = (B - b0) < tile ? (B - b0) : tile, np = nt * blk;
        for (int i = t; i < np; i += 128) {
            const int b = b0 + i / blk, p = i - (i / blk) * blk;
            if (!sel[(size_t) hkv * B + b] || p >= (b == last_slot ? last_valid : blk)) { s_s[i] = -1e30f; continue; }
            const float* krow = pk + ((size_t) b * blk + p) * HKV * HD + (size_t) hkv * HD;
            float s = 0.f;
            #pragma unroll
            for (int j = 0; j < HD; ++j) s += qh[j] * krow[j];
            s_s[i] = s * scale;
        }
        __syncthreads();
        // tile max
        float mx = -1e30f;
        for (int i = t; i < np; i += 128) mx = fmaxf(mx, s_s[i]);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if ((t & 31) == 0) smem[2 * NT + 2 * (t >> 5)] = mx;
        __syncthreads();
        if (t == 0) {
            float m2 = smem[2 * NT];
            #pragma unroll
            for (int w2 = 1; w2 < 4; ++w2) m2 = fmaxf(m2, smem[2 * NT + 2 * w2]);
            smem[2 * NT] = m2;
        }
        __syncthreads();
        const float tm = smem[2 * NT];
        // weights + tile sum
        float ls = 0.f;
        for (int i = t; i < np; i += 128) { const float w = (s_s[i] < -1e29f) ? 0.f : expf(s_s[i] - tm); s_w[i] = w; ls += w; }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, o);
        if ((t & 31) == 0) smem[2 * NT + 2 * 1 + (t >> 5)] = ls;
        __syncthreads();
        if (t == 0) {
            float l2 = smem[2 * NT + 2 * 1];
            #pragma unroll
            for (int w2 = 1; w2 < 4; ++w2) l2 += smem[2 * NT + 2 * 1 + w2];
            smem[2 * NT + 2 * 1] = l2;
        }
        __syncthreads();
        if (tm <= -1e29f) continue;   // a tile whose every pair is masked adds nothing and moves nothing
        if (m_run > -1e29f) { const float f = expf(m_run - tm); acc *= f; l_run *= f; }
        m_run = fmaxf(m_run, tm);
        l_run += smem[2 * NT + 2 * 1];
        for (int i = 0; i < np; ++i) acc += s_w[i] * vcol[(size_t) (b0 * blk + i) * HKV * HD];
    }
    out[(size_t) h * HD + t] = acc * (l_run > 0.f ? 1.f / l_run : 0.f);
}

/// y[o] = sum_i W[o* n_in + i] * x[i], F32 weight (for the few F32 projections, e.g. the k/v of M3).

// ===========================================================================
// Chunked-prefill row kernels: C positions at a time (the decode path does one).
/// RoPE for C positions: q/k rows m get position t0 + m.
__global__ void k_rope_c(float* __restrict__ q, float* __restrict__ k, int H, int HKV, int HD,
                         int nrot, float t0, float base, int C) {
    const int head = blockIdx.x;
    const int m = blockIdx.y;
    float* v = (head < H ? q + (size_t) m * H * HD + (size_t) head * HD
                         : k + (size_t) m * HKV * HD + (size_t) (head - H) * HD);
    if (threadIdx.x >= nrot / 2) return;
    const int i = threadIdx.x;
    const float ang = (t0 + (float) m) * exp2f(-2.0f * (float) i / nrot * log2f(base));
    const float cos = __cosf(ang), sin = __sinf(ang);
    const float a = v[i], b = v[i + nrot / 2];
    v[i] = a * cos - b * sin;
    v[i + nrot / 2] = b * cos + a * sin;
}

/// Append C rows of K (or V) to the dense [HKV][cap][HD] cache at positions p0..p0+C-1.
__global__ void k_kv_append_c(float* __restrict__ cache, const float* __restrict__ src,
                              int HKV, int HD, int cap, int p0, int C) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    if (h >= HKV) return;
    float* dst = cache + (size_t) h * cap * HD + (size_t) (p0 + m) * HD;
    const float* s = src + ((size_t) m * HKV + h) * HD;
    for (int j = threadIdx.x; j < HD; j += blockDim.x) dst[j] = s[j];
}


// ===========================================================================
// Tiled flash attention for chunked prefill (dense-lead layers): C chunk positions attend to the
// whole P-position prefix (GPU dense cache) plus their own causal chunk positions.
//
// FA2: a block owns one head and CQ=32 query rows; it streams KV in TK tiles, computes
// S = Q.K^T in shared, does the per-row online-softmax update (max/sum live in registers,
// broadcast across the row's threads), and accumulates O += P.V.  K/V are read once per
// (head, tile) and reused across all 32 queries - the naive per-query loop would re-read the
// prefix C times.  The threads that own a K/V row (LPR = 256/TK) and the columns a thread owns
// (CPR = TK/8) come from TK, so the tile is a knob: TK=64 wants 90112 B of dynamic shared memory
// (opt-in), which is over a gfx11 card's 65536 B ceiling, so the caller drops to TK=32 (53248 B) -
// see m3k::fa_tile_k at the call site.  TK=64 keeps the thread mapping, and therefore the arithmetic,
// it had.
template <int CQ, int TK, int HD>
__global__ void __launch_bounds__(256)
k_fa_dense(const float* __restrict__ q,      // [C][H*HD]
           const float* __restrict__ kvk,    // [P][HKV*HD] prefix K
           const float* __restrict__ kvv,    // [P][HKV*HD] prefix V
           const float* __restrict__ ckv_k,  // [C][HKV*HD] chunk K (rope'd)
           const float* __restrict__ ckv_v,  // [C][HKV*HD] chunk V
           float* __restrict__ out,          // [C][H*HD]
           int H, int HKV, int hd, int P, int C, int cap) {
    (void) hd;   // HD is the template parameter
    // dynamic smem ([q tile | K tile | V tile | S tile]), above the 48 KB static ceiling: opt-in at launch.
    extern __shared__ float smem[];
    constexpr int LPR = 256 / TK;   // threads per K/V row: 4 at TK=64 (32 dims each), 8 at TK=32 (16 dims each)
    constexpr int DSP = HD / LPR;   // the dims of that row a thread writes
    constexpr int CPR = TK / 8;     // S columns per thread: the row's 32 queries are split over 8 threads
    float* sq = smem;
    float* sk = smem + CQ * HD;
    float* sv = smem + CQ * HD + TK * HD;
    float* ss = smem + CQ * HD + 2 * TK * HD;
    const int h = blockIdx.x;
    const int p0 = blockIdx.y * CQ;
    const int t = threadIdx.x;
    const int hkv = h / (H / HKV);
    const float scale = rsqrtf((float) HD);
    {
        const int i = t / 8, d0 = (t % 8) * 16;
        // the last query tile may extend past C (grid is ceil(C/32)): zero those rows
        if (p0 + i < C) {
            const float* qr = q + ((size_t) (p0 + i) * H + h) * HD;
#pragma unroll
            for (int d = 0; d < 16; ++d) sq[i * HD + d0 + d] = qr[d0 + d];
        } else {
#pragma unroll
            for (int d = 0; d < 16; ++d) sq[i * HD + d0 + d] = 0.f;
        }
    }
    __syncthreads();
    const int ri = t / 8;                              // this thread's query row (within tile)
    const int rd0 = (t % 8) * 16;                      // its O dim slice
    float o[16];
#pragma unroll
    for (int d = 0; d < 16; ++d) o[d] = 0.f;
    float m = -1e30f, l = 0.f;                          // per-row online state (all 8 row-lanes equal)

    auto load_tile = [&](int t0, bool chunk) {
        // K/V tile rows 0..TK-1 at positions t0+j (chunk: ckv; else prefix kvk/kvv); zero-fill beyond bounds
        const int j = t / LPR, d0 = (t % LPR) * DSP;
        const float* kr; const float* vr;
        if (chunk) {
            // chunk K/V are position-major [C][HKV*HD]
            kr = ckv_k + ((size_t) (t0 + j) * HKV + hkv) * HD;
            vr = ckv_v + ((size_t) (t0 + j) * HKV + hkv) * HD;
        } else {
            // the GPU dense cache is head-major [HKV][cap][HD] (k_kv_append_c layout)
            kr = kvk + (size_t) hkv * cap * HD + (size_t) (t0 + j) * HD;
            vr = kvv + (size_t) hkv * cap * HD + (size_t) (t0 + j) * HD;
        }
        const bool valid = chunk ? (t0 + j < C) : (t0 + j < P);
#pragma unroll
        for (int d = 0; d < DSP; ++d) {
            sk[j * HD + d0 + d] = valid ? kr[d0 + d] : 0.f;
            sv[j * HD + d0 + d] = valid ? vr[d0 + d] : 0.f;
        }
    };
    auto tile = [&](int t0, bool chunk) {
        load_tile(t0, chunk);
        __syncthreads();
        // S[i][j] = sum_d sq[i][d] * sk[j][d], masked; 8 cols per thread
        {
            const int i = t / 8, j0 = (t % 8) * CPR;
            const float* qrow = sq + i * HD;
#pragma unroll
            for (int jj = 0; jj < CPR; ++jj) {
                const int j = j0 + jj;
                float s = 0.f;
                const bool ok = chunk ? (t0 + j <= p0 + i) : (t0 + j < P);
                if (ok) {
                    const float* krow = sk + j * HD;
#pragma unroll
                    for (int d = 0; d < HD; ++d) s += qrow[d] * krow[d];
                    s *= scale;
                } else s = -1e30f;
                ss[i * TK + j] = s;
            }
        }
        __syncthreads();
        // online softmax row update: 8 lanes per row within one warp
        {
            const int j0 = (t % 8) * CPR;
            const float* srow = ss + ri * TK + j0;
            float tm = -1e30f;
#pragma unroll
            for (int j = 0; j < CPR; ++j) tm = fmaxf(tm, srow[j]);
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, o));
            const float mn = fmaxf(m, tm);
            const float corr = (m == -1e30f) ? 0.f : expf(m - mn);
            float ls = 0.f;
#pragma unroll
            for (int j = 0; j < CPR; ++j) ls += (srow[j] < -1e29f) ? 0.f : expf(srow[j] - mn);
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, o);
            m = mn; l = l * corr + ls;
#pragma unroll
            for (int d = 0; d < 16; ++d) o[d] *= corr;
        }
        __syncthreads();
        // O[i][d] += sum_j P[i][j] * V[j][d]; 16 dims per thread
        {
            const float* srow = ss + ri * TK;
#pragma unroll 4
            for (int j = 0; j < TK; ++j) {
                const float p = (srow[j] < -1e29f) ? 0.f : expf(srow[j] - m);
                if (p == 0.f) continue;
                const float* vrow = sv + j * HD + rd0;
#pragma unroll
                for (int d = 0; d < 16; ++d) o[d] += p * vrow[d];
            }
        }
        __syncthreads();
    };
    for (int t0 = 0; t0 < P; t0 += TK) tile(t0, false);
    for (int t0 = 0; t0 < C; t0 += TK) tile(t0, true);
    // epilogue: out = O / l  (rows past C are not written: `out` is sized C, and grid.y rounds up to CQ)
    {
        const int i = t / 8, d0 = (t % 8) * 16;
        if (p0 + i >= C) return;
        float* orow = out + ((size_t) (p0 + i) * H + h) * HD;
        const float inv = (l > 0.f && p0 + i < C) ? 1.f / l : 0.f;
#pragma unroll
        for (int d = 0; d < 16; ++d) orow[d0 + d] = o[d] * inv;
    }
}

/// Scatter-add: x[rows[i]] += y[i] * w  (expert outputs back into the C-row residual).
__global__ void k_scatter_add(float* __restrict__ x, const int* __restrict__ rows,
                              const float* __restrict__ y, float w, int n, int NE) {
    const int i = blockIdx.x;
    if (i >= n) return;
    float* xr = x + (size_t) rows[i] * NE;
    const float* yr = y + (size_t) i * NE;
    for (int j = threadIdx.x; j < NE; j += blockDim.x) xr[j] += w * yr[j];
}

/// MSA pool attention for S chunk positions at once (chunked-prefill counterpart of k_msa_attn_pool).
/// q: [S][H*HD]; sel: [S][n_groups*B] (1 when position s's group attends to pool block b); last_slot/
/// last_valid: per-position in-progress block (its tail is padding); out: [S][H*HD]. Same smem layout, tiling and
/// online-softmax recipe as k_msa_attn_pool (see it: `tile` blocks per shared-memory stage).
__global__ void k_msa_attn_pool_c(const float* __restrict__ q, const float* __restrict__ pk, const float* __restrict__ pv,
                                  const unsigned char* __restrict__ sel, const int* __restrict__ last_slot,
                                  const int* __restrict__ last_valid, float* __restrict__ out,
                                  int H, int HKV, int HD, int B, int blk, int S, int tile) {
    extern __shared__ float smem[];
    const int NT = tile * blk;        // the pairs a full tile holds: the shared-memory stride
    float* s_s = smem;                // [NT] scores
    float* s_w = smem + NT;           // [NT] softmax weights
    const int h = blockIdx.x, s = blockIdx.y, t = threadIdx.x;
    const int hkv = h / (H / HKV);
    const float* qh = q + ((size_t) s * H + h) * HD;
    const unsigned char* sel_s = sel + (size_t) s * HKV * B;   // per-position stride is n_groups(=HKV) x B
    const int ls = last_slot[s], lv = last_valid[s];
    const float scale = rsqrtf((float) HD);
    const float* vcol = pv + (size_t) hkv * HD + t;
    float m_run = -1e30f, l_run = 0.f, acc = 0.f;   // the online-softmax state across tiles
    for (int b0 = 0; b0 < B; b0 += tile) {
        const int nt = (B - b0) < tile ? (B - b0) : tile, np = nt * blk;
        for (int i = t; i < np; i += 128) {
            const int b = b0 + i / blk, p = i - (i / blk) * blk;
            if (!sel_s[(size_t) hkv * B + b] || p >= (b == ls ? lv : blk)) { s_s[i] = -1e30f; continue; }
            const float* krow = pk + ((size_t) b * blk + p) * HKV * HD + (size_t) hkv * HD;
            float sc = 0.f;
            #pragma unroll
            for (int j = 0; j < HD; ++j) sc += qh[j] * krow[j];
            s_s[i] = sc * scale;
        }
        __syncthreads();
        float mx = -1e30f;
        for (int i = t; i < np; i += 128) mx = fmaxf(mx, s_s[i]);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if ((t & 31) == 0) smem[2 * NT + 2 * (t >> 5)] = mx;
        __syncthreads();
        if (t == 0) {
            float m2 = smem[2 * NT];
            #pragma unroll
            for (int w2 = 1; w2 < 4; ++w2) m2 = fmaxf(m2, smem[2 * NT + 2 * w2]);
            smem[2 * NT] = m2;
        }
        __syncthreads();
        const float tm = smem[2 * NT];
        float ls2 = 0.f;
        for (int i = t; i < np; i += 128) { const float w = (s_s[i] < -1e29f) ? 0.f : expf(s_s[i] - tm); s_w[i] = w; ls2 += w; }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ls2 += __shfl_xor_sync(0xffffffffu, ls2, o);
        if ((t & 31) == 0) smem[2 * NT + 2 * 1 + (t >> 5)] = ls2;
        __syncthreads();
        if (t == 0) {
            float l2 = smem[2 * NT + 2 * 1];
            #pragma unroll
            for (int w2 = 1; w2 < 4; ++w2) l2 += smem[2 * NT + 2 * 1 + w2];
            smem[2 * NT + 2 * 1] = l2;
        }
        __syncthreads();
        if (tm <= -1e29f) continue;   // a tile whose every pair is masked adds nothing and moves nothing
        if (m_run > -1e29f) { const float f = expf(m_run - tm); acc *= f; l_run *= f; }
        m_run = fmaxf(m_run, tm);
        l_run += smem[2 * NT + 2 * 1];
        for (int i = 0; i < np; ++i) acc += s_w[i] * vcol[(size_t) (b0 * blk + i) * HKV * HD];
    }
    out[((size_t) s * H + h) * HD + t] = acc * (l_run > 0.f ? 1.f / l_run : 0.f);
}

/// MSA indexer scoring for C chunk positions: out[q][b] = max over the b-th BLK-key block of
/// dot(q[q], keys[p]), CAUSALLY masked: query q (position p0 + q/nsg) only sees keys with p < that
/// position + 1.  `keys` is pinned RAM read over PCIe via UVA [n_pos][DIM]; `q` is
/// [Q][DIM] on the device (Q = C * nsg); `out` is [Q][nblk] pre-filled with -INFINITY.
///
/// KSUB is how many of a block's keys live in shared memory at a time: BLK=128 keys plus the 32 query rows is
/// 81920 B, over a gfx11 card's 65536 B block ceiling, so m3k::idx_stage_keys drops KSUB to what the card holds
/// and the block is staged in passes.  Each key is still read from RAM ONCE per key block; only the query rows
/// are re-read per pass, and those are device memory.  The 8 key groups already merge their maxima into `out`
/// with an atomicCAS, so a group's keys split over passes land in the same cell, and a group that owns no key
/// in a pass writes nothing at all.
template <int DIM, int BLK, int KSUB = BLK>
__global__ void __launch_bounds__(256) k_idx_gemm(const float* keys, const float* q,
                                                  float* __restrict__ out, int n_pos, int Q, int nblk,
                                                  int p0, int nsg) {
    extern __shared__ float smem[];
    float* sk = smem;                     // [KSUB][DIM] the keys of one pass (read once each)
    float* sq = smem + KSUB * DIM;        // [32][DIM] query subtile (streamed)
    const int b = blockIdx.x;
    const int t = threadIdx.x;
    const int first = b * BLK;
    constexpr int KPG = BLK / 8;         // keys per thread-group
    const int ql = t % 32, kg = t / 32;  // 8 key groups
    const int Qp = (Q + 31) & ~31;       // Q need not be a multiple of 32 (C*ns); pad the last subtile
    for (int st0 = 0; st0 < BLK; st0 += KSUB) {
        const int rows = (BLK - st0) < KSUB ? (BLK - st0) : KSUB;   // the last pass may be short
        for (int i = t; i < rows * DIM; i += 256) {
            const int p = st0 + i / DIM, d = i - (i / DIM) * DIM;
            sk[i] = (first + p < n_pos) ? keys[(size_t) (first + p) * DIM + d] : 0.f;
        }
        // this group's keys inside this pass (an empty range writes nothing, so no -1e30 max reaches `out`)
        const int k0 = kg * KPG > st0 ? kg * KPG : st0;
        const int k1 = (kg + 1) * KPG < st0 + rows ? (kg + 1) * KPG : st0 + rows;
        for (int qs = 0; qs < Qp / 32; ++qs) {
            for (int i = t; i < 32 * DIM; i += 256) {
                const int qq = i / DIM, d = i - qq * DIM;
                const int qg = qs * 32 + qq;
                sq[i] = (qg < Q) ? q[(size_t) qg * DIM + d] : 0.f;
            }
            __syncthreads();
            const int qg = qs * 32 + ql;
            float m = -1e30f;
            bool valid = false;
            if (qg < Q) {                    // padded query (last partial subtile): no score to write
                const int npos_i = p0 + qg / nsg + 1;   // this query's causal key count
                for (int p = k0; p < k1; ++p) {
                    if (first + p >= npos_i) continue;
                    valid = true;
                    const float* kr = sk + (p - st0) * DIM;
                    const float* qr = sq + ql * DIM;
                    float s = 0.f;
                    #pragma unroll
                    for (int d = 0; d < DIM; ++d) s += kr[d] * qr[d];
                    if (s > m) m = s;
                }
            }
            if (valid) {
                float* addr = out + (size_t) (qs * 32 + ql) * nblk + b;
                float old = *addr;
                while (m > old && atomicCAS((int*) addr, __float_as_int(old), __float_as_int(m)) != old) old = *addr;
            }
            __syncthreads();
        }
    }
}
/// Fill with -INFINITY (cudaMemset cannot express it).
__global__ void k_fill_neg_inf(float* __restrict__ x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = -INFINITY;
}

}  // namespace m3k
