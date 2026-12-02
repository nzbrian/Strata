// tests/minimax/pool_tiling_test.cu - the three MiniMax-M3.1-Flash kernels that need more shared memory than a
// card's block ceiling allows, staged under it instead.
//
// On the 24 GB RX 7900 XTX here a block may use 65536 B of dynamic shared memory (the pool is 24 GB, the ceiling is
// per workgroup, 128 KiB per SM does not help one block). Three kernels asked for more and the engine died before
// it could answer a prompt:
//
//   * the MSA pool attention staged all 64 pool blocks (64*128*2 + 8 floats = 65568 B, 32 B over) - it now walks
//     the pool in tiles, merging them with the online-softmax update (m3k::pool_tile_blocks);
//   * the indexer GEMM staged all 128 keys of a block plus 32 query rows (81920 B) - it now stages the keys in
//     passes the card can hold (m3k::idx_stage_keys), each key still read from RAM once;
//   * the chunk FA used 64-key KV tiles (90112 B) - TK is now sized by the card (m3k::fa_tile_k), and the threads
//     that own a KV row, and the S columns a thread owns, are derived from TK instead of assuming 64.
//
// Checked here at every tile/stage the card accepts, against the definition written from the model's rules (K and V
// constant per pool block, so a dropped block, a missed rescale or a wrong causal cut moves the answer by ~1e-2,
// not by rounding): the blend and the in-progress block's tail; the indexer's per-block max with its causal cut;
// a full attention row over prefix plus chunk; an empty selection, where nothing may be divided by zero; and the
// tile/stage math itself, including the 32-byte-over case that made this bug.
//
// GPU, synthetic, no model; exit 77 with no device.
#include "minimax/m3_cuda.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

constexpr int kHD = 128, kBlk = 128, kB = 64;   // the kernel's reductions assume 128 threads (4 warps)
constexpr int kTileSmem = 8;   // the reduction scratch: 4 warps x (max, sum), floats
int fails = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %-72s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++fails;
}

/// One indexer GEMM stage: 0 = ran, 1 = this card refuses that shared-memory stage, 2 = the launch failed.
template <int DIM, int BLK, int KSUB>
int idx_run(const float* dk, const float* dq, float* dout, int npos, int Q, int nblk, int p0, int nsg) {
    const int smem = (KSUB + 32) * DIM * (int) sizeof(float);
    if (cudaFuncSetAttribute((const void*) m3k::k_idx_gemm<DIM, BLK, KSUB>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             smem) != cudaSuccess)
        return 1;
    (void) cudaGetLastError();
    m3k::k_idx_gemm<DIM, BLK, KSUB><<<nblk, 256, smem>>>(dk, dq, dout, npos, Q, nblk, p0, nsg);
    return cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess ? 0 : 2;
}

/// One chunk FA tile, the same three answers.
template <int CQ, int TK, int HD>
int fa_run(const float* q, const float* kvk, const float* kvv, const float* ck, const float* cv, float* out,
           int H, int HKV, int P, int C, int cap) {
    const int smem = (CQ * HD + 2 * TK * HD + CQ * TK) * (int) sizeof(float);
    if (cudaFuncSetAttribute((const void*) m3k::k_fa_dense<CQ, TK, HD>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             smem) != cudaSuccess)
        return 1;
    (void) cudaGetLastError();
    m3k::k_fa_dense<CQ, TK, HD><<<dim3(H, (C + CQ - 1) / CQ), 256, smem>>>(q, kvk, kvv, ck, cv, out, H, HKV, HD, P, C,
                                                                                cap);
    return cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess ? 0 : 2;
}

// out[kHD] straight from the definition: score the (block,position) pairs the group attends to, softmax over
// those only, then blend the matching V rows. In double, so anything it flags is the kernel, not the reference.
void reference(const float* q, const float* pk, const float* pv, const unsigned char* sel, int last_slot,
               int last_valid, double* out) {
    std::vector<double> s((size_t) kB * kBlk, -1e30), w((size_t) kB * kBlk, 0.0);
    double mx = -1e30;
    for (int b = 0; b < kB; ++b)
        for (int p = 0; p < kBlk; ++p) {
            const size_t i = (size_t) b * kBlk + p;
            if (!sel[b] || (b == last_slot && p >= last_valid)) continue;
            double acc = 0.0;
            for (int j = 0; j < kHD; ++j) acc += (double) q[j] * (double) pk[i * kHD + j];
            s[i] = acc * rsqrt((double) kHD);
            if (s[i] > mx) mx = s[i];
        }
    double l = 0.0;
    if (mx > -1e29)
        for (size_t i = 0; i < s.size(); ++i)
            if (s[i] > -1e29) { w[i] = std::exp(s[i] - mx); l += w[i]; }
    for (int t = 0; t < kHD; ++t) {
        double acc = 0.0;
        for (size_t i = 0; i < w.size(); ++i) acc += w[i] * (double) pv[i * kHD + t];
        out[t] = l > 0.0 ? acc / l : 0.0;
    }
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
    int optin = 0;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0) != cudaSuccess || optin <= 0) {
        std::printf("no device said its shared-memory ceiling\n");
        return 1;
    }
    const int need_all = (kB * kBlk * 2 + kTileSmem) * (int) sizeof(float);
    std::printf("device 0 max dynamic shared memory: %d B; the whole pool in one tile: %d B\n", optin, need_all);
    check(m3k::pool_tile_blocks(kBlk, optin, kB) * kBlk * 2 + kTileSmem <= optin / (int) sizeof(float),
          "the tile the engine would pick is one this card accepts");

    // the tile math, with no device involved
    check(m3k::pool_tile_blocks(kBlk, 65536, kB) == 32, "a 65536 B per-block ceiling gives a 32-block tile (the pool needs 65568 B)");
    check(m3k::pool_tile_blocks(kBlk, 65568, kB) == 64, "a card 32 B larger takes the whole pool in one tile");
    check(m3k::pool_tile_blocks(kBlk, 163840, kB) == 64, "a 160 KiB per-block ceiling takes one tile too");
    check(m3k::pool_tile_blocks(kBlk, 49152, kB) == 32, "a 48 KiB ceiling still takes 32 blocks");
    check(m3k::pool_tile_blocks(kBlk, 24576, kB) == 16, "a 24 KiB ceiling takes 16 blocks");
    check(m3k::pool_tile_blocks(kBlk, 1024, kB) == 1, "a 1 KiB per-block ceiling takes 1 block, not none");
    check(m3k::pool_tile_blocks(16, 65536, kB) == 64, "16-key blocks fit the whole pool in one tile");

    // which tiles this card accepts, asked before anything is launched
    std::vector<int> tiles;
    for (const int tile : { 1, 2, 4, 8, 16, 32, 64 })
        if (cudaFuncSetAttribute((const void*) m3k::k_msa_attn_pool, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (tile * kBlk * 2 + kTileSmem) * (int) sizeof(float)) == cudaSuccess)
            tiles.push_back(tile);
    std::printf("this card accepts a pool tile of:");
    for (size_t i = 0; i < tiles.size(); ++i) std::printf("%s%d", i ? " " : "", tiles[i]);
    std::printf(" blocks\n");
    if (tiles.empty()) { std::printf("no tile this card can hold\n"); return 1; }

    // data whose answer is far from any wrong blend: K and V constant per block, block b's score rising with b
    std::vector<float> q((size_t) kHD, 1.0f), pk((size_t) kB * kBlk * kHD), pv((size_t) kB * kBlk * kHD);
    for (int b = 0; b < kB; ++b)
        for (int p = 0; p < kBlk; ++p)
            for (int j = 0; j < kHD; ++j) {
                pk[(size_t) (b * kBlk + p) * kHD + j] = 0.01f * (float) (b + 1);
                pv[(size_t) (b * kBlk + p) * kHD + j] = 0.5f + 0.01f * (float) b + 0.001f * (float) j;
            }
    const int blocks[10] = { 0, 7, 15, 23, 31, 39, 40, 47, 55, 63 };
    unsigned char selh[kB];
    std::fill(selh, selh + kB, (unsigned char) 0);
    for (int b : blocks) selh[b] = 1;

    float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
    unsigned char* dsel = nullptr;
    int* dlv = nullptr;
    if (cudaMalloc((void**) &dq, q.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &dk, pk.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &dv, pv.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &dout, (size_t) kHD * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &dsel, sizeof(selh)) != cudaSuccess ||
        cudaMalloc((void**) &dlv, 4 * sizeof(int)) != cudaSuccess) {
        std::printf("no device memory\n");
        return 1;
    }
    cudaMemcpy(dq, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dk, pk.data(), pk.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dv, pv.data(), pv.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dsel, selh, sizeof(selh), cudaMemcpyHostToDevice);

    struct Case { const char* what; int ls, lv, n; };
    const Case cases[] = {
        { "ten blocks, none in progress", -1, 0, 10 },
        { "the in-progress block (40), only its first 7 positions", 40, 7, 10 },
        { "nothing selected", -1, 0, 0 },
    };
    std::vector<float> gout((size_t) kHD, 0.0f);
    double ref[kHD];
    for (const Case& c : cases) {
        std::fill(selh, selh + kB, (unsigned char) 0);
        for (int i = 0; i < c.n; ++i) selh[blocks[i]] = 1;
        cudaMemcpy(dsel, selh, sizeof(selh), cudaMemcpyHostToDevice);
        reference(q.data(), pk.data(), pv.data(), selh, c.ls, c.lv, ref);
        for (const int tile : tiles) {
            const int smem = (tile * kBlk * 2 + kTileSmem) * (int) sizeof(float);
            if (cudaFuncSetAttribute((const void*) m3k::k_msa_attn_pool, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     smem) != cudaSuccess)
                continue;
            std::fill(gout.begin(), gout.end(), 9.0f);
            cudaMemcpy(dout, gout.data(), gout.size() * sizeof(float), cudaMemcpyHostToDevice);
            (void) cudaGetLastError();   // the tile probe above leaves its own error behind
            m3k::k_msa_attn_pool<<<1, kHD, smem>>>(dq, dk, dv, dsel, dout, 1, 1, kHD, kB, kBlk, c.ls, c.lv, tile);
            const bool ran = cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
            cudaMemcpy(gout.data(), dout, gout.size() * sizeof(float), cudaMemcpyDeviceToHost);
            double worst = 0.0;
            for (int t = 0; t < kHD; ++t) worst = std::max(worst, std::abs((double) gout[t] - ref[t]));
            char buf[200];
            std::snprintf(buf, sizeof buf, "tile %2d: %s (worst difference %.2e)", tile, c.what, worst);
            check(ran && worst < 2e-5, buf);
        }
    }
    // the chunked-prefill kernel, one position: the same row, the same mask, its own in-progress pair
    std::fill(selh, selh + kB, (unsigned char) 0);
    for (int b : blocks) selh[b] = 1;
    cudaMemcpy(dsel, selh, sizeof(selh), cudaMemcpyHostToDevice);
    const int lv_pair[4] = { 40, 0, 7, kBlk };   // [S] last_slot, then [S] last_valid
    cudaMemcpy(dlv, lv_pair, sizeof(lv_pair), cudaMemcpyHostToDevice);
    for (const int tile : tiles) {
        const int smem = (tile * kBlk * 2 + kTileSmem) * (int) sizeof(float);
        if (cudaFuncSetAttribute((const void*) m3k::k_msa_attn_pool_c, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 smem) != cudaSuccess)
            continue;
        std::fill(gout.begin(), gout.end(), 9.0f);
        cudaMemcpy(dout, gout.data(), gout.size() * sizeof(float), cudaMemcpyHostToDevice);
        (void) cudaGetLastError();   // the tile probe above leaves its own error behind
        m3k::k_msa_attn_pool_c<<<dim3(1, 1), kHD, smem>>>(dq, dk, dv, dsel, dlv, dlv + 2, dout, 1, 1, kHD, kB, kBlk,
                                                          1, tile);
        const bool ran = cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
        cudaMemcpy(gout.data(), dout, gout.size() * sizeof(float), cudaMemcpyDeviceToHost);
        reference(q.data(), pk.data(), pv.data(), selh, 40, 7, ref);
        double worst = 0.0;
        for (int t = 0; t < kHD; ++t) worst = std::max(worst, std::abs((double) gout[t] - ref[t]));
        char buf[200];
        std::snprintf(buf, sizeof buf, "tile %2d: the chunk kernel, one position (worst difference %.2e)", tile, worst);
        check(ran && worst < 2e-5, buf);
    }
    // ---- the indexer GEMM: a 128-key block staged in passes, the per-block max unchanged ---------------------
    {
        constexpr int DIM = 128, BLK = 128, NSG = 4, P0 = 200, C = 24;
        const int npos = P0 + C, Q = C * NSG, nblk = (npos + BLK - 1) / BLK;
        std::vector<float> keys((size_t) npos * DIM), qq((size_t) Q * DIM);
        for (int p = 0; p < npos; ++p)
            for (int d = 0; d < DIM; ++d)
                keys[(size_t) p * DIM + d] = 0.02f * (float) ((p * 7 + d) % 23 - 11) + 0.004f * (float) p;
        for (int i = 0; i < Q; ++i)
            for (int d = 0; d < DIM; ++d)
                qq[(size_t) i * DIM + d] = 0.03f * (float) ((i * 5 + d * 3) % 17 - 8);
        // the definition: the max over that block's keys, causally cut at this query's own position
        std::vector<float> gref((size_t) Q * nblk, -INFINITY), gout2(gref);
        for (int i = 0; i < Q; ++i) {
            const int npos_i = P0 + i / NSG + 1;
            for (int b = 0; b < nblk; ++b) {
                float best = -INFINITY;
                bool any = false;
                for (int p = b * BLK; p < (b + 1) * BLK && p < npos; ++p) {
                    if (p >= npos_i) continue;
                    any = true;
                    double sc = 0.0;
                    for (int d = 0; d < DIM; ++d)
                        sc += (double) keys[(size_t) p * DIM + d] * (double) qq[(size_t) i * DIM + d];
                    if ((float) sc > best) best = (float) sc;
                }
                if (any) gref[(size_t) i * nblk + b] = best;
            }
        }
        float *dky = nullptr, *dqy = nullptr, *doy = nullptr;
        if (cudaMalloc((void**) &dky, keys.size() * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &dqy, qq.size() * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &doy, gref.size() * sizeof(float)) != cudaSuccess) { std::printf("no device memory\n"); return 1; }
        cudaMemcpy(dky, keys.data(), keys.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dqy, qq.data(), qq.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(doy, gref.data(), gref.size() * sizeof(float), cudaMemcpyHostToDevice);   // -INFINITY first
        for (const int ks : { 128, 64, 32, 16, 8 }) {
            const int smem = (ks + 32) * DIM * (int) sizeof(float);
            int res = 1;
            if (ks == 128) res = idx_run<DIM, BLK, 128>(dky, dqy, doy, npos, Q, nblk, P0, NSG);
            else if (ks == 64) res = idx_run<DIM, BLK, 64>(dky, dqy, doy, npos, Q, nblk, P0, NSG);
            else if (ks == 32) res = idx_run<DIM, BLK, 32>(dky, dqy, doy, npos, Q, nblk, P0, NSG);
            else if (ks == 16) res = idx_run<DIM, BLK, 16>(dky, dqy, doy, npos, Q, nblk, P0, NSG);
            else if (ks == 8) res = idx_run<DIM, BLK, 8>(dky, dqy, doy, npos, Q, nblk, P0, NSG);
            if (res == 1) { std::printf("  indexer, keys staged %3d at a time (%d B): this card refuses it, skipped\n", ks, smem); continue; }
            cudaMemcpy(gout2.data(), doy, gout2.size() * sizeof(float), cudaMemcpyDeviceToHost);
            double worst = 0.0; bool bad = false;
            for (size_t i = 0; i < gout2.size(); ++i) {
                const bool ri = std::isinf(gref[i]), ro = std::isinf(gout2[i]);
                if (ri != ro) { bad = true; continue; }
                if (ri) continue;   // an untouched cell stays -INFINITY: nothing in that block was visible
                worst = std::max(worst, std::abs((double) gout2[i] - (double) gref[i]));
            }
            char buf[200];
            std::snprintf(buf, sizeof buf, "indexer, keys staged %3d at a time (%d B): per-block max and the causal cut "
                          "(worst difference %.2e)", ks, smem, worst);
            check(res == 0 && !bad && worst < 2e-3, buf);
        }
        check(m3k::idx_stage_keys(128, 128, 65536) == 64, "the indexer stages 64 keys on a 65536 B card (128 would need 81920 B)");
        check(m3k::idx_stage_keys(128, 128, 81920) == 128, "a card with room for 81920 B stages a block in one pass");
        check(m3k::idx_stage_keys(128, 16, 65536) == 16, "16-key blocks need no staging at all");
        check(m3k::fa_tile_k(32, 128, 65536) == 32, "chunk FA takes 32-key tiles on a 65536 B card (64 would need 90112 B)");
        check(m3k::fa_tile_k(32, 128, 90112) == 64, "a card with room for 90112 B keeps the 64-key tile");
        cudaFree(dky); cudaFree(dqy); cudaFree(doy);
    }

    // ---- the chunk FA: one attention row over prefix plus chunk, at each tile the card accepts ---------------
    {
        constexpr int HD = 128, CQ = 32, H = 2, HKV = 1, C = 8, P = 40, CAP = 64;
        std::vector<float> q((size_t) C * H * HD), kvk((size_t) HKV * CAP * HD), kvv((size_t) HKV * CAP * HD);
        std::vector<float> cv((size_t) C * HKV * HD), ck((size_t) C * HKV * HD);
        for (size_t i = 0; i < q.size(); ++i) q[i] = 0.05f * (float) ((int) (i * 13) % 19 - 9);
        for (size_t i = 0; i < kvk.size(); ++i) kvk[i] = 0.04f * (float) ((int) (i * 7) % 17 - 8);
        for (size_t i = 0; i < kvv.size(); ++i) kvv[i] = 0.06f * (float) ((int) (i * 11) % 13 - 6);
        for (size_t i = 0; i < ck.size(); ++i) ck[i] = 0.03f * (float) ((int) (i * 5) % 11 - 5);
        for (size_t i = 0; i < cv.size(); ++i) cv[i] = 0.07f * (float) ((int) (i * 3) % 7 - 3);
        // the definition: chunk row r attends to every prefix position and to chunk positions 0..r
        std::vector<double> refa((size_t) C * H * HD, 0.0);
        for (int h = 0; h < H; ++h) {
            const int hkv = h / (H / HKV);
            for (int r = 0; r < C; ++r) {
                std::vector<double> sc;
                double mx = -1e30;
                for (int p = 0; p < P; ++p) {
                    double s = 0.0;
                    for (int d = 0; d < HD; ++d) s += (double) q[((size_t) r * H + h) * HD + d] * (double) kvk[(size_t) hkv * CAP * HD + (size_t) p * HD + d];
                    s *= 1.0 / std::sqrt((double) HD);
                    sc.push_back(s); if (s > mx) mx = s;
                }
                for (int p = 0; p <= r; ++p) {
                    double s = 0.0;
                    for (int d = 0; d < HD; ++d) s += (double) q[((size_t) r * H + h) * HD + d] * (double) ck[(size_t) p * HD + d];
                    s *= 1.0 / std::sqrt((double) HD);
                    sc.push_back(s); if (s > mx) mx = s;
                }
                double l = 0.0;
                for (size_t i = 0; i < sc.size(); ++i) { sc[i] = std::exp(sc[i] - mx); l += sc[i]; }
                for (int d = 0; d < HD; ++d) {
                    double acc = 0.0;
                    for (int p = 0; p < P; ++p) acc += sc[(size_t) p] * (double) kvv[(size_t) hkv * CAP * HD + (size_t) p * HD + d];
                    for (int p = 0; p <= r; ++p) acc += sc[(size_t) (P + p)] * (double) cv[(size_t) p * HD + d];
                    refa[(size_t) r * H * HD + (size_t) h * HD + d] = acc / l;
                }
            }
        }
        std::vector<float> ckcv(ck.size() + cv.size());   // one device buffer: [chunk K | chunk V]
        std::copy(ck.begin(), ck.end(), ckcv.begin());
        std::copy(cv.begin(), cv.end(), ckcv.begin() + (long) ck.size());
        std::vector<float> outa(q.size(), 0.0f);
        float *dqf = nullptr, *dkf = nullptr, *dvf = nullptr, *dcf = nullptr, *dof = nullptr;
        if (cudaMalloc((void**) &dqf, q.size() * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &dkf, kvk.size() * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &dvf, kvv.size() * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &dcf, ckcv.size() * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &dof, outa.size() * sizeof(float)) != cudaSuccess) { std::printf("no device memory\n"); return 1; }
        cudaMemcpy(dqf, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dkf, kvk.data(), kvk.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dvf, kvv.data(), kvv.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dcf, ckcv.data(), ckcv.size() * sizeof(float), cudaMemcpyHostToDevice);
        for (const int tk : { 64, 32, 16, 8 }) {
            const int smem = (CQ * HD + 2 * tk * HD + CQ * tk) * (int) sizeof(float);
            std::fill(outa.begin(), outa.end(), 9.0f);
            cudaMemcpy(dof, outa.data(), outa.size() * sizeof(float), cudaMemcpyHostToDevice);
            int res = 1;
            if (tk == 64) res = fa_run<CQ, 64, HD>(dqf, dkf, dvf, dcf, dcf + (long) C * HKV * HD, dof, H, HKV, P, C, CAP);
            else if (tk == 32) res = fa_run<CQ, 32, HD>(dqf, dkf, dvf, dcf, dcf + (long) C * HKV * HD, dof, H, HKV, P, C, CAP);
            else if (tk == 16) res = fa_run<CQ, 16, HD>(dqf, dkf, dvf, dcf, dcf + (long) C * HKV * HD, dof, H, HKV, P, C, CAP);
            else if (tk == 8) res = fa_run<CQ, 8, HD>(dqf, dkf, dvf, dcf, dcf + (long) C * HKV * HD, dof, H, HKV, P, C, CAP);
            if (res == 1) { std::printf("  chunk FA, %2d-key tiles (%d B): this card refuses it, skipped\n", tk, smem); continue; }
            cudaMemcpy(outa.data(), dof, outa.size() * sizeof(float), cudaMemcpyDeviceToHost);
            double worst = 0.0;
            for (size_t i = 0; i < outa.size(); ++i) worst = std::max(worst, std::abs((double) outa[i] - refa[i]));
            char buf[200];
            std::snprintf(buf, sizeof buf, "chunk FA, %2d-key tiles (%d B): prefix plus causal chunk (worst difference %.2e)",
                          tk, smem, worst);
            check(res == 0 && worst < 1e-5, buf);
        }
        cudaFree(dqf); cudaFree(dkf); cudaFree(dvf); cudaFree(dcf); cudaFree(dof);
    }

    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout); cudaFree(dsel); cudaFree(dlv);
    std::printf(fails == 0 ? "ALL OK\n" : "%d FAILED\n", fails);
    return fails == 0 ? 0 : 1;
}
