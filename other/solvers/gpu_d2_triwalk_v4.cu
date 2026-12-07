// gpu_d2_triwalk_v4.cu — Colab A100/L4 + Kaggle T4 GPU Full-D2 5/6/7-Op Lateral Rebuild + Shifted-GCD & Exact-Div Oracle!
//
// Upgrades over v2:
//   1. Keeps cudaSetDevice(deviceId) inside GpuOracle::query() & destroy() so BOTH g0 and g1 run cleanly under OpenMP.
//   2. Cross-island shared incumbent broadcast + +180s cascade bonus timer (up to +300s cap per puzzle) whenever ANY chain drops!
//   3. Richer 32-shift oracle: near-K |X-k|, overshoot X*k, exact quotients X/k, target-difference shifts |X - T_other|, and X+k.
//   4. Emits both strictly-shorter unscheduled ValueSets (V blocks) AND verified low-Jaccard equal-length programs (A blocks) to --vset.
//
// Build on Kaggle T4:
//   nvcc -O3 -arch=sm_75 -std=c++20 -Xcompiler -fopenmp -I. gpu_d2_triwalk_v3.cu -o gpu_d2_triwalk_v3

#include <cuda_runtime.h>
#include "gpjw_engine_ts.hpp"
#include <omp.h>
#include <mutex>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        cerr << "CUDA error " << cudaGetErrorString(err) << " at line " << __LINE__ << "\n"; \
        exit(1); \
    } \
} while (0)

__host__ __device__ static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
__host__ __device__ static inline uint64_t mix64_b(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
    return x ^ (x >> 33);
}

#ifndef BLOOM_LOG2
#define BLOOM_LOG2 32
#endif
#ifndef MAX_SHIFTS_CFG
#define MAX_SHIFTS_CFG 32
#endif
static constexpr uint64_t BLOOM_BITS = 1ULL << BLOOM_LOG2;
static constexpr uint64_t BLOOM_MASK = BLOOM_BITS - 1ULL;
static constexpr size_t BLOOM_WORDS = (size_t)(BLOOM_BITS >> 5);
static constexpr int BLOOM_SHIFT2 = 64 - BLOOM_LOG2;
static constexpr int MAX_HITS = 8192;
static inline u64 gcd_u64_host(u64 a, u64 b) { while (b) { u64 t = a % b; a = b; b = t; } return a; }
static constexpr int MAX_SHIFTS = MAX_SHIFTS_CFG;

__device__ static inline void bloom_set(uint32_t* __restrict__ bm, uint64_t v) {
    uint64_t h1 = mix64(v), h2 = mix64_b(v);
    uint64_t b0 = h1 & BLOOM_MASK, b1 = (h1 >> BLOOM_SHIFT2) & BLOOM_MASK;
    uint64_t b2 = h2 & BLOOM_MASK, b3 = (h2 >> BLOOM_SHIFT2) & BLOOM_MASK;
    atomicOr(&bm[(size_t)(b0 >> 5)], 1U << (b0 & 31));
    atomicOr(&bm[(size_t)(b1 >> 5)], 1U << (b1 & 31));
    atomicOr(&bm[(size_t)(b2 >> 5)], 1U << (b2 & 31));
    atomicOr(&bm[(size_t)(b3 >> 5)], 1U << (b3 & 31));
}

__device__ static inline bool bloom_has(const uint32_t* __restrict__ bm, uint64_t v) {
    uint64_t h1 = mix64(v);
    uint64_t b0 = h1 & BLOOM_MASK;
    if (!(bm[(size_t)(b0 >> 5)] & (1U << (b0 & 31)))) return false;
    uint64_t b1 = (h1 >> BLOOM_SHIFT2) & BLOOM_MASK;
    if (!(bm[(size_t)(b1 >> 5)] & (1U << (b1 & 31)))) return false;
    uint64_t h2 = mix64_b(v);
    uint64_t b2 = h2 & BLOOM_MASK;
    if (!(bm[(size_t)(b2 >> 5)] & (1U << (b2 & 31)))) return false;
    uint64_t b3 = (h2 >> BLOOM_SHIFT2) & BLOOM_MASK;
    return (bm[(size_t)(b3 >> 5)] & (1U << (b3 & 31))) != 0;
}

struct Hit {
    int32_t kind; // 0: A*B+-R, 1: d1+-d2=X, 2: d1*d2=X, 3: d1*k+-R=X, 4: d1+-d2=|X+-s| (shifted 6-op!)
    int32_t sidx;
    uint64_t a, b, r;
};

__device__ static inline void push_hit(Hit* hits, int* cnt, int kind, int sidx, uint64_t a, uint64_t b, uint64_t r) {
    if (*cnt >= MAX_HITS) return;
    int p = atomicAdd(cnt, 1);
    if (p < MAX_HITS) hits[p] = {kind, sidx, a, b, r};
}

__device__ static inline int lb_dev(const uint64_t* __restrict__ a, int n, uint64_t x) {
    int lo = 0, hi = n;
    while (lo < hi) { int m = (lo + hi) >> 1; if (a[m] < x) lo = m + 1; else hi = m; }
    return lo;
}

__global__ void k_ins(uint32_t* __restrict__ bm, const uint64_t* __restrict__ arr, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) bloom_set(bm, arr[i]);
}

__global__ void k_d2_bloom(uint32_t* __restrict__ bm, const uint64_t* __restrict__ s1, int nS1, const uint64_t* __restrict__ K, int nK, uint64_t L) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t tot = (uint64_t)nS1 * (uint64_t)nK;
    if (idx >= tot) return;
    int i = (int)(idx / nK), j = (int)(idx - (uint64_t)i * nK);
    uint64_t u = s1[i], k = K[j];
    if (k <= L - u) bloom_set(bm, u + k);
    if (u > k) { bloom_set(bm, u - k); if (k > 1ULL && (u % k) == 0ULL) bloom_set(bm, u / k); }
    else if (k > u) { bloom_set(bm, k - u); if (u > 1ULL && (k % u) == 0ULL) bloom_set(bm, k / u); }
    if (u > 1ULL && k > 1ULL && k <= L / u) bloom_set(bm, u * k);
}

__global__ void k_probe_abr(
    const uint32_t* __restrict__ bm, const uint64_t* __restrict__ all, int nAll,
    uint64_t X, uint64_t L, Hit* __restrict__ hits, int* __restrict__ hcnt
) {
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= nAll || *hcnt >= MAX_HITS) return;
    uint64_t B = all[bi];
    if (B < 2ULL || B > X) return;
    int c = lb_dev(all, nAll, X / B);
    for (int d = -3; d <= 3; d++) {
        int ix = c + d; if (ix < 0 || ix >= nAll) continue;
        uint64_t A = all[ix]; if (A < 2ULL || A > L / B) continue;
        uint64_t P = A * B;
        if (P == X) { push_hit(hits, hcnt, 0, 0, A, B, 0ULL); continue; }
        uint64_t R = P > X ? P - X : X - P;
        if (R != X && bloom_has(bm, R)) push_hit(hits, hcnt, 0, 0, A, B, R);
    }
}

__global__ void k_probe_d2(
    const uint32_t* __restrict__ bm,
    const uint64_t* __restrict__ s1, int nS1,
    const uint64_t* __restrict__ K, int nK,
    uint64_t X, const uint64_t* __restrict__ shifts, int nSh,
    uint64_t L, bool do6op,
    Hit* __restrict__ hits, int* __restrict__ hcnt
) {
    __shared__ uint64_t sK[512];
    __shared__ uint64_t sG[MAX_SHIFTS];
    for (int i = threadIdx.x; i < nK; i += blockDim.x) sK[i] = K[i];
    if (threadIdx.x < nSh) sG[threadIdx.x] = shifts[threadIdx.x];
    __syncthreads();

    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t tot = (uint64_t)nS1 * (uint64_t)nK;
    if (idx >= tot || *hcnt >= MAX_HITS) return;
    int i = (int)(idx / nK), j = (int)(idx - (uint64_t)i * nK);
    uint64_t u = s1[i], k = sK[j];

    uint64_t ds[4]; int nd = 0;
    if (k <= L - u) ds[nd++] = u + k;
    if (u > k) { ds[nd++] = u - k; if (k > 1ULL && (u % k) == 0ULL) ds[nd++] = u / k; }
    else if (k > u) { ds[nd++] = k - u; if (u > 1ULL && (k % u) == 0ULL) ds[nd++] = k / u; }
    if (u > 1ULL && k > 1ULL && k <= L / u) ds[nd++] = u * k;

    for (int m = 0; m < nd; m++) {
        uint64_t d1 = ds[m];
        if (d1 == X) continue;
        // 5-op: d1 +- d2 = X
        if (d1 < X) {
            uint64_t d2 = X - d1;
            if (d2 >= d1 && bloom_has(bm, d2)) push_hit(hits, hcnt, 1, 0, d1, d2, 0ULL);
        } else {
            uint64_t d2 = d1 - X;
            if (bloom_has(bm, d2)) push_hit(hits, hcnt, 1, 0, d1, d2, 1ULL);
        }
        // 5-op: d1 * d2 = X
        if (d1 > 1ULL && d1 < X && (X % d1) == 0ULL) {
            uint64_t d2 = X / d1;
            if (d2 >= d1 && bloom_has(bm, d2)) push_hit(hits, hcnt, 2, 0, d1, d2, 0ULL);
        }
        if (do6op) {
            // 6-op: d1 * kv +- R = X
            if (d1 > 1ULL && d1 <= X) {
                uint64_t q = X / d1;
                int lo = 0, hi = nK;
                while (lo < hi) { int mid = (lo + hi) >> 1; if (sK[mid] < q) lo = mid + 1; else hi = mid; }
                for (int d = -1; d <= 0; d++) {
                    int ix = lo + d; if (ix < 0 || ix >= nK) continue;
                    uint64_t kv = sK[ix]; if (kv < 2ULL || kv > L / d1) continue;
                    uint64_t P = d1 * kv;
                    if (P == X) { push_hit(hits, hcnt, 3, 0, d1, kv, 0ULL); continue; }
                    uint64_t R = P > X ? P - X : X - P;
                    if (R != X && bloom_has(bm, R)) push_hit(hits, hcnt, 3, 0, d1, kv, R);
                }
            }
            // 6-op: shifted/overshoot/div/tdiff G = d1 +- d2 (nSh <= 32!)
            for (int si = 0; si < nSh; si++) {
                uint64_t G = sG[si];
                if (d1 == G) continue;
                if (d1 < G) {
                    uint64_t d2 = G - d1;
                    if (d2 >= d1 && bloom_has(bm, d2)) push_hit(hits, hcnt, 4, si, d1, d2, 0ULL);
                } else {
                    uint64_t d2 = d1 - G;
                    if (bloom_has(bm, d2)) push_hit(hits, hcnt, 4, si, d1, d2, 1ULL);
                }
            }
        }
    }
}

struct FlatSet64 {
    vector<u64> tab; u64 mask = 0;
    void init(size_t want) { size_t sz = 256; while (sz < want * 2 + 64) sz <<= 1; tab.assign(sz, 0ULL); mask = sz - 1; }
    inline bool insert(u64 k) { if (!k) return false; size_t p = mix64(k) & mask; while (true) { u64 c = tab[p]; if (!c) { tab[p] = k; return true; } if (c == k) return false; p = (p + 1) & mask; } }
    inline bool has(u64 k) const { if (!k) return false; size_t p = mix64(k) & mask; while (true) { u64 c = tab[p]; if (!c) return false; if (c == k) return true; p = (p + 1) & mask; } }
};

struct S1Index {
    u64 L = 0; vector<u64> K, s1, all; FlatSet64 kset, s1set;
    void build(const vector<u64>& Kin, u64 lim) {
        L = lim; K = Kin; sort(K.begin(), K.end()); K.erase(unique(K.begin(), K.end()), K.end());
        kset.init(K.size() + 16); for (u64 v : K) kset.insert(v);
        size_t est = K.size() * K.size() * 2 + 128; s1set.init(est); s1.clear(); s1.reserve(est);
        auto push = [&](u64 v) { if (v < 1ULL || v > L || kset.has(v)) return; if (s1set.insert(v)) s1.push_back(v); };
        if (!K.empty()) push(1ULL);
        for (size_t i = 0; i < K.size(); i++) {
            u64 a = K[i], la = (a > 1ULL) ? (L / a) : 0ULL;
            for (size_t j = i; j < K.size(); j++) {
                u64 b = K[j];
                if (b <= L - a) push(a + b);
                if (b > a) { push(b - a); if (a > 1ULL && (b % a) == 0ULL) push(b / a); }
                if (a > 1ULL && b > 1ULL && b <= la) push(a * b);
            }
        }
        sort(s1.begin(), s1.end());
        all.clear(); all.reserve(K.size() + s1.size());
        merge(K.begin(), K.end(), s1.begin(), s1.end(), back_inserter(all));
    }
    inline bool inK(u64 v) const { return kset.has(v); }
    inline bool inAll(u64 v) const { return kset.has(v) || s1set.has(v); }
    inline u64 findD2(u64 X) const {
        if (X < 1ULL || X > L) return 0ULL;
        for (u64 k : K) {
            if (X > k && s1set.has(X - k)) return X - k;
            if (k > X && s1set.has(k - X)) return k - X;
            if (X <= L - k && s1set.has(X + k)) return X + k;
            if (k > 1ULL) {
                if ((X % k) == 0ULL && s1set.has(X / k)) return X / k;
                if (k > X && (k % X) == 0ULL && s1set.has(k / X)) return k / X;
                if (X <= L / k && s1set.has(X * k)) return X * k;
            }
        }
        return 0ULL;
    }
};

struct GpuOracle {
    mutex mtx;
    int deviceId = 0;
    uint32_t* d_bloom = nullptr;
    uint64_t *d_K = nullptr, *d_S1 = nullptr, *d_all = nullptr, *d_sh = nullptr;
    Hit* d_hits = nullptr; int* d_hcnt = nullptr;
    size_t capS1 = 0;

    void init(int dev = 0) {
        deviceId = dev;
        CUDA_CHECK(cudaSetDevice(deviceId));
        CUDA_CHECK(cudaMalloc(&d_bloom, BLOOM_WORDS * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_K, 512 * sizeof(uint64_t)));
        capS1 = 262144;
        CUDA_CHECK(cudaMalloc(&d_S1, capS1 * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_all, (capS1 + 512) * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_sh, MAX_SHIFTS * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_hits, MAX_HITS * sizeof(Hit)));
        CUDA_CHECK(cudaMalloc(&d_hcnt, sizeof(int)));
    }
    vector<Hit> query(const S1Index& idx, u64 X, const vector<u64>& shifts, bool do6op) {
        lock_guard<mutex> lk(mtx);
        CUDA_CHECK(cudaSetDevice(deviceId));
        int nK = (int)idx.K.size(), nS1 = (int)idx.s1.size(), nAll = (int)idx.all.size(), nSh = min((int)shifts.size(), MAX_SHIFTS);
        if ((size_t)nS1 + 16 > capS1) {
            capS1 = (size_t)nS1 * 2 + 64;
            CUDA_CHECK(cudaFree(d_S1)); CUDA_CHECK(cudaFree(d_all));
            CUDA_CHECK(cudaMalloc(&d_S1, capS1 * sizeof(uint64_t)));
            CUDA_CHECK(cudaMalloc(&d_all, (capS1 + 512) * sizeof(uint64_t)));
        }
        CUDA_CHECK(cudaMemset(d_bloom, 0, BLOOM_WORDS * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_hcnt, 0, sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_K, idx.K.data(), nK * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_S1, idx.s1.data(), nS1 * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_all, idx.all.data(), nAll * sizeof(uint64_t), cudaMemcpyHostToDevice));
        if (nSh > 0) CUDA_CHECK(cudaMemcpy(d_sh, shifts.data(), nSh * sizeof(uint64_t), cudaMemcpyHostToDevice));

        int blk = 256;
        k_ins<<<(nAll + blk - 1) / blk, blk>>>(d_bloom, d_all, nAll);
        uint64_t tot = (uint64_t)nS1 * (uint64_t)nK;
        if (tot > 0) {
            k_d2_bloom<<<(unsigned int)((tot + blk - 1) / blk), blk>>>(d_bloom, d_S1, nS1, d_K, nK, idx.L);
        }
        k_probe_abr<<<(nAll + blk - 1) / blk, blk>>>(d_bloom, d_all, nAll, X, idx.L, d_hits, d_hcnt);
        if (tot > 0) {
            k_probe_d2<<<(unsigned int)((tot + blk - 1) / blk), blk>>>(d_bloom, d_S1, nS1, d_K, nK, X, d_sh, nSh, idx.L, do6op, d_hits, d_hcnt);
        }

        int hc = 0; CUDA_CHECK(cudaMemcpy(&hc, d_hcnt, sizeof(int), cudaMemcpyDeviceToHost));
        hc = min(hc, MAX_HITS);
        vector<Hit> out(hc);
        if (hc > 0) CUDA_CHECK(cudaMemcpy(out.data(), d_hits, hc * sizeof(Hit), cudaMemcpyDeviceToHost));
        return out;
    }
    void destroy() {
        CUDA_CHECK(cudaSetDevice(deviceId));
        cudaFree(d_bloom); cudaFree(d_K); cudaFree(d_S1); cudaFree(d_all);
        cudaFree(d_sh); cudaFree(d_hits); cudaFree(d_hcnt);
    }
};

static int gpuRebuildMove(Engine& E, GpuOracle& gpu, int slack) {
    vector<int> tCands, hCands;
    for (int i = 0; i < E.nal; i++) {
        int s = E.al[i];
        if (E.fre(s)) continue;
        if (E.isT[s]) tCands.push_back(s);
        else hCands.push_back(s);
    }
    bool pickHub = (!hCands.empty() && E.rng(10) < 3);
    const vector<int>& cands = pickHub ? hCands : (tCands.empty() ? hCands : tCands);
    if (cands.empty()) return 0;
    int bestX = -1, bestF = 0;
    vector<int> bestRm;
    for (int tr = 0; tr < 6; tr++) {
        int x = cands[E.rng(cands.size())];
        vector<int> Rm; vector<pair<int, int>> undo; vector<int> qu;
        E.freeX = x;
        auto pushT = [&](int t) { if (t < 0) return; int m[3] = {E.ta[t], E.tb[t], E.tc[t]}; for (int y : m) if (y != x) qu.push_back(y); };
        pushT(E.sup[x]);
        while (!qu.empty() && Rm.size() < 9) {
            int j = E.rng(qu.size()), r = qu[j]; qu[j] = qu.back(); qu.pop_back();
            if (E.gone[r] || !E.removable(r)) continue;
            if (E.tryRemove(r)) {
                for (auto& [y, t] : E.ns) { undo.push_back({y, E.sup[y]}); pushT(E.sup[y]); E.sup[y] = t; }
                pushT(E.sup[r]); E.gone[r] = E.lost[r] = true; Rm.push_back(r);
            }
        }
        for (size_t i = undo.size(); i-- > 0;) E.sup[undo[i].first] = undo[i].second;
        for (int r : Rm) E.gone[r] = E.lost[r] = false;
        E.freeX = -1;
        if ((int)Rm.size() > bestF) { bestF = (int)Rm.size(); bestX = x; bestRm = move(Rm); }
    }
    if (bestX < 0 || bestF < 3) return 0;

    int x = bestX; u64 X = E.val[x];
    unordered_set<u64> rmSet;
    for (int r : bestRm) { E.gone[r] = true; rmSet.insert(E.val[r]); }
    memcpy(E.rem_, E.tx, sizeof(int16_t) * E.tHigh);
    memset(E.tk, 0, E.tHigh); memset(E.vis, 0, sizeof E.vis);
    int qh = 0, qt = 0;
    for (int s : E.startSlots) { E.vis[s] = true; E.que[qt++] = s; }
    if (E.one >= 0 && !E.vis[E.one] && !E.gone[E.one] && E.one != x) { E.vis[E.one] = true; E.que[qt++] = E.one; }
    while (qh < qt) {
        int v = E.que[qh++];
        for (int t : E.inc[v]) {
            int th;
            if (E.ta[t] == E.tb[t]) { if (E.ta[t] != v) continue; th = E.tc[t]; }
            else { E.rem_[t] ^= v; if (++E.tk[t] != 2) continue; th = E.rem_[t]; }
            if (!E.vis[th] && th != x && !E.gone[th]) { E.vis[th] = true; E.que[qt++] = th; }
        }
    }
    vector<u64> K; K.reserve(qt);
    vector<u64> liveOtherTargets;
    for (int i = 0; i < qt; i++) {
        int sl = E.que[i];
        K.push_back(E.val[sl]);
        if (E.isT[sl] && sl != x) liveOtherTargets.push_back(E.val[sl]);
    }
    for (int r : bestRm) E.gone[r] = false;

    S1Index idx; idx.build(K, E.L);
    vector<u64> shifts;
    unordered_set<u64> seenSh;
    auto pushShift = [&](u64 g) {
        if (g >= 2ULL && g <= E.L && g != X && !idx.inK(g) && seenSh.insert(g).second) shifts.push_back(g);
    };
    auto it = lower_bound(idx.K.begin(), idx.K.end(), X);
    vector<pair<u64, u64>> nearK;
    for (int d = -12; d <= 11; d++) {
        ll ix = (ll)(it - idx.K.begin()) + d;
        if (ix >= 0 && ix < (ll)idx.K.size() && idx.K[ix] != X) {
            u64 g = idx.K[ix] > X ? idx.K[ix] - X : X - idx.K[ix];
            if (g >= 2ULL && g <= E.L) nearK.push_back({g, idx.K[ix]});
        }
    }
    // Also expand nearK up to all k in K when MAX_SHIFTS >= 64 (Viktor MD17 7-op coverage)
    if (MAX_SHIFTS >= 64) {
        nearK.clear();
        for (u64 kv : idx.K) {
            if (kv != X) {
                u64 g = kv > X ? kv - X : X - kv;
                if (g >= 2ULL && g <= E.L) nearK.push_back({g, kv});
            }
        }
    }
    const size_t maxNear = (MAX_SHIFTS >= 80) ? 40 : (MAX_SHIFTS > 32) ? 22 : 14;
    const int maxOv = (MAX_SHIFTS >= 80) ? 20 : (MAX_SHIFTS > 32) ? 12 : 8;
    const int maxQuot = (MAX_SHIFTS >= 80) ? 10 : (MAX_SHIFTS > 32) ? 6 : 4;
    const int maxTd = (MAX_SHIFTS >= 80) ? 12 : (MAX_SHIFTS > 32) ? 6 : 4;

    sort(nearK.begin(), nearK.end());
    for (size_t i = 0; i < nearK.size() && shifts.size() < maxNear; i++) pushShift(nearK[i].first);

    // Overshoot multiples X * k (exact division shortcut: (d1 +- d2) / k = X)
    int ovCnt = 0;
    for (u64 kv : idx.K) {
        if (kv >= 2ULL && X <= E.L / kv) {
            pushShift(X * kv);
            if (++ovCnt >= maxOv) break;
        }
    }
    // Exact quotients X / k & k / X
    int qCnt = 0;
    for (u64 kv : idx.K) {
        if (kv >= 2ULL && kv < X && (X % kv) == 0ULL) {
            pushShift(X / kv);
            if (++qCnt >= maxQuot) break;
        }
    }
    // Target-difference & Shifted-GCD shifts with live other targets in K
    int tdCnt = 0;
    for (u64 tv : liveOtherTargets) {
        u64 g = tv > X ? tv - X : X - tv;
        if (g >= 2ULL && g <= E.L) {
            size_t before = shifts.size();
            pushShift(g);
            u64 gg = gcd_u64_host(X, tv);
            if (gg >= 2ULL && gg < X) pushShift(gg);
            if (shifts.size() > before && ++tdCnt >= maxTd) break;
        }
    }
    // Fill remaining up to MAX_SHIFTS with smallest X + k
    for (u64 kv : idx.K) {
        if (shifts.size() >= (size_t)MAX_SHIFTS) break;
        if (X <= E.L - kv) pushShift(X + kv);
    }

    int lim = bestF + slack;
    bool do6op = (lim >= 5);
    auto ghits = gpu.query(idx, X, shifts, do6op);

    vector<u64> bestNew;
    int bestCost = lim + 1;
    int ties = 0;

    auto offer = [&](vector<u64> raw) {
        vector<u64> clean;
        int newNotOld = 0;
        for (u64 v : raw) {
            if (v < 1ULL || v > E.L || v == X || idx.inK(v)) continue;
            int sl = E.look(v);
            if (sl >= 0 && !rmSet.count(v)) return;
            if (find(clean.begin(), clean.end(), v) == clean.end()) {
                clean.push_back(v);
                if (!rmSet.count(v)) newNotOld++;
            }
        }
        int c = (int)clean.size();
        if (c > lim || c > bestCost) return;
        if (c >= bestF && newNotOld == 0) return;
        if (c < bestCost) { bestCost = c; ties = 1; bestNew = move(clean); }
        else if (E.rng(++ties) == 0) { bestNew = move(clean); }
    };

    for (const auto& h : ghits) {
        if (h.kind == 0) {
            u64 A = h.a, B = h.b, R = h.r, P = A * B;
            if (R == 0ULL) offer({A, B});
            else if (idx.inAll(R)) offer({A, B, R, P});
            else { u64 u = idx.findD2(R); if (u) offer({A, B, u, R, P}); }
        } else if (h.kind == 1 || h.kind == 2) {
            u64 d1 = h.a, d2 = h.b;
            u64 u1 = idx.inAll(d1) ? 0ULL : idx.findD2(d1); if (!idx.inAll(d1) && !u1) continue;
            u64 u2 = idx.inAll(d2) ? 0ULL : idx.findD2(d2); if (!idx.inAll(d2) && !u2) continue;
            vector<u64> nv; if (u1) nv.push_back(u1); nv.push_back(d1); if (u2) nv.push_back(u2); nv.push_back(d2);
            offer(move(nv));
        } else if (h.kind == 3) {
            u64 d1 = h.a, kv = h.b, R = h.r;
            u64 u1 = idx.inAll(d1) ? 0ULL : idx.findD2(d1); if (!idx.inAll(d1) && !u1) continue;
            u64 P = d1 * kv;
            if (R == 0ULL) { vector<u64> nv; if (u1) nv.push_back(u1); nv.push_back(d1); offer(move(nv)); }
            else {
                u64 u2 = idx.inAll(R) ? 0ULL : idx.findD2(R); if (!idx.inAll(R) && !u2) continue;
                vector<u64> nv; if (u1) nv.push_back(u1); nv.push_back(d1); if (u2) nv.push_back(u2); nv.push_back(R); nv.push_back(P);
                offer(move(nv));
            }
        } else if (h.kind == 4) {
            u64 G = shifts[h.sidx], d1 = h.a, d2 = h.b;
            u64 u1 = idx.inAll(d1) ? 0ULL : idx.findD2(d1); if (!idx.inAll(d1) && !u1) continue;
            u64 u2 = idx.inAll(d2) ? 0ULL : idx.findD2(d2); if (!idx.inAll(d2) && !u2) continue;
            vector<u64> nv; if (u1) nv.push_back(u1); nv.push_back(d1); if (u2) nv.push_back(u2); nv.push_back(d2); nv.push_back(G);
            offer(move(nv));
        }
    }

    if (bestCost > lim) return 0;

    vector<u64> prevSet = E.curSet();
    int prevCost = E.cost();
    vector<u64> nextSet;
    for (u64 v : prevSet) if (!rmSet.count(v)) nextSet.push_back(v);
    for (u64 v : bestNew) if (find(nextSet.begin(), nextSet.end(), v) == nextSet.end()) nextSet.push_back(v);

    E.loadSet(nextSet);
    if (!E.closureOK(-1)) { E.loadSet(prevSet); return 0; }
    E.pruneAll(-1);
    int newCost = E.cost();
    if (newCost > prevCost + slack) { E.loadSet(prevSet); return 0; }
    E.onState();
    return (newCost < prevCost) ? 2 : 1;
}

static double jaccard(vector<u64> a, vector<u64> b) {
    sort(a.begin(), a.end()); sort(b.begin(), b.end());
    size_t i = 0, j = 0, inter = 0;
    while (i < a.size() && j < b.size()) { if (a[i] == b[j]) { inter++; i++; j++; } else if (a[i] < b[j]) i++; else j++; }
    size_t uni = a.size() + b.size() - inter;
    return uni ? (double)inter / (double)uni : 1.0;
}

static vector<u64> extractValueSet(const Puzzle& p, const vector<array<int, 4>>& prog) {
    vector<u64> regs(p.regs, 0), S;
    for (int i = 0; i < (int)p.start.size(); i++) regs[i] = p.start[i];
    set<u64> seen(p.start.begin(), p.start.end());
    for (const auto& x : prog) {
        u64 a = regs[x[1]], b = regs[x[2]];
        u64 r = x[0] == '+' ? a + b : x[0] == '-' ? a - b : x[0] == '*' ? a * b : (b ? a / b : 0);
        regs[x[3]] = r;
        if (seen.insert(r).second) S.push_back(r);
    }
    return S;
}

int main(int argc, char** argv) {
    string inPath, outPath, vsetPath = "/kaggle/working/gputw_vsets.txt";
    double tper = 175.0; int chains = 3; int gpuId = 0; u64 baseSeed = 49200;
    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        if (a == "--in") inPath = argv[++i];
        else if (a == "--out") outPath = argv[++i];
        else if (a == "--vset") vsetPath = argv[++i];
        else if (a == "--time") tper = atof(argv[++i]);
        else if (a == "--chains") chains = atoi(argv[++i]);
        else if (a == "--gpu") gpuId = atoi(argv[++i]);
        else if (a == "--seed") baseSeed = atoll(argv[++i]);
    }
    CUDA_CHECK(cudaSetDevice(gpuId));
    GpuOracle gpu; gpu.init(gpuId);
    ifstream fin(inPath); ofstream fout(outPath); ofstream fv(vsetPath);
    Puzzle p; int wins = 0, totalSaved = 0, vsetWins = 0, altEmitted = 0; double tAll = now();

    while (readPuzzle(fin, p)) {
        double tp0 = now();
        int initLen = (int)p.prog.size();
        vector<u64> S0 = extractValueSet(p, p.prog);
        vector<vector<u64>> startSets;
        startSets.push_back(S0);
        for (const auto& ap : p.alts) {
            if ((int)ap.size() > initLen + 4) continue;
            if (!verifyProgram(p, ap)) continue;
            vector<u64> sa = extractValueSet(p, ap);
            if (!sa.empty()) startSets.push_back(std::move(sa));
        }

        mutex bestMtx;
        int sharedBestLen = initLen;
        vector<array<int, 4>> bestProg;
        vector<u64> sharedBestSet = S0;
        double deadline = tp0 + tper;
        const double maxDeadline = tp0 + tper + 300.0;

        int bestVSetLen = initLen;
        vector<u64> bestVSet;
        vector<vector<array<int, 4>>> equalAlts;
        double bestAltJ = 0.82;
        long long totGpuCalls = 0, totGpuAcc = 0, totGpuDrops = 0;
        double minJ = 1.0;

        #pragma omp parallel for num_threads(chains) schedule(static)
        for (int ci = 0; ci < chains; ci++) {
            auto E = make_unique<Engine>(p);
            E->rng.s = mix64(baseSeed ^ ((u64)gpuId * 1315423911ULL) ^ ((u64)ci * 0x9E3779B97F4A7C15ULL) ^ hash<string>{}(p.id));
            for (int k = 0; k < 7; k++) E->rng.next();
            E->T = 0.22 + 0.03 * (ci % 4);
            E->cap = 3 + (ci % 3);
            E->rbFrac = 0.25; E->deepP = 0.35; E->big = 0.15 * (ci % 3);
            const vector<u64>& initSet = (ci == 0 || startSets.size() == 1) ? S0 : startSets[1 + ((ci - 1) % (startSets.size() - 1))];
            E->best = initLen; E->bestProg = p.prog; E->bestSet = S0;
            E->loadSet(initSet);
            if (!E->closureOK(-1)) { E->loadSet(S0); if (!E->closureOK(-1)) continue; }
            E->pruneAll(-1);

            long long lCalls = 0, lAcc = 0, lDrops = 0;
            int lMinVS = E->cost(); vector<u64> lMinVSet = E->curSet();
            double lMinJ = 1.0;
            double lastAltCheck = now();

            auto broadcastIfBetter = [&](const vector<array<int, 4>>& candProg, const vector<u64>& candOrdSet) {
                lock_guard<mutex> lk(bestMtx);
                int clen = (int)candProg.size();
                if (clen < sharedBestLen) {
                    sharedBestLen = clen;
                    bestProg = candProg;
                    sharedBestSet = candOrdSet;
                    double bonus = now() + 180.0;
                    if (bonus > deadline) deadline = min(maxDeadline, bonus);
                    cerr << "  [CASCADE g" << gpuId << " c" << ci << "] " << p.id << " -> " << sharedBestLen
                         << " (saved " << (initLen - sharedBestLen) << ", +cascade dt)\n";
                }
            };

            while (true) {
                {
                    lock_guard<mutex> lk(bestMtx);
                    if (now() >= deadline) break;
                    if (sharedBestLen < E->best) {
                        E->best = sharedBestLen;
                        E->bestProg = bestProg;
                        E->bestSet = sharedBestSet;
                    }
                }
                int savedCap = E->cap;
                E->cap = max(E->cap, 4);
                E->run(0.25, 9999.0);
                E->cap = savedCap;
                if (E->cost() < lMinVS) {
                    lMinVS = E->cost(); lMinVSet = E->curSet();
                    if (E->cost() < E->best) {
                        vector<array<int, 4>> o;
                        if (E->schedule(o, 12, 160000) && verifyProgram(p, o)) {
                            E->best = (int)o.size(); E->bestProg = o; E->bestSet = E->orderedSet();
                            broadcastIfBetter(E->bestProg, E->bestSet);
                        }
                    }
                }

                int sl = (E->cost() <= E->best + 1 && E->rng(6) == 0) ? 1 : 0;
                lCalls++;
                int res = gpuRebuildMove(*E, gpu, sl);
                if (res >= 1) { lAcc++; if (res == 2) lDrops++; }
                if (E->cost() < lMinVS) {
                    lMinVS = E->cost(); lMinVSet = E->curSet();
                    if (E->cost() < E->best) {
                        vector<array<int, 4>> o;
                        if (E->schedule(o, 12, 160000) && verifyProgram(p, o)) {
                            E->best = (int)o.size(); E->bestProg = o; E->bestSet = E->orderedSet();
                            broadcastIfBetter(E->bestProg, E->bestSet);
                        }
                    }
                }
                double curJ = jaccard(S0, E->curSet());
                lMinJ = min(lMinJ, curJ);
                if (E->cost() <= initLen && curJ < bestAltJ && (now() - lastAltCheck) > 8.0) {
                    lastAltCheck = now();
                    vector<array<int, 4>> oalt;
                    if (E->schedule(oalt, 4, 40000) && (int)oalt.size() <= initLen && verifyProgram(p, oalt)) {
                        if ((int)oalt.size() < E->best) {
                            E->best = (int)oalt.size(); E->bestProg = oalt; E->bestSet = E->orderedSet();
                            broadcastIfBetter(E->bestProg, E->bestSet);
                        }
                        lock_guard<mutex> lk(bestMtx);
                        if (equalAlts.size() < 2) equalAlts.push_back(std::move(oalt));
                    }
                }

                int curBestLen;
                vector<u64> curShared;
                {
                    lock_guard<mutex> lk(bestMtx);
                    curBestLen = sharedBestLen;
                    curShared = sharedBestSet;
                }
                if (E->cost() > curBestLen + 6) {
                    const vector<u64>& rst = (E->rng(2) == 0) ? curShared : initSet;
                    E->loadSet(rst);
                }
            }
            #pragma omp critical
            {
                totGpuCalls += lCalls; totGpuAcc += lAcc; totGpuDrops += lDrops;
                minJ = min(minJ, lMinJ);
                if (lMinVS < bestVSetLen) { bestVSetLen = lMinVS; bestVSet = lMinVSet; }
            }
        }

        if (sharedBestLen >= initLen && bestVSetLen < initLen && !bestVSet.empty()) {
            auto E2 = make_unique<Engine>(p);
            E2->rng.s = mix64(baseSeed ^ 0x55555555ULL ^ hash<string>{}(p.id));
            E2->loadSet(bestVSet);
            if (E2->closureOK(-1)) {
                vector<array<int, 4>> o;
                if (E2->schedule(o, 16, 250000) && (int)o.size() < sharedBestLen && verifyProgram(p, o)) {
                    sharedBestLen = (int)o.size();
                    bestProg = std::move(o);
                }
            }
        }
        cerr << "[GPUTW4 g" << gpuId << "] " << p.id << " " << initLen << " -> sched=" << sharedBestLen << " vset=" << bestVSetLen
             << " | gpu=" << totGpuCalls << " acc=" << totGpuAcc << " drop=" << totGpuDrops
             << " minJ=" << fixed << setprecision(3) << minJ << " dt=" << setprecision(1) << (now() - tp0) << "s\n";
        if (sharedBestLen < initLen && !bestProg.empty() && verifyProgram(p, bestProg)) {
            wins++; totalSaved += (initLen - sharedBestLen);
            fout << "R " << p.id << " " << initLen << " " << sharedBestLen << "\n";
            for (auto& x : bestProg) fout << (char)x[0] << " " << x[1] << " " << x[2] << " " << x[3] << "\n";
            fout.flush();
        } else if (bestVSetLen < initLen && !bestVSet.empty()) {
            vsetWins++;
            fv << "V " << p.id << " " << initLen << " " << bestVSetLen;
            for (u64 v : bestVSet) fv << " " << v;
            fv << "\n"; fv.flush();
        }
        for (const auto& ap : equalAlts) {
            if ((int)ap.size() <= initLen && verifyProgram(p, ap)) {
                altEmitted++;
                fv << "A " << p.id << " " << ap.size() << "\n";
                for (auto& x : ap) fv << (char)x[0] << " " << x[1] << " " << x[2] << " " << x[3] << "\n";
                fv.flush();
            }
        }
    }
    gpu.destroy();
    cerr << "=== GPU_D2_TRIWALK_V4 SUMMARY wins=" << wins << " saved=" << totalSaved
         << " vsetWins=" << vsetWins << " alts=" << altEmitted
         << " dt=" << fixed << setprecision(1) << (now() - tAll) << "s ===\n";
    return 0;
}
