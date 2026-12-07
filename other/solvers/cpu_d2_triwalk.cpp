// cpu_d2_triwalk.cpp — Multi-Island Live gpjw Value-Set Walk + OpenMP CPU Full-D2 5/6/7-Op Bloom Lateral Rebuild
//
// Ports our #1 GPU D2 Triwalk v3 engine to 4-32 vCPU servers with:
//   1. Fast 32 MiB Bloom filter (BLOOM_LOG2=28, 2 bits/word -> zero cache thrash, ~0.01% FP on 2.5M D2 entries).
//   2. Expanded 128-shift 6/7-op oracle (all near-K |X-k|, overshoot X*k exact-div, quotients X/k, target diffs |X-T_other|, X+k).
//   3. Cross-island shared incumbent broadcast + +150s cascade bonus timer whenever any chain drops.
//   4. Exact gpjw Engine::schedule() verification and V/A emission to --vset.
//
// Build on Linux x86_64:
//   g++ -O3 -march=native -std=c++20 -fopenmp -I. cpu_d2_triwalk.cpp -o cpu_d2_triwalk

#include "gpjw_engine_ts.hpp"
#include <atomic>
#include <mutex>
#include <omp.h>

#ifndef CPU_BLOOM_LOG2
#define CPU_BLOOM_LOG2 28
#endif
static constexpr uint64_t BLOOM_BITS = 1ULL << CPU_BLOOM_LOG2;
static constexpr uint64_t BLOOM_MASK = BLOOM_BITS - 1ULL;
static constexpr size_t BLOOM_WORDS64 = (size_t)(BLOOM_BITS >> 6);
static constexpr int BLOOM_SHIFT2 = 64 - CPU_BLOOM_LOG2;
static constexpr int MAX_CPU_HITS = 2048;

static inline uint64_t mix64_c(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static inline uint64_t mix64_d(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
    return x ^ (x >> 33);
}

struct Hit {
    int32_t kind; // 0: A*B+-R, 1: d1+-d2=X, 2: d1*d2=X, 3: d1*k+-R=X, 4: d1+-d2=G (shifted 6/7-op)
    int32_t sidx;
    uint64_t a, b, r;
};

struct FlatSet64 {
    vector<u64> tab; u64 mask = 0;
    void init(size_t want) {
        size_t sz = 256;
        while (sz < want * 2 + 64) sz <<= 1;
        tab.assign(sz, 0ULL);
        mask = sz - 1;
    }
    inline bool insert(u64 k) {
        if (!k) return false;
        size_t p = mix64_c(k) & mask;
        while (true) {
            u64 c = tab[p];
            if (!c) { tab[p] = k; return true; }
            if (c == k) return false;
            p = (p + 1) & mask;
        }
    }
    inline bool has(u64 k) const {
        if (!k) return false;
        size_t p = mix64_c(k) & mask;
        while (true) {
            u64 c = tab[p];
            if (!c) return false;
            if (c == k) return true;
            p = (p + 1) & mask;
        }
    }
};

struct S1Index {
    u64 L = 0;
    vector<u64> K, s1, all;
    FlatSet64 kset, s1set;

    void build(const vector<u64>& Kin, u64 lim) {
        L = lim;
        K = Kin;
        sort(K.begin(), K.end());
        K.erase(unique(K.begin(), K.end()), K.end());
        kset.init(K.size() + 16);
        for (u64 v : K) kset.insert(v);
        size_t est = K.size() * K.size() * 2 + 128;
        s1set.init(est);
        s1.clear();
        s1.reserve(est);
        auto push = [&](u64 v) {
            if (v < 1ULL || v > L || kset.has(v)) return;
            if (s1set.insert(v)) s1.push_back(v);
        };
        if (!K.empty()) push(1ULL);
        for (size_t i = 0; i < K.size(); i++) {
            u64 a = K[i], la = (a > 1ULL) ? (L / a) : 0ULL;
            for (size_t j = i; j < K.size(); j++) {
                u64 b = K[j];
                if (b <= L - a) push(a + b);
                if (b > a) {
                    push(b - a);
                    if (a > 1ULL && (b % a) == 0ULL) push(b / a);
                }
                if (a > 1ULL && b > 1ULL && b <= la) push(a * b);
            }
        }
        sort(s1.begin(), s1.end());
        all.clear();
        all.reserve(K.size() + s1.size());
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

struct CpuBloomOracle {
    vector<uint64_t> bm;

    CpuBloomOracle() : bm(BLOOM_WORDS64, 0ULL) {}

    inline void bloom_set(uint64_t v) {
        uint64_t h1 = mix64_c(v), h2 = mix64_d(v);
        uint64_t b0 = h1 & BLOOM_MASK, b1 = (h1 >> BLOOM_SHIFT2) & BLOOM_MASK;
        uint64_t b2 = h2 & BLOOM_MASK, b3 = (h2 >> BLOOM_SHIFT2) & BLOOM_MASK;
        bm[(size_t)(b0 >> 6)] |= (1ULL << (b0 & 63));
        bm[(size_t)(b1 >> 6)] |= (1ULL << (b1 & 63));
        bm[(size_t)(b2 >> 6)] |= (1ULL << (b2 & 63));
        bm[(size_t)(b3 >> 6)] |= (1ULL << (b3 & 63));
    }

    inline bool bloom_has(uint64_t v) const {
        uint64_t h1 = mix64_c(v);
        uint64_t b0 = h1 & BLOOM_MASK;
        if (!(bm[(size_t)(b0 >> 6)] & (1ULL << (b0 & 63)))) return false;
        uint64_t b1 = (h1 >> BLOOM_SHIFT2) & BLOOM_MASK;
        if (!(bm[(size_t)(b1 >> 6)] & (1ULL << (b1 & 63)))) return false;
        uint64_t h2 = mix64_d(v);
        uint64_t b2 = h2 & BLOOM_MASK;
        if (!(bm[(size_t)(b2 >> 6)] & (1ULL << (b2 & 63)))) return false;
        uint64_t b3 = (h2 >> BLOOM_SHIFT2) & BLOOM_MASK;
        return (bm[(size_t)(b3 >> 6)] & (1ULL << (b3 & 63))) != 0;
    }

    vector<Hit> query(const S1Index& idx, u64 X, const vector<u64>& shifts, bool do6op) {
        fill(bm.begin(), bm.end(), 0ULL);
        for (u64 v : idx.all) bloom_set(v);

        // Balanced stride sample S1 if very large so each CPU rebuild query completes in <= 5-8ms
        vector<u64> s1_sub;
        const vector<u64>* s1_ptr = &idx.s1;
        const size_t MAX_S1_CPU = 9000;
        if (idx.s1.size() > MAX_S1_CPU) {
            s1_sub.reserve(MAX_S1_CPU);
            double step = (double)idx.s1.size() / (double)MAX_S1_CPU;
            for (size_t k = 0; k < MAX_S1_CPU; k++) s1_sub.push_back(idx.s1[(size_t)(k * step)]);
            s1_ptr = &s1_sub;
        }
        const auto& S1 = *s1_ptr;
        const auto& K = idx.K;
        const auto& All = idx.all;
        u64 L = idx.L;
        int nK = (int)K.size();

        for (u64 u : S1) {
            for (u64 k : K) {
                if (u <= L - k) bloom_set(u + k);
                if (u > k) {
                    bloom_set(u - k);
                    if (k > 1ULL && (u % k) == 0ULL) bloom_set(u / k);
                } else if (k > u) {
                    bloom_set(k - u);
                    if (u > 1ULL && (k % u) == 0ULL) bloom_set(k / u);
                }
                if (u > 1ULL && k > 1ULL && k <= L / u) bloom_set(u * k);
            }
        }

        vector<Hit> hits;
        hits.reserve(256);

        // 1. A*B +- R = X probe across sorted All
        for (int bi = 0; bi < (int)All.size() && (int)hits.size() < MAX_CPU_HITS; bi++) {
            u64 B = All[bi];
            if (B < 2ULL || B > X) continue;
            u64 q = X / B;
            auto it = lower_bound(All.begin(), All.end(), q);
            int lo = (int)(it - All.begin());
            for (int d = -3; d <= 3; d++) {
                int j = lo + d;
                if (j < 0 || j >= (int)All.size()) continue;
                u64 A = All[j];
                if (A < 2ULL || A > L / B) continue;
                u64 P = A * B;
                if (P == X) {
                    hits.push_back({0, 0, A, B, 0ULL});
                    continue;
                }
                u64 R = (P > X) ? (P - X) : (X - P);
                if (R >= 1ULL && R <= L && R != X && bloom_has(R)) {
                    hits.push_back({0, 0, A, B, R});
                    if ((int)hits.size() >= MAX_CPU_HITS) break;
                }
            }
        }

        // 2. Full D2 probe: 5-op d1+-d2=X, d1*d2=X, and 6/7-op shifted G=d1+-d2 + d1*k+-R=X
        int nSh = (int)shifts.size();
        for (u64 u : S1) {
            if ((int)hits.size() >= MAX_CPU_HITS) break;
            for (int ki = 0; ki < nK && (int)hits.size() < MAX_CPU_HITS; ki++) {
                u64 k = K[ki];
                u64 ds[6];
                int nd = 0;
                if (u <= L - k) ds[nd++] = u + k;
                if (u > k) {
                    ds[nd++] = u - k;
                    if (k > 1ULL && (u % k) == 0ULL) ds[nd++] = u / k;
                } else if (k > u) {
                    ds[nd++] = k - u;
                    if (u > 1ULL && (k % u) == 0ULL) ds[nd++] = k / u;
                }
                if (u > 1ULL && k > 1ULL && k <= L / u) ds[nd++] = u * k;

                for (int m = 0; m < nd; m++) {
                    u64 d1 = ds[m];
                    if (d1 == X) continue;
                    if (d1 < X) {
                        u64 d2 = X - d1;
                        if (d2 >= d1 && bloom_has(d2)) hits.push_back({1, 0, d1, d2, 0ULL});
                    } else {
                        u64 d2 = d1 - X;
                        if (bloom_has(d2)) hits.push_back({1, 0, d1, d2, 1ULL});
                    }
                    if (d1 > 1ULL && d1 < X && (X % d1) == 0ULL) {
                        u64 d2 = X / d1;
                        if (d2 >= d1 && bloom_has(d2)) hits.push_back({2, 0, d1, d2, 0ULL});
                    }
                    if (do6op) {
                        if (d1 > 1ULL && d1 <= X) {
                            u64 q = X / d1;
                            auto itK = lower_bound(K.begin(), K.end(), q);
                            int loK = (int)(itK - K.begin());
                            for (int d = -1; d <= 0; d++) {
                                int ix = loK + d;
                                if (ix < 0 || ix >= nK) continue;
                                u64 kv = K[ix];
                                if (kv < 2ULL || kv > L / d1) continue;
                                u64 P = d1 * kv;
                                if (P == X) { hits.push_back({3, 0, d1, kv, 0ULL}); continue; }
                                u64 R = (P > X) ? (P - X) : (X - P);
                                if (R != X && bloom_has(R)) hits.push_back({3, 0, d1, kv, R});
                            }
                        }
                        for (int si = 0; si < nSh; si++) {
                            u64 G = shifts[si];
                            if (d1 == G) continue;
                            if (d1 < G) {
                                u64 d2 = G - d1;
                                if (d2 >= d1 && bloom_has(d2)) hits.push_back({4, si, d1, d2, 0ULL});
                            } else {
                                u64 d2 = d1 - G;
                                if (bloom_has(d2)) hits.push_back({4, si, d1, d2, 1ULL});
                            }
                        }
                    }
                    if ((int)hits.size() >= MAX_CPU_HITS) break;
                }
            }
        }
        return hits;
    }
};

static int cpuRebuildMove(Engine& E, CpuBloomOracle& oracle, int slack) {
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
        vector<int> Rm;
        vector<pair<int, int>> undo;
        vector<int> qu;
        E.freeX = x;
        auto pushT = [&](int t) {
            if (t < 0) return;
            int m[3] = {E.ta[t], E.tb[t], E.tc[t]};
            for (int y : m) if (y != x) qu.push_back(y);
        };
        pushT(E.sup[x]);
        while (!qu.empty() && Rm.size() < 9) {
            int j = E.rng(qu.size()), r = qu[j];
            qu[j] = qu.back(); qu.pop_back();
            if (E.gone[r] || !E.removable(r)) continue;
            if (E.tryRemove(r)) {
                for (auto& [y, t] : E.ns) {
                    undo.push_back({y, E.sup[y]});
                    pushT(E.sup[y]);
                    E.sup[y] = t;
                }
                pushT(E.sup[r]);
                E.gone[r] = E.lost[r] = true;
                Rm.push_back(r);
            }
        }
        for (size_t i = undo.size(); i-- > 0;) E.sup[undo[i].first] = undo[i].second;
        for (int r : Rm) E.gone[r] = E.lost[r] = false;
        E.freeX = -1;
        if ((int)Rm.size() > bestF) { bestF = (int)Rm.size(); bestX = x; bestRm = move(Rm); }
    }
    if (bestX < 0 || bestF < 3) return 0;

    int x = bestX;
    u64 X = E.val[x];
    unordered_set<u64> rmSet;
    for (int r : bestRm) { E.gone[r] = true; rmSet.insert(E.val[r]); }
    memcpy(E.rem_, E.tx, sizeof(int16_t) * E.tHigh);
    memset(E.tk, 0, E.tHigh);
    memset(E.vis, 0, sizeof E.vis);
    int qh = 0, qt = 0;
    for (int s : E.startSlots) { E.vis[s] = true; E.que[qt++] = s; }
    if (E.one >= 0 && !E.vis[E.one] && !E.gone[E.one] && E.one != x) {
        E.vis[E.one] = true; E.que[qt++] = E.one;
    }
    while (qh < qt) {
        int v = E.que[qh++];
        for (int t : E.inc[v]) {
            int th;
            if (E.ta[t] == E.tb[t]) { if (E.ta[t] != v) continue; th = E.tc[t]; }
            else { E.rem_[t] ^= v; if (++E.tk[t] != 2) continue; th = E.rem_[t]; }
            if (!E.vis[th] && th != x && !E.gone[th]) { E.vis[th] = true; E.que[qt++] = th; }
        }
    }
    vector<u64> K;
    K.reserve(qt);
    vector<u64> liveOtherTargets;
    for (int i = 0; i < qt; i++) {
        int sl = E.que[i];
        K.push_back(E.val[sl]);
        if (E.isT[sl] && sl != x) liveOtherTargets.push_back(E.val[sl]);
    }
    for (int r : bestRm) E.gone[r] = false;

    S1Index idx;
    idx.build(K, E.L);

    // Rich 96-shift table: Viktor MD17 |X-k| shifts + X*k + X/k + |X-T_other| + X+k
    vector<u64> shifts;
    unordered_set<u64> seenSh;
    auto pushShift = [&](u64 g) {
        if (g >= 2ULL && g <= E.L && g != X && !idx.inK(g) && seenSh.insert(g).second) shifts.push_back(g);
    };
    vector<pair<u64, u64>> nearK;
    for (u64 kv : idx.K) {
        if (kv != X) {
            u64 g = kv > X ? kv - X : X - kv;
            if (g >= 2ULL && g <= E.L) nearK.push_back({g, kv});
        }
    }
    sort(nearK.begin(), nearK.end());
    for (size_t i = 0; i < nearK.size() && shifts.size() < 44; i++) pushShift(nearK[i].first);
    for (u64 kv : idx.K) {
        if (kv >= 2ULL && X <= E.L / kv) {
            pushShift(X * kv);
            if (shifts.size() >= 64) break;
        }
    }
    for (u64 kv : idx.K) {
        if (kv >= 2ULL && kv < X && (X % kv) == 0ULL) {
            pushShift(X / kv);
            if (shifts.size() >= 76) break;
        }
    }
    for (u64 tv : liveOtherTargets) {
        u64 g = tv > X ? tv - X : X - tv;
        pushShift(g);
        if (shifts.size() >= 84) break;
    }
    for (u64 kv : idx.K) {
        if (shifts.size() >= 96) break;
        if (X <= E.L - kv) pushShift(X + kv);
    }

    int lim = bestF + slack;
    bool do6op = (lim >= 5);
    auto ghits = oracle.query(idx, X, shifts, do6op);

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
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) { inter++; i++; j++; }
        else if (a[i] < b[j]) i++;
        else j++;
    }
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
    string inPath, outPath, vsetPath = "/kaggle/working/cputw_vsets.txt";
    double tper = 150.0;
    int chains = 4;
    u64 baseSeed = 50100;
    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        if (a == "--in" && i + 1 < argc) inPath = argv[++i];
        else if (a == "--out" && i + 1 < argc) outPath = argv[++i];
        else if (a == "--vset" && i + 1 < argc) vsetPath = argv[++i];
        else if (a == "--time" && i + 1 < argc) tper = atof(argv[++i]);
        else if (a == "--chains" && i + 1 < argc) chains = atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) baseSeed = atoll(argv[++i]);
    }
    ifstream fin(inPath);
    ofstream fout(outPath);
    ofstream fv(vsetPath);
    Puzzle p;
    int wins = 0, totalSaved = 0, vsetWins = 0, altEmitted = 0;
    double tAll = now();

    // Pre-allocate one CpuBloomOracle per thread (only 32 MiB each)
    vector<unique_ptr<CpuBloomOracle>> oracles;
    for (int c = 0; c < chains; c++) oracles.push_back(make_unique<CpuBloomOracle>());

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
        const double maxDeadline = tp0 + tper + 240.0;

        int bestVSetLen = initLen;
        vector<u64> bestVSet;
        vector<vector<array<int, 4>>> equalAlts;
        double bestAltJ = 0.84;
        long long totCalls = 0, totAcc = 0, totDrops = 0;
        double minJ = 1.0;

        #pragma omp parallel for num_threads(chains) schedule(static)
        for (int ci = 0; ci < chains; ci++) {
            auto& oracle = *oracles[ci];
            auto E = make_unique<Engine>(p);
            E->rng.s = mix64_c(baseSeed ^ ((u64)ci * 0x9E3779B97F4A7C15ULL) ^ hash<string>{}(p.id));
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
            int lMinVS = E->cost();
            vector<u64> lMinVSet = E->curSet();
            double lMinJ = 1.0;
            double lastAltCheck = now();

            auto broadcastIfBetter = [&](const vector<array<int, 4>>& candProg, const vector<u64>& candOrdSet) {
                lock_guard<mutex> lk(bestMtx);
                int clen = (int)candProg.size();
                if (clen < sharedBestLen) {
                    sharedBestLen = clen;
                    bestProg = candProg;
                    sharedBestSet = candOrdSet;
                    double bonus = now() + 150.0;
                    if (bonus > deadline) deadline = min(maxDeadline, bonus);
                    cerr << "  [CASCADE c" << ci << "] " << p.id << " -> " << sharedBestLen
                         << " (saved " << (initLen - sharedBestLen) << ")\n";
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
                E->run(0.20, 9999.0);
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
                int res = cpuRebuildMove(*E, oracle, sl);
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
                totCalls += lCalls; totAcc += lAcc; totDrops += lDrops;
                minJ = min(minJ, lMinJ);
                if (lMinVS < bestVSetLen) { bestVSetLen = lMinVS; bestVSet = lMinVSet; }
            }
        }

        if (sharedBestLen >= initLen && bestVSetLen < initLen && !bestVSet.empty()) {
            auto E2 = make_unique<Engine>(p);
            E2->rng.s = mix64_c(baseSeed ^ 0x55555555ULL ^ hash<string>{}(p.id));
            E2->loadSet(bestVSet);
            if (E2->closureOK(-1)) {
                vector<array<int, 4>> o;
                if (E2->schedule(o, 16, 250000) && (int)o.size() < sharedBestLen && verifyProgram(p, o)) {
                    sharedBestLen = (int)o.size();
                    bestProg = std::move(o);
                }
            }
        }
        cerr << "[CPUTW_D2] " << p.id << " " << initLen << " -> sched=" << sharedBestLen << " vset=" << bestVSetLen
             << " | calls=" << totCalls << " acc=" << totAcc << " drop=" << totDrops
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
    cerr << "=== CPU_D2_TRIWALK SUMMARY wins=" << wins << " saved=" << totalSaved
         << " vsetWins=" << vsetWins << " alts=" << altEmitted
         << " dt=" << fixed << setprecision(1) << (now() - tAll) << "s ===\n";
    return 0;
}
