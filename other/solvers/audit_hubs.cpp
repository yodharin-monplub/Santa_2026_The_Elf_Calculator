// audit_hubs.cpp - Fast exact CF-convergent and shifted-GCD latent hub auditor
// Compile: /home/ai3/.venv_santa/bin/python -m ziglang c++ -O3 -std=c++20 -march=native Model/model48/audit_hubs.cpp -o Other/bin/audit_hubs
// Input (stdin): <pid> <limit> <nt> <t_0> ... <t_{nt-1}>
// Output (stdout): <pid> <H> <source> <n_targets> <max_res> <sum_res>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using u64 = uint64_t;
using i128 = __int128_t;
using u128 = __uint128_t;

struct HubHit {
    u64 H;
    int n_cov;
    u64 max_res;
    u64 sum_res;
    int src; // 1=CF, 2=GCD, 3=BOTH
};

static inline u64 abs_res_mul(u64 tk, u64 H) {
    if (tk < H) return H - tk;
    u64 rem = tk % H;
    return std::min(rem, H - rem);
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    std::string pid;
    u64 limit;
    int nt;
    while (std::cin >> pid >> limit >> nt) {
        std::vector<u64> targets(nt);
        for (int i = 0; i < nt; i++) std::cin >> targets[i];
        std::sort(targets.begin(), targets.end());

        std::unordered_map<u64, int> cand_src;
        cand_src.reserve(8192);

        // 1) Exact CF convergents & semiconvergents of T_i / T_j (1 <= p, q <= 4096)
        const u64 MAX_PQ = 4096;
        for (int i = 0; i < nt; i++) {
            for (int j = i + 1; j < nt; j++) {
                u64 ti = targets[i], tj = targets[j];
                if (ti == 0 || ti == tj) continue;

                u64 p0 = 0, q0 = 1, p1 = 1, q1 = 0;
                u64 x = ti, y = tj;
                auto add_pq = [&](u64 p, u64 q) {
                    if (p < 1 || q < 1 || p > MAX_PQ || q > MAX_PQ) return;
                    i128 diff = (i128)p * (i128)tj - (i128)q * (i128)ti;
                    if (diff < 0) diff = -diff;
                    if (diff * 20 > (i128)tj) return;
                    u64 h1 = (ti + p / 2) / p;
                    u64 h2 = tj / q;
                    u64 h3 = (u64)(((u128)p * ti + (u128)q * tj + (p * p + q * q) / 2) / (p * p + q * q));
                    for (u64 h : {h1, h2, h3}) {
                        if (h > 1000 && h <= limit) cand_src[h] |= 1;
                    }
                };

                while (y) {
                    u64 k = x / y;
                    u64 p2 = k * p1 + p0;
                    u64 q2 = k * q1 + q0;
                    if (q2 > MAX_PQ) {
                        if (q1 > 0) {
                            u64 t = (MAX_PQ - q0) / q1;
                            if (t >= 1) add_pq(p0 + t * p1, q0 + t * q1);
                        }
                        break;
                    }
                    add_pq(p2, q2);
                    p0 = p1; q0 = q1;
                    p1 = p2; q1 = q2;
                    u64 r = x % y;
                    x = y; y = r;
                }
            }
        }

        // 2) Exact shifted GCDs gcd(T_i + d1, T_j + d2) for -64 <= d1, d2 <= 64 (H > 1000, >= 3 targets)
        std::unordered_set<u64> gcd_seen;
        gcd_seen.reserve(8192);
        for (int i = 0; i < nt; i++) {
            u64 ti = targets[i];
            for (int j = i + 1; j < nt; j++) {
                u64 tj = targets[j];
                for (int d1 = -64; d1 <= 64; d1++) {
                    if ((i128)ti + d1 <= 0) continue;
                    u64 a = (u64)((i128)ti + d1);
                    for (int d2 = -64; d2 <= 64; d2++) {
                        if ((i128)tj + d2 <= 0) continue;
                        u64 b = (u64)((i128)tj + d2);
                        u64 g = std::gcd(a, b);
                        if (g <= 1000) continue;
                        if (g <= limit && !gcd_seen.count(g)) {
                            gcd_seen.insert(g);
                            int cnt = 0;
                            for (int k = 0; k < nt; k++) {
                                if (abs_res_mul(targets[k], g) <= 64) cnt++;
                            }
                            if (cnt >= 3) cand_src[g] |= 2;
                        }
                        // Also check small divisors g / m (m=2..6) in case two targets share an extra factor
                        for (u64 m = 2; m <= 6; m++) {
                            if (g % m == 0) {
                                u64 h = g / m;
                                if (h > 1000 && h <= limit && !gcd_seen.count(h)) {
                                    gcd_seen.insert(h);
                                    int cnt = 0;
                                    for (int k = 0; k < nt; k++) {
                                        if (abs_res_mul(targets[k], h) <= 64) cnt++;
                                    }
                                    if (cnt >= 3) cand_src[h] |= 2;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Evaluate all candidates
        std::vector<HubHit> hits;
        hits.reserve(cand_src.size());
        for (const auto& kv : cand_src) {
            u64 H = kv.first;
            int src = kv.second;
            u64 max_allowed = std::min<u64>(H / 64, 65536ULL);
            if (src == 2) max_allowed = std::max<u64>(max_allowed, 64ULL);
            int cov = 0;
            u64 mr = 0, sr = 0;
            for (u64 tk : targets) {
                u64 r = abs_res_mul(tk, H);
                if (r <= max_allowed) {
                    cov++;
                    if (r > mr) mr = r;
                    sr += r;
                }
            }
            if (cov >= 3) {
                hits.push_back({H, cov, mr, sr, src});
            }
        }

        std::sort(hits.begin(), hits.end(), [](const HubHit& a, const HubHit& b) {
            if (a.n_cov != b.n_cov) return a.n_cov > b.n_cov;
            if (a.max_res != b.max_res) return a.max_res < b.max_res;
            return a.H > b.H;
        });

        for (const auto& h : hits) {
            std::cout << pid << " " << h.H << " " << h.src << " " << h.n_cov << " " << h.max_res << " " << h.sum_res << "\n";
        }
    }
    return 0;
}
