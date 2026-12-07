// triwalk_v8.cpp — Local Track 2 CPU Value-Set Annealing Engine (Model 48)
// Built on gpjw_engine_ts.hpp (zero hard-reverts during walk, cap >= 4, exact verifyProgram).
// Upgrades:
//   a) Multi-lineage diverse restarts from A-blocks (Other/lineage_bank.jsonl)
//   b) Viktor's Shifted Depth-6/7 Single-Target CPU Exact Search in shiftedRebuildMove():
//      for targets & shared hubs with exclusive removable cone f >= 4, query T+g, |T-g| (g in K),
//      overshoot T*k <= L, and exact T/k (k in K) against S1(K) and A*B +- R (plus D2 remainder).
//   c) CF-Hub Seeded Injection: optional H <h1 ...> lines from Other/cf_hubs.json on shared & mult puzzles.
//   d) Strong final register scheduling schedule(o, 12, 160000) + VSET_WIN (V lines).

#include "gpjw_engine_ts.hpp"
#include <sstream>

static inline u64 mix64(u64 x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct FlatSet64 {
    vector<u64> tab;
    u64 mask = 0;
    void init(size_t want) {
        size_t sz = 256;
        while (sz < want * 2 + 64) sz <<= 1;
        tab.assign(sz, 0ULL);
        mask = sz - 1;
    }
    inline bool insert(u64 k) {
        if (!k) return false;
        size_t p = mix64(k) & mask;
        while (true) {
            u64 c = tab[p];
            if (!c) { tab[p] = k; return true; }
            if (c == k) return false;
            p = (p + 1) & mask;
        }
    }
    inline bool has(u64 k) const {
        if (!k) return false;
        size_t p = mix64(k) & mask;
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
            u64 a = K[i];
            u64 la = (a > 1ULL) ? (L / a) : 0ULL;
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
    inline bool inS1(u64 v) const { return s1set.has(v); }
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

struct PuzzleV8 {
    Puzzle base;
    vector<u64> hubs;
};

static bool readPuzzleV8(istream& in, PuzzleV8& pv) {
    pv.hubs.clear();
    Puzzle& p = pv.base;
    string tag;
    if (!(in >> tag) || tag != "P") return false;
    int k, m;
    in >> p.id >> k;
    p.start.resize(k);
    for (auto& x : p.start) in >> x;
    in >> m;
    p.targets.resize(m);
    for (auto& x : p.targets) in >> x;
    int n;
    in >> p.L >> p.regs >> n;
    p.prog.resize(n);
    for (auto& x : p.prog) {
        string op;
        in >> op >> x[1] >> x[2] >> x[3];
        x[0] = op[0];
    }
    p.alts.clear();
    unordered_set<u64> seenHubs;
    while (in >> ws) {
        int c = in.peek();
        if (c == 'A') {
            string atag, apid;
            int an;
            in >> atag >> apid >> an;
            vector<array<int, 4>> ap(an);
            for (auto& x : ap) {
                string op;
                in >> op >> x[1] >> x[2] >> x[3];
                x[0] = op[0];
            }
            p.alts.push_back(std::move(ap));
        } else if (c == 'H') {
            string line;
            getline(in, line);
            istringstream iss(line);
            string tok;
            iss >> tok; // "H"
            while (iss >> tok) {
                if (tok == p.id) continue;
                bool isNum = !tok.empty() && all_of(tok.begin(), tok.end(), ::isdigit);
                if (!isNum) continue;
                u64 h = strtoull(tok.c_str(), nullptr, 10);
                if (h > 1ULL && h <= p.L && seenHubs.insert(h).second) {
                    pv.hubs.push_back(h);
                }
            }
        } else {
            break;
        }
    }
    return true;
}

static vector<u64> extractValueSet(const Puzzle& p, const vector<array<int, 4>>& prog) {
    vector<u64> regs(p.regs, 0), S;
    vector<char> def(p.regs, 0);
    for (int i = 0; i < (int)p.start.size(); i++) {
        regs[i] = p.start[i];
        def[i] = 1;
    }
    unordered_set<u64> seen(p.start.begin(), p.start.end());
    for (const auto& x : prog) {
        if (!def[x[1]] || !def[x[2]]) return {};
        u64 a = regs[x[1]], b = regs[x[2]], r = 0;
        if (x[0] == '+') { if (a > p.L - b) return {}; r = a + b; }
        else if (x[0] == '-') { if (a <= b) return {}; r = a - b; }
        else if (x[0] == '*') { if (b != 0 && a > p.L / b) return {}; r = a * b; }
        else if (x[0] == '/') { if (b == 0 || a % b != 0) return {}; r = a / b; }
        else return {};
        if (r == 0 || r > p.L) return {};
        regs[x[3]] = r;
        def[x[3]] = 1;
        if (seen.insert(r).second) S.push_back(r);
    }
    for (u64 t : p.targets) if (!seen.count(t)) return {};
    if (S.size() + p.start.size() > (size_t)(MV - 16)) return {};
    return S;
}

struct Stats {
    ll rbCalls = 0, rbShiftedCalls = 0, rbAcc = 0, rbDrop = 0, rbShiftHit = 0;
    ll hubCalls = 0, hubAcc = 0;
};

// Viktor's Shifted Depth-6/7 Single-Target CPU Exact Search inside shiftedRebuildMove()
// Returns: 0 = no move, 1 = accepted lateral/uphill, 2 = strict drop
static int shiftedRebuildMove(Engine& E, int slack, Stats& st) {
    st.rbCalls++;
    vector<int> tCands, hCands;
    for (int i = 0; i < E.nal; i++) {
        int s = E.al[i];
        if (E.fre(s)) continue;
        if (E.isT[s]) tCands.push_back(s);
        else hCands.push_back(s);
    }
    bool pickHub = (!hCands.empty() && E.rng(4) == 0);
    const vector<int>& cands = pickHub ? hCands : (tCands.empty() ? hCands : tCands);
    if (cands.empty()) return 0;

    int bestX = -1, bestF = 0;
    vector<int> bestRm;
    int trials = min((int)cands.size(), 12);
    for (int tr = 0; tr < trials; tr++) {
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
            qu[j] = qu.back();
            qu.pop_back();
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
        if ((int)Rm.size() > bestF) {
            bestF = (int)Rm.size();
            bestX = x;
            bestRm = std::move(Rm);
        }
    }
    if (bestX < 0 || bestF < 2) return 0;

    int x = bestX;
    u64 X = E.val[x], L = E.L;
    unordered_set<u64> rmSet;
    for (int r : bestRm) {
        E.gone[r] = true;
        rmSet.insert(E.val[r]);
    }
    memcpy(E.rem_, E.tx, sizeof(int16_t) * E.tHigh);
    memset(E.tk, 0, E.tHigh);
    memset(E.vis, 0, sizeof E.vis);
    int qh = 0, qt = 0;
    for (int s : E.startSlots) { E.vis[s] = true; E.que[qt++] = s; }
    if (E.one >= 0 && !E.vis[E.one] && !E.gone[E.one] && E.one != x) {
        E.vis[E.one] = true;
        E.que[qt++] = E.one;
    }
    while (qh < qt) {
        int v = E.que[qh++];
        for (int t : E.inc[v]) {
            int th;
            if (E.ta[t] == E.tb[t]) {
                if (E.ta[t] != v) continue;
                th = E.tc[t];
            } else {
                E.rem_[t] ^= v;
                if (++E.tk[t] != 2) continue;
                th = E.rem_[t];
            }
            if (!E.vis[th] && th != x && !E.gone[th]) {
                E.vis[th] = true;
                E.que[qt++] = th;
            }
        }
    }
    vector<u64> K;
    K.reserve(qt);
    for (int i = 0; i < qt; i++) K.push_back(E.val[E.que[i]]);
    for (int r : bestRm) E.gone[r] = false;

    S1Index idx;
    idx.build(K, L);

    int lim = bestF + slack;
    vector<u64> bestNew;
    int bestCost = lim + 1;
    int ties = 0;
    bool hitShifted = false;

    auto offer = [&](const vector<u64>& raw, bool fromShift) {
        vector<u64> clean;
        clean.reserve(raw.size());
        int newNotOld = 0;
        for (u64 v : raw) {
            if (v < 1ULL || v > L || v == X || idx.inK(v)) continue;
            int sl = E.look(v);
            if (sl >= 0 && !rmSet.count(v)) return; // no cycles via surviving non-K nodes
            if (find(clean.begin(), clean.end(), v) == clean.end()) {
                clean.push_back(v);
                if (!rmSet.count(v)) newNotOld++;
            }
        }
        int c = (int)clean.size();
        if (c > lim || c > bestCost) return;
        if (c >= bestF && newNotOld == 0) return;
        if (c < bestCost) {
            bestCost = c;
            ties = 1;
            bestNew = std::move(clean);
            hitShifted = fromShift;
        } else if (E.rng(++ties) == 0) {
            bestNew = std::move(clean);
            hitShifted = fromShift;
        }
    };

    // 1. Direct Depth-2 (1 intermediate) & Depth-3 (2 intermediates)
    for (u64 k : idx.K) {
        Engine::inv(X, k, L, [&](u64 w) {
            if (idx.inS1(w)) offer({w}, false);
        });
    }
    if (bestCost > 2 && lim >= 2) {
        for (u64 k : idx.K) {
            Engine::inv(X, k, L, [&](u64 w2) {
                if (w2 == X || idx.inAll(w2)) return;
                u64 w1 = idx.findD2(w2);
                if (w1) offer({w1, w2}, false);
            });
        }
        size_t ns1 = idx.s1.size();
        size_t stride1 = ns1 > 12000 ? ns1 / 12000 : 1;
        size_t o1 = E.rng(stride1);
        for (size_t i = o1; i < ns1; i += stride1) {
            u64 w1 = idx.s1[i];
            Engine::inv(X, w1, L, [&](u64 w2) {
                if (w2 != w1 && idx.inS1(w2)) offer({w1, w2}, false);
            });
        }
    }

    // 2. Direct A*B +- R (up to Depth 5/6)
    u64 sqrtL = (u64)sqrtl((long double)L) + 2ULL;
    const auto& all = idx.all;
    size_t nAll = all.size();
    if (bestCost > 2 && lim >= 2 && nAll > 0) {
        auto upperB = upper_bound(all.begin(), all.end(), sqrtL);
        size_t nSmall = (size_t)(upperB - all.begin());
        size_t strideB = nSmall > 12000 ? nSmall / 12000 : 1;
        size_t offB = E.rng(strideB);
        int d2Checks = 0;

        auto scanB = [&](u64 B) {
            if (B < 2ULL || B > X) return;
            u64 q = X / B;
            size_t c = (size_t)(lower_bound(all.begin(), all.end(), q) - all.begin());
            for (int d = -4; d <= 4; d++) {
                ll ix = (ll)c + d;
                if (ix < 0 || ix >= (ll)nAll) continue;
                u64 A = all[ix];
                if (A < 2ULL || A > L / B) continue;
                u64 P = A * B;
                if (P == X) {
                    offer({A, B}, false);
                    continue;
                }
                u64 R = P > X ? P - X : X - P;
                if (R == X) continue;
                if (idx.inAll(R)) {
                    offer({A, B, R, P}, false);
                } else if (lim >= 5 && bestCost >= 5 && d2Checks < 800) {
                    d2Checks++;
                    u64 u = idx.findD2(R);
                    if (u) offer({A, B, u, R, P}, false);
                }
            }
        };
        for (u64 B : idx.K) scanB(B);
        for (size_t bi = offB; bi < nSmall; bi += strideB) scanB(all[bi]);
    }

    // 3. Direct Depth-4: X = s1a op (s1b op k)
    if (bestCost > 3 && lim >= 3) {
        size_t ns1 = idx.s1.size();
        size_t stride = ns1 > 2000 ? ns1 / 2000 : 1;
        size_t off = E.rng(stride);
        int d2Checks = 0;
        for (size_t i = off; i < ns1 && d2Checks < 3000; i += stride) {
            u64 s1a = idx.s1[i];
            Engine::inv(X, s1a, L, [&](u64 d) {
                if (d == X || idx.inAll(d) || d2Checks >= 3000) return;
                d2Checks++;
                u64 u = idx.findD2(d);
                if (u) offer({s1a, u, d}, false);
            });
        }
    }

    // 4. Viktor's Shifted Depth-6/7 Single-Target CPU Exact Search for f >= 4
    if (bestF >= 4 && bestCost > 2) {
        st.rbShiftedCalls++;
        struct ShiftGoal { u64 G; int prio; };
        vector<ShiftGoal> allShifts;
        unordered_set<u64> seenG;
        auto addShift = [&](u64 G, int prio) {
            if (G < 2ULL || G > L || G == X || idx.inK(G)) return;
            int sl = E.look(G);
            if (sl >= 0 && !rmSet.count(G)) return;
            if (seenG.insert(G).second) allShifts.push_back({G, prio});
        };

        // Exact T / k and overshoot T * k <= L (highest priority)
        for (u64 k : idx.K) {
            if (k >= 2ULL) {
                if (X <= L / k) addShift(X * k, 0);
                if (X > k && (X % k) == 0ULL) addShift(X / k, 0);
            }
        }
        // |T - g| sorted by proximity, plus T + g
        vector<pair<u64, u64>> diffs;
        for (u64 g : idx.K) {
            if (g != X) {
                u64 d = X > g ? X - g : g - X;
                diffs.push_back({d, d});
            }
            if (X <= L - g) addShift(X + g, 2);
        }
        sort(diffs.begin(), diffs.end());
        for (size_t i = 0; i < diffs.size(); i++) {
            addShift(diffs[i].second, i < 16 ? 0 : 1);
        }

        // 4a. Query all shifts G against S1(K) and s1 op k (Depth 2/3)
        for (const auto& sg : allShifts) {
            u64 G = sg.G;
            if (idx.inS1(G)) {
                offer({G}, true);
                continue;
            }
            if (bestCost > 2) {
                for (u64 k : idx.K) {
                    Engine::inv(G, k, L, [&](u64 s1) {
                        if (idx.inS1(s1)) offer({s1, G}, true);
                    });
                }
            }
        }

        // Prioritize top shifts for heavier queries
        vector<ShiftGoal> sortedShifts = allShifts;
        stable_sort(sortedShifts.begin(), sortedShifts.end(), [](const ShiftGoal& a, const ShiftGoal& b) {
            if (a.prio != b.prio) return a.prio < b.prio;
            return a.G < b.G;
        });
        vector<u64> topShifts;
        size_t maxTop = min((size_t)40, sortedShifts.size());
        for (size_t i = 0; i < maxTop; i++) topShifts.push_back(sortedShifts[i].G);

        // 4b. Query topShifts against s1a op s1b (Depth 4: {s1a, s1b, G})
        if (bestCost > 3 && lim >= 3 && !topShifts.empty() && !idx.s1.empty()) {
            size_t ns1 = idx.s1.size();
            size_t budgetPerG = max((size_t)500, (size_t)250000 / topShifts.size());
            size_t stride = ns1 > budgetPerG ? ns1 / budgetPerG : 1;
            size_t off = E.rng(stride);
            for (u64 G : topShifts) {
                for (size_t i = off; i < ns1; i += stride) {
                    u64 s1a = idx.s1[i];
                    Engine::inv(G, s1a, L, [&](u64 s1b) {
                        if (s1b != s1a && idx.inS1(s1b)) offer({s1a, s1b, G}, true);
                    });
                }
            }
        }

        // 4c. Query ALL shifts G against A*B +- R with B in K (Depth 4/5/6)
        if (bestCost > 3 && lim >= 3 && nAll > 0) {
            int d2Checks = 0;
            for (u64 B : idx.K) {
                if (B < 2ULL) continue;
                for (const auto& sg : allShifts) {
                    u64 G = sg.G;
                    if (B > G) continue;
                    u64 q = G / B;
                    size_t c = (size_t)(lower_bound(all.begin(), all.end(), q) - all.begin());
                    for (int d = -3; d <= 3; d++) {
                        ll ix = (ll)c + d;
                        if (ix < 0 || ix >= (ll)nAll) continue;
                        u64 A = all[ix];
                        if (A < 2ULL || A > L / B) continue;
                        u64 P = A * B;
                        if (P == G) {
                            offer({A, B, G}, true);
                            continue;
                        }
                        u64 R = P > G ? P - G : G - P;
                        if (R == G || R == X) continue;
                        if (idx.inAll(R)) {
                            offer({A, B, R, P, G}, true);
                        } else if (lim >= 5 && bestCost >= 5 && d2Checks < 600) {
                            d2Checks++;
                            u64 u = idx.findD2(R);
                            if (u) offer({A, B, u, R, P, G}, true);
                        }
                    }
                }
            }
        }

        // 4d. Query topShifts against A*B +- R with A, B in K U S1(K) (Depth 6/7!)
        if (bestCost > 4 && lim >= 4 && !topShifts.empty() && nAll > 0) {
            auto upperB = upper_bound(all.begin(), all.end(), sqrtL);
            size_t nSmall = (size_t)(upperB - all.begin());
            size_t nTop = min((size_t)24, topShifts.size());
            size_t budgetPerG = max((size_t)400, (size_t)220000 / max((size_t)1, nTop));
            size_t strideB = nSmall > budgetPerG ? nSmall / budgetPerG : 1;
            size_t offB = E.rng(strideB);
            int d2Checks = 0;

            for (size_t gi = 0; gi < nTop; gi++) {
                u64 G = topShifts[gi];
                for (size_t bi = offB; bi < nSmall; bi += strideB) {
                    u64 B = all[bi];
                    if (B < 2ULL || B > G) continue;
                    u64 q = G / B;
                    size_t c = (size_t)(lower_bound(all.begin(), all.end(), q) - all.begin());
                    for (int d = -2; d <= 2; d++) {
                        ll ix = (ll)c + d;
                        if (ix < 0 || ix >= (ll)nAll) continue;
                        u64 A = all[ix];
                        if (A < 2ULL || A > L / B) continue;
                        u64 P = A * B;
                        if (P == G) {
                            offer({A, B, G}, true);
                            continue;
                        }
                        u64 R = P > G ? P - G : G - P;
                        if (R == G || R == X) continue;
                        if (idx.inAll(R)) {
                            offer({A, B, R, P, G}, true);
                        } else if (lim >= 6 && bestCost >= 6 && d2Checks < 500) {
                            d2Checks++;
                            u64 u = idx.findD2(R);
                            if (u) offer({A, B, u, R, P, G}, true);
                        }
                    }
                }
            }
        }
    }

    if (bestCost > lim || bestNew.empty()) return 0;

    vector<u64> prevSet = E.curSet();
    int prevCost = E.cost();
    vector<u64> nextSet;
    nextSet.reserve(prevSet.size() + bestNew.size());
    for (u64 v : prevSet) if (!rmSet.count(v)) nextSet.push_back(v);
    for (u64 v : bestNew) if (find(nextSet.begin(), nextSet.end(), v) == nextSet.end()) nextSet.push_back(v);

    E.loadSet(nextSet);
    if (!E.closureOK(-1)) {
        E.loadSet(prevSet);
        return 0;
    }
    E.pruneAll(-1);
    int newCost = E.cost();
    if (newCost > prevCost + slack) {
        E.loadSet(prevSet);
        return 0;
    }
    st.rbAcc++;
    if (hitShifted) st.rbShiftHit++;
    if (newCost < prevCost) st.rbDrop++;
    E.onState();
    return (newCost < prevCost) ? 2 : 1;
}

// Find a short derivation chain (<= 5 ops) from K to target value H (not in K)
static vector<u64> findChainToValue(const S1Index& idx, u64 H, Rng& rng) {
    u64 L = idx.L;
    if (H < 2ULL || H > L || idx.inK(H)) return {};
    if (idx.inS1(H)) return {H};

    vector<u64> best;
    int bestLen = 6;
    auto consider = [&](const vector<u64>& raw) {
        vector<u64> clean;
        for (u64 v : raw) {
            if (v < 1ULL || v > L || idx.inK(v)) continue;
            if (find(clean.begin(), clean.end(), v) == clean.end()) clean.push_back(v);
        }
        if (!clean.empty() && (int)clean.size() < bestLen) {
            bestLen = (int)clean.size();
            best = std::move(clean);
        }
    };

    // 2 ops: H = s1 op k
    u64 d2 = idx.findD2(H);
    if (d2) consider({d2, H});
    if (bestLen <= 2) return best;

    // 3 ops: H = s1a op s1b
    size_t ns1 = idx.s1.size();
    size_t stride = ns1 > 8000 ? ns1 / 8000 : 1;
    size_t off = rng(stride);
    for (size_t i = off; i < ns1; i += stride) {
        u64 s1a = idx.s1[i];
        Engine::inv(H, s1a, L, [&](u64 s1b) {
            if (s1b != s1a && idx.inS1(s1b)) consider({s1a, s1b, H});
        });
    }
    if (bestLen <= 3) return best;

    // 4-5 ops: H = A * B +- R
    u64 sqrtL = (u64)sqrtl((long double)L) + 2ULL;
    const auto& all = idx.all;
    size_t nAll = all.size();
    auto upperB = upper_bound(all.begin(), all.end(), sqrtL);
    size_t nSmall = (size_t)(upperB - all.begin());
    size_t strideB = nSmall > 6000 ? nSmall / 6000 : 1;
    size_t offB = rng(strideB);
    auto scanB = [&](u64 B) {
        if (B < 2ULL || B > H || nAll == 0) return;
        u64 q = H / B;
        size_t c = (size_t)(lower_bound(all.begin(), all.end(), q) - all.begin());
        for (int d = -3; d <= 3; d++) {
            ll ix = (ll)c + d;
            if (ix < 0 || ix >= (ll)nAll) continue;
            u64 A = all[ix];
            if (A < 2ULL || A > L / B) continue;
            u64 P = A * B;
            if (P == H) { consider({A, B, H}); continue; }
            u64 R = P > H ? P - H : H - P;
            if (R != H && idx.inAll(R)) consider({A, B, R, P, H});
        }
    };
    for (u64 B : idx.K) scanB(B);
    for (size_t bi = offB; bi < nSmall; bi += strideB) scanB(all[bi]);

    return best;
}

// CF-Hub Seeded Injection: inject missing hub H into V and try rewiring targets covered by H
static bool hubInjectMove(Engine& E, const vector<u64>& hubs, Stats& st, double walkBurstSecs) {
    if (hubs.empty()) return false;
    vector<u64> missing;
    for (u64 h : hubs) if (E.look(h) < 0) missing.push_back(h);
    if (missing.empty()) return false;
    st.hubCalls++;

    u64 H = missing[E.rng(missing.size())];
    vector<u64> prevSet = E.curSet();
    int prevCost = E.cost();

    vector<u64> K = prevSet;
    for (u64 s : E.P.start) K.push_back(s);
    S1Index idx;
    idx.build(K, E.L);

    vector<u64> chain = findChainToValue(idx, H, E.rng);
    if (chain.empty()) return false;

    vector<u64> nextSet = prevSet;
    for (u64 v : chain) {
        if (find(nextSet.begin(), nextSet.end(), v) == nextSet.end()) nextSet.push_back(v);
    }

    // Also try directly bridging targets t = H * m +- r where m and r are in K U S1(K)
    for (u64 t : E.P.targets) {
        u64 q = t / H;
        for (u64 m : {q, q + 1ULL}) {
            if (m == 0ULL || m > E.L / H) continue;
            u64 P = H * m;
            u64 r = t > P ? t - P : P - t;
            bool mOK = (m == 1ULL) || idx.inAll(m);
            bool rOK = (r == 0ULL) || idx.inAll(r);
            if (mOK && rOK) {
                if (m > 1ULL && find(nextSet.begin(), nextSet.end(), m) == nextSet.end()) nextSet.push_back(m);
                if (m > 1ULL && P != t && find(nextSet.begin(), nextSet.end(), P) == nextSet.end()) nextSet.push_back(P);
                if (r > 0ULL && find(nextSet.begin(), nextSet.end(), r) == nextSet.end()) nextSet.push_back(r);
                break;
            }
        }
    }

    if (nextSet.size() + E.nStart >= MV - 12) return false;
    E.loadSet(nextSet);
    if (!E.closureOK(-1)) {
        E.loadSet(prevSet);
        return false;
    }

    // Protect H briefly during a short walk burst so targets rewire through H before pruning
    int hSlot = E.look(H);
    bool wasT = false;
    if (hSlot >= 0) {
        wasT = E.isT[hSlot];
        E.isT[hSlot] = true;
    }
    E.pruneAll(-1);

    int savedCap = E.cap;
    E.cap = max(E.cap, 6);
    E.rbFrac = 0.0;
    E.run(walkBurstSecs, 9999.0);
    E.cap = savedCap;

    // Unprotect H and prune
    vector<u64> cur = E.curSet();
    E.loadSet(cur); // restores true isT flags
    if (!E.closureOK(-1)) {
        E.loadSet(prevSet);
        return false;
    }
    E.pruneAll(-1);

    if (E.cost() > E.best + 6) {
        E.loadSet(prevSet);
        return false;
    }
    st.hubAcc++;
    E.onState();
    return true;
}

int main(int argc, char** argv) {
    string inPath, outPath, vsetPath;
    double tper = 65.0;
    u64 baseSeed = 48000;
    bool verbose = false;
    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        if (a == "--in") inPath = argv[++i];
        else if (a == "--out") outPath = argv[++i];
        else if (a == "--vset") vsetPath = argv[++i];
        else if (a == "--time") tper = atof(argv[++i]);
        else if (a == "--seed") baseSeed = strtoull(argv[++i], nullptr, 10);
        else if (a == "--verbose") verbose = true;
    }

    ios::sync_with_stdio(false);
    istream* pin = &cin;
    ifstream fin;
    if (!inPath.empty()) {
        fin.open(inPath);
        pin = &fin;
    }
    ostream* pout = &cout;
    ofstream fout;
    if (!outPath.empty()) {
        fout.open(outPath);
        pout = &fout;
    }
    ostream* pvset = pout;
    ofstream fvset;
    if (!vsetPath.empty()) {
        fvset.open(vsetPath);
        pvset = &fvset;
    }

    PuzzleV8 pv;
    int wins = 0, totalSaved = 0, vsetWins = 0;
    double tAll = now();

    while (readPuzzleV8(*pin, pv)) {
        Puzzle& p = pv.base;
        double tp0 = now();
        int initLen = (int)p.prog.size();
        vector<u64> S0 = extractValueSet(p, p.prog);
        if (S0.empty()) {
            cerr << "[TW8] " << p.id << " invalid base prog, skipping\n";
            continue;
        }

        // Collect diverse alternative lineages from A-blocks
        vector<vector<u64>> startSets;
        set<vector<u64>> seenSets;
        auto pushStartSet = [&](const vector<u64>& vs) {
            if (vs.empty() || vs.size() + p.start.size() > (size_t)(MV - 16)) return;
            vector<u64> sorted = vs;
            sort(sorted.begin(), sorted.end());
            if (seenSets.insert(sorted).second) startSets.push_back(vs);
        };
        pushStartSet(S0);
        for (const auto& ap : p.alts) {
            if ((int)ap.size() > initLen + 6) continue;
            if (!verifyProgram(p, ap)) continue;
            vector<u64> sa = extractValueSet(p, ap);
            pushStartSet(sa);
        }

        // Seed a CF-Hub-injected lineage if hubs exist
        if (!pv.hubs.empty()) {
            auto Eh = make_unique<Engine>(p);
            Eh->rng.s = mix64(baseSeed ^ 0xCAFEBABEULL ^ hash<string>{}(p.id));
            Eh->best = initLen;
            Eh->bestProg = p.prog;
            Eh->bestSet = S0;
            Eh->loadSet(S0);
            Stats dummy;
            if (Eh->closureOK(-1) && hubInjectMove(*Eh, pv.hubs, dummy, 0.4)) {
                pushStartSet(Eh->curSet());
            }
        }

        int bestLen = initLen;
        vector<array<int, 4>> bestProg = p.prog;
        vector<u64> bestSet = S0;
        int bestVSetLen = initLen;
        vector<u64> bestVSet;

        auto E = make_unique<Engine>(p);
        E->rng.s = mix64(baseSeed ^ hash<string>{}(p.id));
        for (int k = 0; k < 7; k++) E->rng.next();
        E->best = initLen;
        E->bestProg = p.prog;
        E->bestSet = S0;
        E->loadSet(S0);
        if (!E->closureOK(-1)) {
            cerr << "[TW8] " << p.id << " closure-fail\n";
            continue;
        }
        E->pruneAll(-1);

        Stats st;
        auto checkProgress = [&]() {
            int c = E->cost();
            if (c < bestVSetLen) {
                bestVSetLen = c;
                bestVSet = E->curSet();
            }
            if (c < bestLen) {
                vector<array<int, 4>> o;
                if (E->schedule(o, 12, 160000) && (int)o.size() < bestLen && verifyProgram(p, o)) {
                    bestLen = (int)o.size();
                    bestProg = std::move(o);
                    bestSet = E->orderedSet();
                    E->best = bestLen;
                    E->bestProg = bestProg;
                    E->bestSet = bestSet;
                }
            }
        };
        checkProgress();

        // Multi-lineage diverse restarts across time budget tper
        int nLineages = (int)startSets.size();
        double burstPerRestart = max(6.0, min(14.0, tper / max(2, min(nLineages + 1, 6))));
        int restartIdx = 0;
        double tRestartStart = now();
        const vector<u64>* curLineage = &startSets[0];

        int burstIter = 0;
        while (now() - tp0 < tper) {
            double elapsed = now() - tp0;
            if (now() - tRestartStart >= burstPerRestart && tper - elapsed > 2.5) {
                restartIdx++;
                tRestartStart = now();
                // Alternate between global bestSet and diverse A/hub lineages
                if (nLineages > 1 && (restartIdx % 2 == 1)) {
                    int li = 1 + ((restartIdx / 2) % (nLineages - 1));
                    curLineage = &startSets[li];
                } else {
                    curLineage = &bestSet;
                }
                E->T = 0.21 + 0.03 * (restartIdx % 4);
                E->big = (restartIdx % 3 == 0) ? 0.0 : (0.12 * (restartIdx % 3));
                E->cap = 4 + (restartIdx % 3); // cap >= 4 => zero hard-reverts during walk
                E->loadSet(*curLineage);
                if (!E->closureOK(-1)) E->loadSet(bestSet);
                E->pruneAll(-1);
                checkProgress();
            }

            // Walk burst (cap >= 4 guarantees chkEvery == 0 => zero hard-reverts)
            int savedCap = E->cap;
            E->cap = max(E->cap, 4);
            E->rbFrac = 0.12;
            E->deepP = 0.25;
            double rem = tper - (now() - tp0);
            if (rem <= 0.02) break;
            E->run(min(0.20, rem), 9999.0);
            E->cap = savedCap;
            checkProgress();

            // Viktor's Shifted Depth-6/7 CPU Exact Search
            for (int r = 0; r < 2; r++) {
                if (tper - (now() - tp0) <= 0.05) break;
                int sl = (E->cost() <= E->best + 1 && E->rng(5) == 0) ? 1 : 0;
                int res = shiftedRebuildMove(*E, sl, st);
                if (res >= 1) checkProgress();
            }

            // Periodic CF-hub injection during walk
            burstIter++;
            if (!pv.hubs.empty() && (burstIter % 10 == 0) && (tper - (now() - tp0) > 1.0)) {
                if (hubInjectMove(*E, pv.hubs, st, 0.25)) checkProgress();
            }

            // Soft reset if drifted far uphill
            if (E->cost() > E->best + 7) {
                const vector<u64>& rst = (E->rng(2) == 0) ? bestSet : *curLineage;
                E->loadSet(rst);
            }
        }

        // Strong final register scheduling rescue on bestVSet if it beats bestLen
        if (bestVSetLen < bestLen && !bestVSet.empty()) {
            for (int attempt = 0; attempt < 2; attempt++) {
                auto E2 = make_unique<Engine>(p);
                E2->rng.s = mix64(baseSeed ^ (0x55555555ULL * (attempt + 1)) ^ hash<string>{}(p.id));
                E2->loadSet(bestVSet);
                if (E2->closureOK(-1)) {
                    vector<array<int, 4>> o;
                    if (E2->schedule(o, 12, 160000) && (int)o.size() < bestLen && verifyProgram(p, o)) {
                        bestLen = (int)o.size();
                        bestProg = std::move(o);
                        break;
                    }
                }
            }
        }

        if (verbose || true) {
            cerr << "[TW8] " << p.id << " " << initLen << " -> sched=" << bestLen << " vset=" << bestVSetLen
                 << " | alts=" << p.alts.size() << " hubs=" << pv.hubs.size()
                 << " rb=" << st.rbCalls << "(sh=" << st.rbShiftedCalls << ",acc=" << st.rbAcc
                 << ",drop=" << st.rbDrop << ",shHit=" << st.rbShiftHit << ")"
                 << " hub=" << st.hubCalls << "/" << st.hubAcc
                 << " dt=" << fixed << setprecision(1) << (now() - tp0) << "s\n";
        }

        if (bestLen < initLen && !bestProg.empty() && verifyProgram(p, bestProg)) {
            wins++;
            totalSaved += (initLen - bestLen);
            (*pout) << "R " << p.id << " " << initLen << " " << bestLen << "\n";
            for (auto& x : bestProg) {
                (*pout) << (char)x[0] << " " << x[1] << " " << x[2] << " " << x[3] << "\n";
            }
            pout->flush();
        }
        if (bestVSetLen < initLen && bestVSetLen < bestLen && !bestVSet.empty()) {
            vsetWins++;
            (*pvset) << "V " << p.id << " " << initLen << " " << bestVSetLen;
            for (u64 v : bestVSet) (*pvset) << " " << v;
            (*pvset) << "\n";
            pvset->flush();
        }
    }

    cerr << "=== TRIWALK_V8 SUMMARY wins=" << wins << " saved=" << totalSaved
         << " vsetWins=" << vsetWins << " dt=" << fixed << setprecision(1) << (now() - tAll) << "s ===\n";
    return 0;
}
