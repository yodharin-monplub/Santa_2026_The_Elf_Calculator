// lns_p34: Multi-Root Plateau LNS + Quotient-Remainder Repair + 48/320 Topological Beam Register Scheduler
// Standardized P/R/V I/O and exact verifyProgram() referee matching triwalk_v5.
#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace std;
typedef long long ll;
typedef unsigned long long u64;
typedef __int128 LL;

struct Puzzle {
    string id;
    vector<u64> start, targets;
    u64 L;
    int regs;
    vector<array<int, 4>> prog;
    vector<vector<array<int, 4>>> alts;
};

static bool readBlock(istream& in, Puzzle& p) {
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
    while (in >> ws) {
        int c = in.peek();
        if (c != 'A') break;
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
    }
    return true;
}

static bool verifyProgram(const Puzzle& P, const vector<array<int, 4>>& prog) {
    if (prog.size() > 4096) return false;
    vector<u64> regs(P.regs, 0);
    vector<char> def(P.regs, 0);
    unordered_set<u64> seen;
    seen.reserve(prog.size() * 2 + P.start.size() + 16);
    for (size_t i = 0; i < P.start.size(); i++) {
        if ((int)i >= P.regs || P.start[i] == 0 || P.start[i] > P.L) return false;
        regs[i] = P.start[i];
        def[i] = 1;
        seen.insert(P.start[i]);
    }
    for (const auto& ins : prog) {
        int op = ins[0], i = ins[1], j = ins[2], d = ins[3];
        if (i < 0 || j < 0 || d < 0 || i >= P.regs || j >= P.regs || d >= P.regs) return false;
        if (!def[i] || !def[j]) return false;
        u64 a = regs[i], b = regs[j], v = 0;
        if (op == '+') {
            if (a > P.L - b) return false;
            v = a + b;
        } else if (op == '-') {
            if (a <= b) return false;
            v = a - b;
        } else if (op == '*') {
            if (b != 0 && a > P.L / b) return false;
            v = a * b;
        } else if (op == '/') {
            if (b == 0 || a % b != 0) return false;
            v = a / b;
        } else {
            return false;
        }
        if (v < 1 || v > P.L) return false;
        regs[d] = v;
        def[d] = 1;
        seen.insert(v);
    }
    for (u64 t : P.targets) {
        if (!seen.count(t)) return false;
    }
    return true;
}

struct HSet {
    vector<ll> t;
    int mask;
    vector<int> log;
    HSet(int cap = 2048) {
        int s = 1;
        while (s < cap * 2) s <<= 1;
        t.assign(s, 0);
        mask = s - 1;
    }
    static inline unsigned h(ll x) {
        unsigned long long z = (unsigned long long)x * 0x9E3779B97F4A7C15ULL;
        return (unsigned)(z >> 32);
    }
    inline bool has(ll x) const {
        int i = h(x) & mask;
        while (t[i]) {
            if (t[i] == x) return true;
            i = (i + 1) & mask;
        }
        return false;
    }
    inline void add(ll x) {
        int i = h(x) & mask;
        while (t[i]) {
            if (t[i] == x) return;
            i = (i + 1) & mask;
        }
        t[i] = x;
        log.push_back(i);
    }
    size_t mark() const { return log.size(); }
    void rollback(size_t m) {
        while (log.size() > m) {
            t[log.back()] = 0;
            log.pop_back();
        }
    }
};

static mt19937_64 rng;
static ll LIM;

static inline bool derivable(ll x, const vector<ll>& D, const HSet& hs) {
    for (ll a : D) {
        if (a < x) { if (hs.has(x - a)) return true; }
        else if (a > x) { if (hs.has(a - x)) return true; }
        if (x % a == 0 && hs.has(x / a)) return true;
        if ((LL)a * x <= LIM && hs.has(a * x)) return true;
    }
    return false;
}

static bool derive(ll x, const vector<ll>& D, const HSet& hs, char& op, ll& p, ll& q) {
    for (ll a : D) {
        if (a < x && hs.has(x - a)) { op = '+'; p = a; q = x - a; return true; }
        if (a > x && hs.has(a - x)) { op = '-'; p = a; q = a - x; return true; }
        if (x % a == 0 && hs.has(x / a)) { op = '*'; p = a; q = x / a; return true; }
        if ((LL)a * x <= LIM && hs.has(a * x)) { op = '/'; p = a * x; q = a; return true; }
    }
    return false;
}

static bool order_values(const vector<ll>& S, const vector<ll>& vals, const vector<double>& prio, vector<ll>& order) {
    vector<ll> D(S.begin(), S.end());
    HSet hs(2048);
    for (ll s : S) hs.add(s);
    vector<int> idx(vals.size());
    iota(idx.begin(), idx.end(), 0);
    sort(idx.begin(), idx.end(), [&](int a, int b) { return prio[a] < prio[b]; });
    vector<char> done(vals.size(), 0);
    order.clear();
    size_t cnt = 0, start = 0;
    while (cnt < vals.size()) {
        bool prog = false;
        while (start < idx.size() && done[idx[start]]) start++;
        for (size_t z = start; z < idx.size(); z++) {
            int i = idx[z];
            if (done[i]) continue;
            if (hs.has(vals[i])) {
                done[i] = 1;
                cnt++;
                prog = true;
                break;
            }
            if (derivable(vals[i], D, hs)) {
                done[i] = 1;
                cnt++;
                D.push_back(vals[i]);
                hs.add(vals[i]);
                order.push_back(vals[i]);
                prog = true;
                break;
            }
        }
        if (!prog) return false;
    }
    return true;
}

struct Built {
    vector<ll> vals;
    vector<char> op;
    vector<int> a, b;
};

static int peak_of(const Built& B, int ns) {
    int n = (int)B.vals.size();
    vector<int> last(n, -1);
    for (int k = ns; k < n; k++) {
        last[B.a[k]] = max(last[B.a[k]], k);
        last[B.b[k]] = max(last[B.b[k]], k);
    }
    vector<int> diff(n + 2, 0);
    for (int j = 0; j < n; j++) {
        if (last[j] > j) {
            int from = max(j + 1, ns);
            if (from <= last[j] - 1) {
                diff[from]++;
                diff[last[j]]--;
            }
        }
    }
    int peak = 0, cur = 0;
    for (int k = 0; k < n; k++) {
        cur += diff[k];
        if (k >= ns) peak = max(peak, cur + 1);
    }
    return peak;
}

static bool build(const vector<ll>& S, const vector<ll>& order, Built& B, int& peak) {
    int ns = (int)S.size();
    B.vals.assign(S.begin(), S.end());
    B.op.assign(ns, 0);
    B.a.assign(ns, -1);
    B.b.assign(ns, -1);
    unordered_map<ll, int> pos;
    pos.reserve(order.size() * 2 + ns + 16);
    for (int i = 0; i < ns; i++) pos.emplace(S[i], i);
    vector<ll> D(S.begin(), S.end());
    HSet hs(2048);
    for (ll s : S) hs.add(s);
    for (ll x : order) {
        char op;
        ll p, q;
        if (!derive(x, D, hs, op, p, q)) return false;
        B.vals.push_back(x);
        B.op.push_back(op);
        B.a.push_back(pos[p]);
        B.b.push_back(pos[q]);
        pos.emplace(x, (int)B.vals.size() - 1);
        D.push_back(x);
        hs.add(x);
    }
    peak = peak_of(B, ns);
    return true;
}

static Built apply_order(const Built& B, int ns, const vector<int>& order) {
    int n = (int)B.vals.size();
    vector<int> pos(n);
    for (int i = 0; i < ns; i++) pos[i] = i;
    for (int i = 0; i < (int)order.size(); i++) pos[order[i]] = ns + i;
    Built R;
    R.vals.resize(n);
    R.op.resize(n);
    R.a.resize(n);
    R.b.resize(n);
    for (int i = 0; i < ns; i++) {
        R.vals[i] = B.vals[i];
        R.op[i] = 0;
        R.a[i] = R.b[i] = -1;
    }
    for (int c = ns; c < n; c++) {
        int p = pos[c];
        R.vals[p] = B.vals[c];
        R.op[p] = B.op[c];
        R.a[p] = pos[B.a[c]];
        R.b[p] = pos[B.b[c]];
    }
    return R;
}

static bool reorder(Built& B, int ns, int tries) {
    int n = (int)B.vals.size();
    vector<int> users(n, 0);
    for (int k = ns; k < n; k++) {
        users[B.a[k]]++;
        if (B.b[k] != B.a[k]) users[B.b[k]]++;
    }
    for (int t = 0; t < tries; t++) {
        vector<int> rem(users), order;
        order.reserve(n - ns);
        vector<char> done(n, 0);
        for (int i = 0; i < ns; i++) done[i] = 1;
        vector<unsigned> noise(n);
        for (auto& x : noise) x = (unsigned)(rng() & 1023);
        for (int step = ns; step < n; step++) {
            int best = -1;
            long bs = 0;
            for (int c = ns; c < n; c++) {
                if (done[c] || !done[B.a[c]] || !done[B.b[c]]) continue;
                int delta = (rem[c] > 0 ? 1 : 0);
                if (rem[B.a[c]] == 1) delta--;
                if (B.b[c] != B.a[c] && rem[B.b[c]] == 1) delta--;
                long sc = (long)delta * 1000000 + (t == 0 ? c : (long)noise[c] * 1000 + c);
                if (best < 0 || sc < bs) {
                    best = c;
                    bs = sc;
                }
            }
            if (best < 0) return false;
            done[best] = 1;
            order.push_back(best);
            rem[B.a[best]]--;
            if (B.b[best] != B.a[best]) rem[B.b[best]]--;
        }
        Built R = apply_order(B, ns, order);
        if (peak_of(R, ns) <= 48) {
            B = std::move(R);
            return true;
        }
    }
    return false;
}

// 48/320-wide exact topological beam register scheduler over fixed derivation DAG in B
static bool beam_reorder(Built& B, int ns, int beamW, int maxPeak, int& bestPeakOut) {
    int n = (int)B.vals.size();
    int N = n - ns;
    if (N <= 0) {
        bestPeakOut = 0;
        return true;
    }
    const int NW = (N + 63) / 64;
    if (NW > 16) return false;

    vector<int> users(n, 0);
    for (int k = ns; k < n; k++) {
        users[B.a[k]]++;
        if (B.b[k] != B.a[k]) users[B.b[k]]++;
    }
    int initLive = 0;
    for (int i = 0; i < ns; i++) if (users[i] > 0) initLive++;
    if (initLive > maxPeak) return false;

    vector<u64> zob(N);
    for (int i = 0; i < N; i++) {
        u64 z = (u64)(i + 1) * 0x9E3779B97F4A7C15ULL;
        z ^= z >> 30; z *= 0xBF58476D1CE4E5B9ULL;
        z ^= z >> 27; z *= 0x94D049BB133111EBULL;
        z ^= z >> 31;
        zob[i] = z;
    }

    struct State {
        array<u64, 16> done{};
        u64 zhash = 0;
        vector<uint16_t> rem;
        int curLive = 0;
        int peakLive = 0;
    };
    struct ParentLink {
        int prevIdx;
        int node;
    };

    State init;
    init.rem.assign(n, 0);
    for (int i = 0; i < n; i++) init.rem[i] = (uint16_t)users[i];
    init.curLive = initLive;
    init.peakLive = initLive;

    vector<State> beam;
    beam.push_back(std::move(init));
    vector<vector<ParentLink>> layers(N);

    for (int step = 0; step < N; step++) {
        struct Cand {
            int bi;
            int c;
            int freed;
            int needNow;
            int nextLive;
            int newPeak;
            u64 zhash;
            uint64_t key;
        };
        vector<Cand> cands;
        cands.reserve(beam.size() * 16);

        for (int bi = 0; bi < (int)beam.size(); bi++) {
            const State& st = beam[bi];
            for (int ci = 0; ci < N; ci++) {
                if ((st.done[ci >> 6] >> (ci & 63)) & 1ULL) continue;
                int c = ns + ci;
                int pa = B.a[c], pb = B.b[c];
                if (pa >= ns) {
                    int pai = pa - ns;
                    if (!((st.done[pai >> 6] >> (pai & 63)) & 1ULL)) continue;
                }
                if (pb >= ns) {
                    int pbi = pb - ns;
                    if (!((st.done[pbi >> 6] >> (pbi & 63)) & 1ULL)) continue;
                }
                int freed = (st.rem[pa] == 1 ? 1 : 0) + (pb != pa && st.rem[pb] == 1 ? 1 : 0);
                int needNow = st.curLive - freed + 1;
                int newPeak = max(st.peakLive, needNow);
                if (newPeak > maxPeak + 4) continue;
                int nextLive = st.curLive - freed + (users[c] > 0 ? 1 : 0);
                uint64_t kscore = ((uint64_t)newPeak << 40) | ((uint64_t)nextLive << 24) |
                                  ((uint64_t)(2 - freed) << 16) | (uint64_t)ci;
                cands.push_back({bi, c, freed, needNow, nextLive, newPeak, st.zhash ^ zob[ci], kscore});
            }
        }
        if (cands.empty()) return false;
        sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) { return x.key < y.key; });

        vector<State> nextBeam;
        nextBeam.reserve(beamW);
        layers[step].clear();
        unordered_map<u64, vector<int>> dedup;
        dedup.reserve(beamW * 3 + 16);

        for (const auto& cd : cands) {
            if (cd.newPeak > maxPeak && !nextBeam.empty() && nextBeam.back().peakLive <= maxPeak) break;
            int ci = cd.c - ns;
            array<u64, 16> ndone = beam[cd.bi].done;
            ndone[ci >> 6] |= 1ULL << (ci & 63);
            bool dup = false;
            auto it = dedup.find(cd.zhash);
            if (it != dedup.end()) {
                for (int idx : it->second) {
                    bool eq = true;
                    for (int w = 0; w < NW; w++) if (nextBeam[idx].done[w] != ndone[w]) { eq = false; break; }
                    if (eq) { dup = true; break; }
                }
            }
            if (dup) continue;

            State nst;
            nst.done = ndone;
            nst.zhash = cd.zhash;
            nst.rem = beam[cd.bi].rem;
            nst.rem[B.a[cd.c]]--;
            if (B.b[cd.c] != B.a[cd.c]) nst.rem[B.b[cd.c]]--;
            nst.curLive = cd.nextLive;
            nst.peakLive = cd.newPeak;

            int newIdx = (int)nextBeam.size();
            dedup[cd.zhash].push_back(newIdx);
            nextBeam.push_back(std::move(nst));
            layers[step].push_back({cd.bi, cd.c});
            if ((int)nextBeam.size() >= beamW) break;
        }
        beam.swap(nextBeam);
    }

    int bestIdx = -1, minPk = INT_MAX;
    for (int i = 0; i < (int)beam.size(); i++) {
        if (beam[i].peakLive < minPk) {
            minPk = beam[i].peakLive;
            bestIdx = i;
        }
    }
    bestPeakOut = min(bestPeakOut, minPk);
    if (bestIdx < 0 || minPk > maxPeak) return false;

    vector<int> order(N);
    int cur = bestIdx;
    for (int step = N - 1; step >= 0; step--) {
        order[step] = layers[step][cur].node;
        cur = layers[step][cur].prevIdx;
    }
    Built R = apply_order(B, ns, order);
    if (peak_of(R, ns) <= maxPeak) {
        B = std::move(R);
        return true;
    }
    return false;
}

static bool emit_regs(const Puzzle& P, const Built& B, const vector<int>& startInitReg, int ns, vector<array<int, 4>>& out) {
    int n = (int)B.vals.size();
    int N = n - ns;
    vector<int> lastU(n, -1);
    for (int k = ns; k < n; k++) {
        lastU[B.a[k]] = k - ns;
        lastU[B.b[k]] = k - ns;
    }
    vector<int> reg(n, -1), occ(P.regs, -1);
    for (int i = 0; i < ns; i++) {
        if (lastU[i] >= 0) {
            int r0 = startInitReg[i];
            reg[i] = r0;
            occ[r0] = i;
        }
    }
    out.clear();
    out.reserve(N);
    for (int i = 0; i < N; i++) {
        int x = ns + i;
        int a = B.a[x], b = B.b[x];
        int r1 = reg[a], r2 = reg[b];
        if (r1 < 0 || r2 < 0) return false;
        if (lastU[a] == i) occ[r1] = -1;
        if (lastU[b] == i) occ[r2] = -1;
        int d = -1;
        for (int r = 0; r < P.regs; r++) {
            if (occ[r] < 0) {
                d = r;
                break;
            }
        }
        if (d < 0) return false;
        out.push_back({(int)(unsigned char)B.op[x], r1, r2, d});
        reg[x] = d;
        if (lastU[x] > i) occ[d] = x;
    }
    return verifyProgram(P, out);
}

static void branches(ll u, const vector<ll>& D, vector<ll>& out) {
    out.clear();
    for (ll d : D) {
        if (u > d) out.push_back(u - d);
        if (d > u) out.push_back(d - u);
        if ((LL)u + d <= LIM) out.push_back(u + d);
        if (u % d == 0) out.push_back(u / d);
        if (d % u == 0) out.push_back(d / u);
        if ((LL)u * d <= LIM) out.push_back(u * d);
    }
    if (u % 2 == 0) out.push_back(u / 2);
    ll r = (ll)sqrtl((long double)u);
    while (r * r > u) r--;
    while ((r + 1) * (r + 1) <= u) r++;
    if (r * r == u) out.push_back(r);
}

struct Solver {
    Puzzle P;
    vector<ll> S, T;
    vector<int> startInitReg;
    HSet tset;
    vector<ll> V;
    HSet P1{1 << 18};
    Built best;
    vector<array<int, 4>> bestProg, eqProg;
    int origLen = 0;
    int SLACK = 2;
    double PUP = 0.02;
    long RESET = 30000;

    void buildP1(const vector<ll>& D) {
        P1.rollback(0);
        int n = (int)D.size();
        for (int i = 0; i < n; i++) {
            for (int j = i; j < n; j++) {
                ll a = D[i], b = D[j];
                if (a < b) swap(a, b);
                if ((LL)a + b <= LIM) P1.add(a + b);
                if ((LL)a * b <= LIM) P1.add(a * b);
                if (a > b) P1.add(a - b);
                if (a % b == 0) P1.add(a / b);
                if (P1.log.size() > (size_t)(P1.mask / 2)) return;
            }
        }
    }

    bool make(ll u, int b, vector<ll>& D, HSet& hs, vector<ll>& W) {
        if (derivable(u, D, hs)) return true;
        if (b <= 0) return false;
        buildP1(D);
        vector<ll> br;
        branches(u, D, br);
        vector<ll> order(br);
        shuffle(order.begin(), order.end(), rng);
        for (ll x : order) {
            if (x > 0 && !hs.has(x) && P1.has(x)) {
                W.push_back(x); D.push_back(x); hs.add(x);
                return true;
            }
        }
        if (b < 2) return false;

        vector<ll> br2;
        for (ll x : order) {
            if (x <= 0 || hs.has(x) || x > LIM) continue;
            branches(x, D, br2);
            for (ll y : br2) {
                if (y > 0 && y != x && !hs.has(y) && P1.has(y)) {
                    W.push_back(y); W.push_back(x);
                    D.push_back(y); hs.add(y);
                    D.push_back(x); hs.add(x);
                    return true;
                }
            }
        }

        for (int i : P1.log) {
            ll x = P1.t[i];
            if (hs.has(x)) continue;
            ll c[4]; int nc = 0;
            if (u > x) c[nc++] = u - x;
            if (x > u) c[nc++] = x - u;
            if (u % x == 0) c[nc++] = u / x;
            if ((LL)u * x <= LIM) c[nc++] = u * x;
            for (int k = 0; k < nc; k++) {
                ll y = c[k];
                if (y > 0 && !hs.has(y) && P1.has(y)) {
                    W.push_back(x); D.push_back(x); hs.add(x);
                    if (y != x) { W.push_back(y); D.push_back(y); hs.add(y); }
                    return true;
                }
            }
        }

        // Bilinear quotient-remainder u = q*d +/- r repair
        for (ll d : D) {
            if (d < 2 || d >= u) continue;
            ll q = u / d, r = u % d;
            if (r > 0) {
                if ((hs.has(q) || P1.has(q)) && (hs.has(r) || P1.has(r))) {
                    ll Pp = q * d;
                    if (Pp != u && Pp <= LIM) {
                        int need = (!hs.has(q) ? 1 : 0) + (!hs.has(r) && r != q ? 1 : 0) + (!hs.has(Pp) ? 1 : 0);
                        if (need > 0 && need <= b) {
                            if (!hs.has(q)) { W.push_back(q); D.push_back(q); hs.add(q); }
                            if (!hs.has(r)) { W.push_back(r); D.push_back(r); hs.add(r); }
                            if (!hs.has(Pp)) { W.push_back(Pp); D.push_back(Pp); hs.add(Pp); }
                            return true;
                        }
                    }
                }
                ll r2 = d - r;
                if ((LL)u + r2 <= LIM) {
                    ll q2 = q + 1;
                    if ((LL)q2 * d <= LIM && (hs.has(q2) || P1.has(q2)) && (hs.has(r2) || P1.has(r2))) {
                        ll Pp = q2 * d;
                        if (Pp != u) {
                            int need = (!hs.has(q2) ? 1 : 0) + (!hs.has(r2) && r2 != q2 ? 1 : 0) + (!hs.has(Pp) ? 1 : 0);
                            if (need > 0 && need <= b) {
                                if (!hs.has(q2)) { W.push_back(q2); D.push_back(q2); hs.add(q2); }
                                if (!hs.has(r2)) { W.push_back(r2); D.push_back(r2); hs.add(r2); }
                                if (!hs.has(Pp)) { W.push_back(Pp); D.push_back(Pp); hs.add(Pp); }
                                return true;
                            }
                        }
                    }
                }
            }
        }

        if (b < 3 || (rng() % 16)) return false;
        int lim = 0;
        for (ll w : order) {
            if (w <= 0 || hs.has(w) || ++lim > 40) break;
            for (int i : P1.log) {
                ll x = P1.t[i];
                if (hs.has(x) || x == w) continue;
                ll c[4]; int nc = 0;
                if (w > x) c[nc++] = w - x;
                if (x > w) c[nc++] = x - w;
                if (w % x == 0) c[nc++] = w / x;
                if ((LL)w * x <= LIM) c[nc++] = w * x;
                for (int k = 0; k < nc; k++) {
                    ll y = c[k];
                    if (y > 0 && y != w && !hs.has(y) && P1.has(y)) {
                        W.push_back(x); D.push_back(x); hs.add(x);
                        if (y != x) { W.push_back(y); D.push_back(y); hs.add(y); }
                        W.push_back(w); D.push_back(w); hs.add(w);
                        return true;
                    }
                }
            }
        }
        return false;
    }

    static void closure(vector<ll>& D, HSet& hs, vector<ll>& U) {
        bool ch = true;
        while (ch && !U.empty()) {
            ch = false;
            for (size_t i = 0; i < U.size();) {
                if (derivable(U[i], D, hs)) {
                    D.push_back(U[i]);
                    hs.add(U[i]);
                    U.erase(U.begin() + i);
                    ch = true;
                } else {
                    i++;
                }
            }
        }
    }

    void run(double secs, bool verbose) {
        tset = HSet(2048);
        for (ll t : T) tset.add(t);
        int ns = (int)S.size();
        auto t0 = chrono::steady_clock::now();
        long it = 0, gains = 0, side = 0, nfixed = 0, beamfixed = 0;

        Built B;
        int peak = 0;
        if (!build(S, V, B, peak)) return;
        vector<ll> bestV = V;
        best = B;
        bestProg = P.prog;
        long lastImp = 0;

        while (true) {
            if (it - lastImp > RESET && V.size() > bestV.size()) {
                V = bestV;
                build(S, V, B, peak);
                lastImp = it;
            }
            if ((it & 7) == 0) {
                double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
                if (el > secs) break;
            }
            it++;
            int n = (int)B.vals.size();
            if (n <= ns) break;

            vector<vector<int>> cons(n);
            for (int k = ns; k < n; k++) {
                cons[B.a[k]].push_back(k);
                if (B.b[k] != B.a[k]) cons[B.b[k]].push_back(k);
            }

            vector<char> inR(n, 0);
            vector<int> R;
            int nroots = (rng() % 10 < 3) ? 2 : 1;
            for (int q = 0; q < nroots; q++) {
                int r = ns + (int)(rng() % (n - ns));
                if (!inR[r]) { inR[r] = 1; R.push_back(r); }
            }
            bool ch = true;
            int cap = (rng() % 8 == 0) ? 8 + (int)(rng() % 16) : 3 + (int)(rng() % 8);
            while (ch && (int)R.size() < cap) {
                ch = false;
                for (size_t z = 0; z < R.size() && (int)R.size() < cap; z++) {
                    int x = R[z];
                    for (int p : {B.a[x], B.b[x]}) {
                        if (p < ns || inR[p]) continue;
                        bool priv = true;
                        for (int c : cons[p]) if (!inR[c]) { priv = false; break; }
                        if (priv) { inR[p] = 1; R.push_back(p); ch = true; }
                    }
                }
            }
            int tR = 0;
            for (int x : R) if (tset.has(B.vals[x])) tR++;
            int nonT = (int)R.size() - tR;
            bool plateau = (rng() % 2) != 0;
            int budget = nonT - 1 + (plateau ? 1 : 0) + ((rng() % 4 == 0) ? 1 + (int)(rng() % SLACK) : 0);
            if (budget < 0) continue;

            vector<ll> D(S.begin(), S.end());
            HSet hs(2048);
            for (ll s : S) hs.add(s);
            vector<ll> U;
            for (int k = ns; k < n; k++) if (!inR[k]) U.push_back(B.vals[k]);
            for (int x : R) if (tset.has(B.vals[x])) U.push_back(B.vals[x]);
            closure(D, hs, U);

            vector<ll> W;
            bool ok = true;
            while (!U.empty()) {
                ll u = U.front();
                int nb = min(3, budget - (int)W.size());
                if (nb < 0 || !make(u, nb, D, hs, W)) { ok = false; break; }
                closure(D, hs, U);
            }
            if (!ok || (int)W.size() > budget) continue;

            int newlen = (n - ns) - (int)R.size() + tR + (int)W.size();
            if (newlen > (int)bestV.size() + SLACK) continue;

            vector<ll> vals;
            vector<double> prio;
            int rmin = *min_element(R.begin(), R.end());
            for (int k = ns; k < n; k++) {
                if (!inR[k] || tset.has(B.vals[k])) {
                    vals.push_back(B.vals[k]);
                    prio.push_back((double)k);
                }
            }
            for (size_t j = 0; j < W.size(); j++) {
                vals.push_back(W[j]);
                prio.push_back(rmin - 0.5 + 0.001 * j);
            }
            {
                HSet sx(2048);
                for (ll s : S) sx.add(s);
                vector<ll> v2;
                vector<double> p2;
                for (size_t j = 0; j < vals.size(); j++) {
                    if (!sx.has(vals[j])) {
                        sx.add(vals[j]);
                        v2.push_back(vals[j]);
                        p2.push_back(prio[j]);
                    }
                }
                vals.swap(v2);
                prio.swap(p2);
            }

            vector<ll> order;
            if (!order_values(S, vals, prio, order)) continue;
            Built B2;
            int pk = 0;
            if (!build(S, order, B2, pk)) continue;

            if (pk > P.regs) {
                if ((int)order.size() > (int)bestV.size() + SLACK) continue;
                if (reorder(B2, ns, 4)) {
                    nfixed++;
                    order.assign(B2.vals.begin() + ns, B2.vals.end());
                } else {
                    int bpk = pk;
                    bool bOK = false;
                    if (pk <= P.regs + 4) {
                        bOK = beam_reorder(B2, ns, 48, P.regs, bpk);
                        if (!bOK && bpk <= P.regs + 2) bOK = beam_reorder(B2, ns, 320, P.regs, bpk);
                    }
                    if (!bOK) continue;
                    beamfixed++;
                    order.assign(B2.vals.begin() + ns, B2.vals.end());
                }
            }

            if ((int)order.size() > (int)bestV.size() + SLACK) continue;
            if (order.size() > V.size() && uniform_real_distribution<double>(0, 1)(rng) > PUP) continue;

            if (order.size() < bestV.size()) {
                vector<array<int, 4>> candProg;
                if (!emit_regs(P, B2, startInitReg, ns, candProg)) continue;
                gains += (long)(bestV.size() - order.size());
                bestV = order;
                best = B2;
                bestProg = std::move(candProg);
                lastImp = it;
            } else {
                side++;
                if ((int)order.size() == origLen) {
                    vector<array<int, 4>> candProg;
                    if (emit_regs(P, B2, startInitReg, ns, candProg) && candProg != bestProg) {
                        eqProg = std::move(candProg);
                    }
                }
            }
            V = order;
            B = B2;
        }
        if (verbose) {
            cerr << P.id << " it=" << it << " side=" << side << " gain=" << gains
                 << " regfix=" << nfixed << " beamfix=" << beamfixed
                 << " | " << origLen << " -> " << bestProg.size() << "\n";
        }
    }
};

static bool extractValues(const Puzzle& p, const vector<array<int, 4>>& prog,
                          vector<ll>& uniqS, vector<int>& initReg, vector<ll>& outV) {
    vector<u64> regs(p.regs, 0);
    vector<char> def(p.regs, 0);
    unordered_set<u64> seen;
    uniqS.clear();
    initReg.clear();
    outV.clear();
    for (size_t i = 0; i < p.start.size(); i++) {
        regs[i] = p.start[i];
        def[i] = 1;
        if (seen.insert(p.start[i]).second) {
            uniqS.push_back((ll)p.start[i]);
            initReg.push_back((int)i);
        }
    }
    for (const auto& x : prog) {
        if (x[1] < 0 || x[2] < 0 || x[3] < 0 || x[1] >= p.regs || x[2] >= p.regs || x[3] >= p.regs) return false;
        if (!def[x[1]] || !def[x[2]]) return false;
        u64 a = regs[x[1]], b = regs[x[2]], r = 0;
        if (x[0] == '+') r = (a <= p.L - b) ? a + b : 0;
        else if (x[0] == '-') r = (a > b) ? a - b : 0;
        else if (x[0] == '*') r = (b == 0 || a <= p.L / b) ? a * b : 0;
        else r = (b && a % b == 0) ? a / b : 0;
        if (!r || r > p.L) return false;
        regs[x[3]] = r;
        def[x[3]] = 1;
        if (seen.insert(r).second) outV.push_back((ll)r);
    }
    for (u64 t : p.targets) if (!seen.count(t)) return false;
    return true;
}

int main(int argc, char** argv) {
    double secs = 5.0;
    u64 seed = 1;
    int slack = 2;
    double pup = 0.02;
    long reset = 30000;
    bool verbose = false;
    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        if (a == "--time" && i + 1 < argc) secs = atof(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
        else if (a == "--slack" && i + 1 < argc) slack = atoi(argv[++i]);
        else if (a == "--pup" && i + 1 < argc) pup = atof(argv[++i]);
        else if (a == "--reset" && i + 1 < argc) reset = atol(argv[++i]);
        else if (a == "--verbose") verbose = true;
    }
    ios::sync_with_stdio(false);
    Puzzle p;
    u64 idx = 0;
    while (readBlock(cin, p)) {
        rng.seed((seed * 0x9E3779B97F4A7C15ULL) ^ (hash<string>{}(p.id) + idx++));
        Solver s;
        s.P = p;
        s.SLACK = slack;
        s.PUP = pup;
        s.RESET = reset;
        s.origLen = (int)p.prog.size();
        LIM = (ll)p.L;
        if (!extractValues(p, p.prog, s.S, s.startInitReg, s.V)) {
            if (verbose) cerr << p.id << " extract-skip\n";
            continue;
        }
        s.T.assign(p.targets.begin(), p.targets.end());
        s.run(secs, verbose);
        if ((int)s.bestProg.size() < s.origLen && verifyProgram(p, s.bestProg)) {
            cout << "R " << p.id << " " << s.origLen << " " << s.bestProg.size() << "\n";
            for (const auto& x : s.bestProg) cout << (char)x[0] << " " << x[1] << " " << x[2] << " " << x[3] << "\n";
            cout.flush();
        } else if (!s.eqProg.empty() && (int)s.eqProg.size() == s.origLen && verifyProgram(p, s.eqProg)) {
            cout << "V " << p.id << " " << s.origLen << " " << s.eqProg.size() << "\n";
            for (const auto& x : s.eqProg) cout << (char)x[0] << " " << x[1] << " " << x[2] << " " << x[3] << "\n";
            cout.flush();
        }
    }
    return 0;
}
