// triwalk_pp: Upgraded Value-Set Annealing Engine (Model 20)
// Upgrades over triwalk.cpp:
// 1. Multi-lineage value-set crossover (inline A-blocks) with MV=768, MT=32768.
// 2. 3-stage 48-register scheduler: fast pressure-aware list scheduling + bottleneck-focused SA
//    + selective cheap-rematerialization fallback, plus --sched-only mode.
// 3. Upgraded rebuildMove(): removes 2^40 cutoff, widens A*B+-R window to [-6,6], adds exact
//    quotient-remainder scan over K, and adds shared-helper replacement (helperSwapMove).
// 4. PairTable hot-candidate sampling (cnt >= 3) + 21-bit table for large sets.
// 5. Built-in exact verifyProgram() referee on every emitted solution.
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <queue>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
using namespace std;
typedef unsigned long long u64;
typedef long long ll;

static bool CPU_CLOCK = false;
static inline double now() {
    timespec t;
    clock_gettime(CPU_CLOCK ? CLOCK_PROCESS_CPUTIME_ID : CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

struct Rng {
    u64 s;
    u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    u64 operator()(u64 n) { return (u64)(((unsigned __int128)next() * n) >> 64); }
    double u() { return (next() >> 11) * 0x1.0p-53; }
} rng{88172645463325252ULL};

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

static const int MV = 768, MT = 1 << 15, HC_BITS = 13, HC = 1 << HC_BITS;
static inline u64 hsh(u64 v) { return v * 0x9E3779B97F4A7C15ULL; }

struct PairTable {
    int bits = 0;
    u64 mask = 0;
    vector<u64> key;
    vector<int> cnt, pos, hpos;
    size_t used = 0;
    vector<u64> cand, hot;

    void init(int b) {
        bits = b;
        mask = (1ULL << b) - 1;
        key.assign(mask + 1, 0);
        cnt.assign(mask + 1, 0);
        pos.assign(mask + 1, -1);
        hpos.assign(mask + 1, -1);
        used = 0;
        cand.clear();
        hot.clear();
    }
    inline size_t find(u64 v) const {
        size_t i = hsh(v) >> (64 - bits);
        while (key[i] && key[i] != v) i = (i + 1) & mask;
        return i;
    }
    inline void inc(u64 v) {
        size_t i = find(v);
        if (!key[i]) { key[i] = v; used++; }
        int c = ++cnt[i];
        if (c == 2) {
            pos[i] = (int)cand.size();
            cand.push_back(v);
        } else if (c == 3) {
            hpos[i] = (int)hot.size();
            hot.push_back(v);
        }
    }
    inline void dec(u64 v) {
        size_t i = find(v);
        if (!key[i] || cnt[i] <= 0) return;
        int c = --cnt[i];
        if (c == 2) {
            int p = hpos[i];
            if (p >= 0) {
                u64 last = hot.back();
                hot.pop_back();
                if (last != v) { hot[p] = last; hpos[find(last)] = p; }
                hpos[i] = -1;
            }
        } else if (c == 1) {
            int p = pos[i];
            if (p >= 0) {
                u64 last = cand.back();
                cand.pop_back();
                if (last != v) { cand[p] = last; pos[find(last)] = p; }
                pos[i] = -1;
            }
        }
    }
};

struct Engine {
    const Puzzle& P;
    u64 L;
    u64 val[MV];
    bool alive[MV], isS[MV], isT[MV];
    int apos[MV], al[MV];
    u64 av[MV];
    int nal = 0;
    vector<int> freeS;
    int nStart = 0, one = -1;

    u64 hk[HC];
    int16_t hv[HC];

    int16_t ta[MT], tb[MT], tc[MT], tx[MT];
    uint8_t tt[MT];
    int16_t tpa[MT], tpb[MT], tpc[MT];
    vector<int> freeT;
    int tHigh = 0, nTri = 0;

    vector<int> inc[MV];
    int deg[MV], crit[MV];
    PairTable pt;
    vector<int> zeroed;
    int sup[MV];

    ll stProp = 0, stU = 0, stSwap = 0, stUp = 0, stClos = 0, stClos2 = 0, stDown = 0;
    ll stReb = 0, stSched = 0, stSchedFail = 0, stBeamWin = 0, stRematWin = 0, stXover = 0, stXoverWin = 0;
    ll stHelper = 0, stHelperAcc = 0, stQuotHit = 0, stSpareShrink = 0;

    Engine(const Puzzle& p) : P(p), L(p.L) {
        memset(hk, 0, sizeof hk);
        memset(alive, 0, sizeof alive);
        memset(isS, 0, sizeof isS);
        memset(isT, 0, sizeof isT);
        for (int i = MV - 1; i >= 0; i--) freeS.push_back(i);
        for (int i = MT - 1; i >= 0; i--) freeT.push_back(i);
        memset(deg, 0, sizeof deg);
        memset(crit, 0, sizeof crit);
        memset(sup, -1, sizeof sup);
    }

    inline int look(u64 v) const {
        size_t i = hsh(v) >> (64 - HC_BITS);
        while (hk[i]) {
            if (hk[i] == v) return hv[i];
            i = (i + 1) & (HC - 1);
        }
        return -1;
    }
    void hput(u64 v, int s) {
        size_t i = hsh(v) >> (64 - HC_BITS);
        while (hk[i]) i = (i + 1) & (HC - 1);
        hk[i] = v;
        hv[i] = (int16_t)s;
    }
    void hdel(u64 v) {
        size_t i = hsh(v) >> (64 - HC_BITS);
        while (hk[i] != v) i = (i + 1) & (HC - 1);
        size_t j = i;
        for (;;) {
            j = (j + 1) & (HC - 1);
            if (!hk[j]) break;
            size_t k = hsh(hk[j]) >> (64 - HC_BITS);
            if (((j - k) & (HC - 1)) >= ((j - i) & (HC - 1))) {
                hk[i] = hk[j];
                hv[i] = hv[j];
                i = j;
            }
        }
        hk[i] = 0;
    }

    inline bool fre(int x) const { return isS[x] || x == one; }
    inline bool derives(int t, int x) const { return ta[t] != tb[t] || tc[t] == x; }
    int sole(int x) const {
        for (int t : inc[x]) if (derives(t, x)) return t;
        return -1;
    }
    inline void critAdd(int t, int x, int d) {
        int a = ta[t], b = tb[t], c = tc[t];
        if (a != x) crit[a] += d;
        if (b != x && b != a) crit[b] += d;
        if (c != x) crit[c] += d;
    }
    void addTri(int a, int b, int c, int type) {
        if (freeT.empty()) return;
        int t = freeT.back();
        freeT.pop_back();
        tHigh = max(tHigh, t + 1);
        nTri++;
        int D[3], nd = 0;
        if (a == b) D[nd++] = c;
        else { D[0] = a; D[1] = b; D[2] = c; nd = 3; }
        for (int i = 0; i < nd; i++) if (!fre(D[i]) && deg[D[i]] == 1) critAdd(sole(D[i]), D[i], -1);
        ta[t] = a; tb[t] = b; tc[t] = c; tt[t] = (uint8_t)type; tx[t] = a ^ b ^ c;
        tpa[t] = (int16_t)inc[a].size(); inc[a].push_back(t);
        if (b != a) { tpb[t] = (int16_t)inc[b].size(); inc[b].push_back(t); }
        tpc[t] = (int16_t)inc[c].size(); inc[c].push_back(t);
        for (int i = 0; i < nd; i++) {
            deg[D[i]]++;
            if (!fre(D[i]) && deg[D[i]] == 1) critAdd(t, D[i], +1);
        }
    }
    inline void unlinkAt(int x, int p) {
        int l = inc[x].back();
        inc[x].pop_back();
        if (p == (int)inc[x].size()) return;
        inc[x][p] = l;
        if (ta[l] == x) tpa[l] = (int16_t)p;
        else if (tb[l] == x) tpb[l] = (int16_t)p;
        else tpc[l] = (int16_t)p;
    }
    void delTri(int t) {
        int a = ta[t], b = tb[t], c = tc[t];
        int D[3], nd = 0;
        if (a == b) D[nd++] = c;
        else { D[0] = a; D[1] = b; D[2] = c; nd = 3; }
        for (int i = 0; i < nd; i++) if (!fre(D[i]) && deg[D[i]] == 1) critAdd(t, D[i], -1);
        unlinkAt(a, tpa[t]);
        if (b != a) unlinkAt(b, tpb[t]);
        unlinkAt(c, tpc[t]);
        for (int i = 0; i < nd; i++) {
            deg[D[i]]--;
            if (!fre(D[i]) && deg[D[i]] == 1) critAdd(sole(D[i]), D[i], +1);
        }
        freeT.push_back(t);
        nTri--;
    }

    struct Rel { int y, z, k; };
    Rel rel[4 * MV];
    int nrel = 0;

    void enumerate(u64 w) {
        nrel = 0;
        u64 Lw = L / w;
        int z;
        for (int i = 0; i < nal; i++) {
            u64 y = av[i];
            int s = al[i];
            if (y <= L - w && (z = look(w + y)) >= 0) rel[nrel++] = {s, z, 0};
            if (w > y) {
                u64 d = w - y;
                if (d >= y && (z = look(d)) >= 0) rel[nrel++] = {s, z, 1};
                if (y > 1) {
                    u64 q = w / y;
                    if (q >= y && q * y == w && (z = look(q)) >= 0) rel[nrel++] = {s, z, 3};
                }
            }
            if (w > 1 && y > 1 && y <= Lw && (z = look(w * y)) >= 0) rel[nrel++] = {s, z, 2};
        }
        if (w <= L - w && (z = look(w + w)) >= 0) rel[nrel++] = {-1, z, 4};
        if (w <= Lw && w > 1 && (z = look(w * w)) >= 0) rel[nrel++] = {-1, z, 5};
    }

    int addLight(u64 w) {
        int s = freeS.back();
        freeS.pop_back();
        val[s] = w;
        alive[s] = true;
        apos[s] = nal;
        al[nal] = s;
        av[nal] = w;
        nal++;
        hput(w, s);
        deg[s] = 0;
        crit[s] = 0;
        inc[s].clear();
        if (w == 1) one = s;
        for (int i = 0; i < nrel; i++) {
            auto& r = rel[i];
            switch (r.k) {
                case 0: addTri(r.y, s, r.z, 0); break;
                case 1: addTri(r.y, r.z, s, 0); break;
                case 2: addTri(r.y, s, r.z, 1); break;
                case 3: addTri(r.y, r.z, s, 1); break;
                case 4: addTri(s, s, r.z, 0); break;
                case 5: addTri(s, s, r.z, 1); break;
            }
        }
        return s;
    }
    void delLight(int s) {
        while (!inc[s].empty()) delTri(inc[s].back());
        hdel(val[s]);
        int p = apos[s];
        nal--;
        if (p != nal) {
            al[p] = al[nal];
            av[p] = av[nal];
            apos[al[p]] = p;
        }
        alive[s] = false;
        freeS.push_back(s);
        if (s == one) one = -1;
    }

    template <bool ADD>
    inline void pairs(u64 w) {
        u64 Lw = L / w;
        auto f = [&](u64 r) {
            if (ADD) pt.inc(r);
            else pt.dec(r);
        };
        for (int i = 0; i < nal; i++) {
            u64 y = av[i];
            if (y <= L - w) f(w + y);
            if (y <= Lw) f(w * y);
            if (w > y) {
                f(w - y);
                if (y > 1 && w % y == 0) f(w / y);
            } else if (y > w) {
                f(y - w);
                if (w > 1 && y % w == 0) f(y / w);
            }
        }
        if (!(w & 1)) f(w >> 1);
        u64 r = (u64)sqrtl((long double)w);
        while (r * r > w) r--;
        while ((r + 1) * (r + 1) <= w) r++;
        if (r * r == w && r > 1) f(r);
    }

    void rebuildPairs() {
        int b = 14;
        while ((1ULL << b) < (size_t)nal * nal * 5) b++;
        int maxB = (nal > 160) ? 21 : 20;
        pt.init(min(b, maxB));
        stReb++;
        int n = nal;
        for (nal = 0; nal < n;) {
            u64 w = av[nal];
            nal++;
            pairs<true>(w);
        }
    }

    void addFull(u64 w) { enumerate(w); addLight(w); pairs<true>(w); }
    void delFull(int s) { pairs<false>(val[s]); delLight(s); }
    int cost() const { return nal - nStart; }

    int16_t rem_[MT];
    uint8_t tk[MT];
    bool vis[MV];
    int que[MV];
    vector<int> startSlots;

    bool closureOK(int u) {
        stClos++;
        memcpy(rem_, tx, sizeof(int16_t) * tHigh);
        memset(tk, 0, tHigh);
        memset(vis, 0, sizeof vis);
        if (u >= 0) vis[u] = true;
        int qh = 0, qt = 0;
        for (int i = 0; i < nStart; i++) {
            int s = startSlots[i];
            vis[s] = true;
            que[qt++] = s;
        }
        if (one >= 0 && one != u && !vis[one]) {
            vis[one] = true;
            que[qt++] = one;
        }
        while (qh < qt) {
            int v = que[qh++];
            for (int t : inc[v]) {
                int th;
                if (ta[t] == tb[t]) {
                    if (ta[t] != v) continue;
                    th = tc[t];
                } else {
                    rem_[t] ^= v;
                    if (++tk[t] != 2) continue;
                    th = rem_[t];
                }
                if (!vis[th]) { vis[th] = true; que[qt++] = th; }
            }
        }
        return qt == nal - (u >= 0 ? 1 : 0);
    }

    void buildSupport() {
        for (int i = 0; i < nal; i++) sup[al[i]] = -1;
        vector<int> q;
        memset(vis, 0, sizeof vis);
        memcpy(rem_, tx, sizeof(int16_t) * tHigh);
        memset(tk, 0, tHigh);
        for (int s : startSlots) { vis[s] = true; q.push_back(s); }
        if (one >= 0 && !vis[one]) { vis[one] = true; q.push_back(one); }
        for (size_t h = 0; h < q.size(); h++) {
            int v = q[h];
            for (int t : inc[v]) {
                int th;
                if (ta[t] == tb[t]) {
                    if (ta[t] != v) continue;
                    th = tc[t];
                } else {
                    rem_[t] ^= v;
                    if (++tk[t] != 2) continue;
                    th = rem_[t];
                }
                if (!vis[th]) { vis[th] = true; sup[th] = t; q.push_back(th); }
            }
        }
    }

    bool lost[MV], gone[MV] = {};
    vector<int> L1, Q1;
    vector<pair<int, int>> ns;
    inline bool partnersOK(int t, int x) const {
        int a = ta[t], b = tb[t], c = tc[t];
        if (a == b) return c == x && !lost[a];
        return (a == x || !lost[a]) && (b == x || !lost[b]) && (c == x || !lost[c]);
    }
    int freeX = -1;

    bool tryRemove(int u) {
        stClos++;
        stClos2++;
        L1.clear();
        ns.clear();
        L1.push_back(u);
        lost[u] = true;
        for (size_t h = 0; h < L1.size(); h++) {
            int v = L1[h];
            for (int t : inc[v]) {
                int a = ta[t], b = tb[t], c = tc[t];
                if (a != v && sup[a] == t && !lost[a] && a != freeX) { lost[a] = true; L1.push_back(a); }
                if (b != v && sup[b] == t && !lost[b] && b != freeX) { lost[b] = true; L1.push_back(b); }
                if (c != v && sup[c] == t && !lost[c] && c != freeX) { lost[c] = true; L1.push_back(c); }
            }
        }
        size_t need = L1.size() - 1;
        Q1.clear();
        for (size_t i = 1; i < L1.size(); i++) {
            int x = L1[i];
            if (!lost[x]) continue;
            for (int t : inc[x]) {
                if (partnersOK(t, x)) {
                    lost[x] = false;
                    ns.push_back({x, t});
                    Q1.push_back(x);
                    break;
                }
            }
            while (!Q1.empty()) {
                int v = Q1.back();
                Q1.pop_back();
                for (int t : inc[v]) {
                    int a = ta[t], b = tb[t], c = tc[t];
                    for (int y : {a, b, c}) {
                        if (y != v && y != u && lost[y] && !gone[y] && partnersOK(t, y)) {
                            lost[y] = false;
                            ns.push_back({y, t});
                            Q1.push_back(y);
                        }
                    }
                }
            }
        }
        bool ok = ns.size() == need;
        for (int x : L1) lost[x] = false;
        return ok;
    }

    void commitRemove(int u) {
        auto touch = [&](int t) {
            if (t < 0) return;
            for (int y : {ta[t], tb[t], tc[t]}) zeroed.push_back(y);
        };
        for (auto& [x, t] : ns) { touch(sup[x]); sup[x] = t; }
        touch(sup[u]);
        delFull(u);
    }

    inline bool removable(int u) const { return !isS[u] && !isT[u]; }

    // ---------------- Upgraded 3-Stage 48-Register Scheduler ----------------
    double posv[MV];
    struct Sch {
        vector<int> seq;
        int da[MV], db[MV];
        uint8_t op[MV];
    } sc, bestOverflowSch;
    int idxOf[MV], lastU[MV];
    vector<int> die_;
    int liveAt_[MV];

    static inline int opOf(int t2, int kind) {
        return t2 == 0 ? (kind == 0 ? '+' : '-') : (kind == 0 ? '*' : '/');
    }

    bool initSchedule() {
        sc.seq.clear();
        typedef pair<double, int> PD;
        priority_queue<PD, vector<PD>, greater<PD>> pq;
        vector<char> inq(MV, 0), done(MV, 0);
        int anyS = startSlots[0];
        auto pushReady = [&](int v) {
            for (int t : inc[v]) {
                int a = ta[t], b = tb[t], c = tc[t];
                if (a == b) {
                    if (a == v && !inq[c]) { inq[c] = 1; pq.push({posv[c], c}); }
                    continue;
                }
                int cnt = done[a] + done[b] + done[c];
                if (cnt != 2) continue;
                int th = !done[a] ? a : (!done[b] ? b : c);
                if (!inq[th]) { inq[th] = 1; pq.push({posv[th], th}); }
            }
        };
        for (int s : startSlots) { done[s] = 1; inq[s] = 1; }
        for (int s : startSlots) pushReady(s);
        if (one >= 0 && !isS[one]) {
            if (!inq[one]) { inq[one] = 1; pq.push({posv[one], one}); }
        }
        while (!pq.empty()) {
            int x = pq.top().second;
            pq.pop();
            bool ok = false;
            if (x == one) { sc.da[x] = sc.db[x] = anyS; sc.op[x] = '/'; ok = true; }
            int nd = 0;
            for (int t : inc[x]) {
                int a = ta[t], b = tb[t], c = tc[t], p = -1, q = -1, op = 0;
                if (a == b) { if (c != x || !done[a]) continue; p = q = a; op = opOf(tt[t], 0); }
                else if (c == x) { if (!done[a] || !done[b]) continue; p = a; q = b; op = opOf(tt[t], 0); }
                else { int o = a == x ? b : a; if (!done[c] || !done[o]) continue; p = c; q = o; op = opOf(tt[t], 1); }
                if (rng(++nd) == 0) { sc.da[x] = p; sc.db[x] = q; sc.op[x] = (uint8_t)op; ok = true; }
            }
            if (!ok) return false;
            done[x] = 1;
            sc.seq.push_back(x);
            pushReady(x);
        }
        return (int)sc.seq.size() == nal - nStart;
    }

    int overflow(int limit, int* peakOut = nullptr) {
        int n = (int)sc.seq.size();
        if ((int)die_.size() < n + 1) die_.assign(n + 1, 0);
        memset(lastU, 255, sizeof lastU);
        for (int i = 0; i < n; i++) {
            int x = sc.seq[i];
            lastU[sc.da[x]] = i;
            lastU[sc.db[x]] = i;
        }
        std::fill(die_.begin(), die_.begin() + n + 1, 0);
        int cur = 0, ov = 0, pk = 0;
        for (int s : startSlots) if (lastU[s] >= 0) { cur++; die_[lastU[s]]++; }
        pk = cur;
        for (int i = 0; i < n; i++) {
            int x = sc.seq[i];
            int need = cur - die_[i] + 1;
            liveAt_[i] = need;
            if (need > pk) pk = need;
            if (need > limit) ov += (need - limit);
            cur -= die_[i];
            if (lastU[x] > i) { cur++; die_[lastU[x]]++; }
        }
        if (peakOut) *peakOut = pk;
        return ov;
    }

    // Stage A: Pressure-aware randomized greedy list scheduling
    bool fastListSchedule(int trials, int& minOv) {
        int anyS = startSlots[0];
        for (int tr = 0; tr < trials; tr++) {
            double noiseScale = (tr == 0) ? 0.0 : (0.15 + 2.5 * tr / max(1, trials - 1));
            Sch cur;
            cur.seq.clear();
            vector<char> done(MV, 0), inReady(MV, 0);
            vector<int> ready;
            vector<int> remUse(MV, 0);
            // Approximate remaining users via all triangles or current sc derivations if available
            // Pick derivation lazily when node becomes ready, choosing operands that maximize freed regs!
            for (int s : startSlots) done[s] = 1;
            auto checkReady = [&](int v) {
                for (int t : inc[v]) {
                    int a = ta[t], b = tb[t], c = tc[t];
                    if (a == b) {
                        if (a == v && !done[c] && !inReady[c]) { inReady[c] = 1; ready.push_back(c); }
                        continue;
                    }
                    int cnt = done[a] + done[b] + done[c];
                    if (cnt != 2) continue;
                    int th = !done[a] ? a : (!done[b] ? b : c);
                    if (!done[th] && !inReady[th]) { inReady[th] = 1; ready.push_back(th); }
                }
            };
            for (int s : startSlots) checkReady(s);
            if (one >= 0 && !isS[one] && !done[one]) { inReady[one] = 1; ready.push_back(one); }

            // Compute remaining non-done triple count per node as proxy for future uses
            for (int i = 0; i < nal; i++) {
                int s = al[i];
                remUse[s] = 0;
                for (int t : inc[s]) if (!derives(t, s)) remUse[s]++;
            }

            bool ok = true;
            while (!ready.empty()) {
                int bestIdx = -1;
                double bestScore = -1e18;
                int bda = -1, bdb = -1;
                uint8_t bop = 0;

                for (size_t ri = 0; ri < ready.size(); ri++) {
                    int x = ready[ri];
                    int da = -1, db = -1;
                    uint8_t op = 0;
                    double nodeBest = -1e18;
                    if (x == one) {
                        da = db = anyS;
                        op = '/';
                        nodeBest = 10.0;
                    } else {
                        for (int t : inc[x]) {
                            int a = ta[t], b = tb[t], c = tc[t], p = -1, q = -1, opx = 0;
                            if (a == b) { if (c != x || !done[a]) continue; p = q = a; opx = opOf(tt[t], 0); }
                            else if (c == x) { if (!done[a] || !done[b]) continue; p = a; q = b; opx = opOf(tt[t], 0); }
                            else { int o = a == x ? b : a; if (!done[c] || !done[o]) continue; p = c; q = o; opx = opOf(tt[t], 1); }
                            int frees = 0;
                            // Does p or q look near its last use? Use deg + posv + sup heuristic
                            if (sup[x] == t) frees += 1;
                            if (deg[p] <= 2) frees += 2;
                            if (q != p && deg[q] <= 2) frees += 2;
                            double scv = frees + (isT[x] ? 0.5 : 0.0) - 0.002 * posv[x];
                            if (scv > nodeBest) { nodeBest = scv; da = p; db = q; op = (uint8_t)opx; }
                        }
                    }
                    if (da < 0) continue;
                    double totalSc = nodeBest + noiseScale * (rng.u() - 0.5);
                    if (totalSc > bestScore) {
                        bestScore = totalSc;
                        bestIdx = (int)ri;
                        bda = da; bdb = db; bop = op;
                    }
                }
                if (bestIdx < 0) { ok = false; break; }
                int x = ready[bestIdx];
                ready[bestIdx] = ready.back();
                ready.pop_back();
                done[x] = 1;
                cur.da[x] = bda; cur.db[x] = bdb; cur.op[x] = bop;
                cur.seq.push_back(x);
                checkReady(x);
            }
            if (!ok || (int)cur.seq.size() != nal - nStart) continue;
            sc = std::move(cur);
            int ov = overflow(P.regs);
            if (ov < minOv) { minOv = ov; bestOverflowSch = sc; }
            if (ov == 0) return true;
        }
        return false;
    }

    // Stage B: Bottleneck-focused SA over topological order + derivations
    bool annealOrder(int iters, int& minOv) {
        int n = (int)sc.seq.size();
        int cur = overflow(P.regs);
        if (cur < minOv) { minOv = cur; bestOverflowSch = sc; }
        if (!cur) return true;
        for (int i = 0; i < n; i++) idxOf[sc.seq[i]] = i;
        for (int s : startSlots) idxOf[s] = -1;
        vector<vector<int>> users(MV);
        for (int x : sc.seq) {
            users[sc.da[x]].push_back(x);
            if (sc.db[x] != sc.da[x]) users[sc.db[x]].push_back(x);
        }
        auto rmUser = [&](int p, int x) {
            auto& v = users[p];
            for (size_t i = 0; i < v.size(); i++) {
                if (v[i] == x) { v[i] = v.back(); v.pop_back(); return; }
            }
        };
        vector<int> hotIdx;
        double Ts = 1.5;
        for (int it = 0; it < iters; it++) {
            double T = Ts * (1.0 - (double)it / iters) + 0.05;
            if ((it & 31) == 0) {
                hotIdx.clear();
                for (int k = 0; k < n; k++) if (liveAt_[k] > P.regs) hotIdx.push_back(k);
            }
            int i = rng(n);
            if (!hotIdx.empty() && rng(10) < 7) {
                int hkPos = hotIdx[rng(hotIdx.size())];
                // Pick either a node near hkPos or a node alive across hkPos
                if (rng(2) == 0) {
                    int span = max(0, hkPos - (int)rng(20));
                    i = span;
                } else {
                    i = hkPos;
                }
            }
            int x = sc.seq[i];
            if (rng(4) == 0 && x != one) {
                auto& I = inc[x];
                if (I.size() < 2) continue;
                int t = I[rng(I.size())];
                int a = ta[t], b = tb[t], c = tc[t], p, q, op;
                if (a == b) { if (c != x) continue; p = q = a; op = opOf(tt[t], 0); }
                else if (c == x) { p = a; q = b; op = opOf(tt[t], 0); }
                else { p = c; q = a == x ? b : a; op = opOf(tt[t], 1); }
                if (idxOf[p] >= i || idxOf[q] >= i || (p == sc.da[x] && q == sc.db[x])) continue;
                int oa = sc.da[x], ob = sc.db[x], oo = sc.op[x];
                sc.da[x] = p; sc.db[x] = q; sc.op[x] = (uint8_t)op;
                int c2 = overflow(P.regs);
                if (c2 < minOv) { minOv = c2; bestOverflowSch = sc; }
                if (c2 <= cur || rng.u() < exp((cur - c2) / T)) {
                    cur = c2;
                    rmUser(oa, x);
                    if (ob != oa) rmUser(ob, x);
                    users[p].push_back(x);
                    if (q != p) users[q].push_back(x);
                    if (!cur) return true;
                } else {
                    sc.da[x] = oa; sc.db[x] = ob; sc.op[x] = (uint8_t)oo;
                }
                continue;
            }
            int lo = max(idxOf[sc.da[x]], idxOf[sc.db[x]]) + 1, hi = n - 1;
            for (int u : users[x]) hi = min(hi, idxOf[u] - 1);
            if (hi <= lo) continue;
            int j = lo + rng(hi - lo + 1);
            if (j == i) continue;
            auto mv = [&](int f, int t) {
                if (f < t) rotate(sc.seq.begin() + f, sc.seq.begin() + f + 1, sc.seq.begin() + t + 1);
                else rotate(sc.seq.begin() + t, sc.seq.begin() + f, sc.seq.begin() + f + 1);
            };
            mv(i, j);
            int c2 = overflow(P.regs);
            if (c2 < minOv) { minOv = c2; bestOverflowSch = sc; }
            if (c2 <= cur || rng.u() < exp((cur - c2) / T)) {
                cur = c2;
                for (int k = min(i, j); k <= max(i, j); k++) idxOf[sc.seq[k]] = k;
                if (!cur) return true;
            } else {
                mv(j, i);
            }
        }
        return false;
    }

    bool emitSchedule(vector<array<int, 4>>& out) {
        int n = (int)sc.seq.size();
        memset(lastU, 255, sizeof lastU);
        for (int i = 0; i < n; i++) {
            int x = sc.seq[i];
            lastU[sc.da[x]] = i;
            lastU[sc.db[x]] = i;
        }
        vector<int> reg(MV, -1), occ(P.regs, -1);
        for (int k = 0; k < (int)P.start.size(); k++) {
            int s = look(P.start[k]);
            if (reg[s] < 0 && lastU[s] >= 0) { reg[s] = k; occ[k] = s; }
        }
        out.clear();
        for (int i = 0; i < n; i++) {
            int x = sc.seq[i], a = sc.da[x], b = sc.db[x], r1 = reg[a], r2 = reg[b];
            if (r1 < 0 || r2 < 0) return false;
            if (lastU[a] == i) occ[r1] = -1;
            if (lastU[b] == i) occ[r2] = -1;
            int d = -1;
            for (int r = 0; r < P.regs; r++) if (occ[r] < 0) { d = r; break; }
            if (d < 0) return false;
            out.push_back({sc.op[x], r1, r2, d});
            reg[x] = d;
            if (lastU[x] > i) occ[d] = x;
        }
        return verifyProgram(P, out);
    }

    // Stage C: Selective Belady Spill & Rematerialization Emitter
    bool rematSchedule(const Sch& base, vector<array<int, 4>>& out, int maxLen) {
        int n = (int)base.seq.size();
        if (n >= maxLen) return false;
        vector<vector<int>> uses(MV);
        for (int i = 0; i < n; i++) {
            int x = base.seq[i];
            uses[base.da[x]].push_back(i);
            if (base.db[x] != base.da[x]) uses[base.db[x]].push_back(i);
        }
        bool gotAny = false;
        vector<array<int, 4>> bestOut;
        int curBestLen = maxLen;

        for (int tr = 0; tr < 16; tr++) {
            vector<int> occ(P.regs, -1);
            vector<int> regOf(MV, -1);
            vector<char> produced(MV, 0);
            for (int k = 0; k < (int)P.start.size(); k++) {
                int s = look(P.start[k]);
                if (s >= 0 && regOf[s] < 0 && !uses[s].empty()) {
                    regOf[s] = k;
                    occ[k] = s;
                }
                if (s >= 0) produced[s] = 1;
            }
            vector<array<int, 4>> prog;
            prog.reserve(maxLen);
            bool aborted = false;

            auto nextUse = [&](int s, int curStep) -> int {
                const auto& u = uses[s];
                auto it = lower_bound(u.begin(), u.end(), curStep);
                return (it == u.end()) ? INT_MAX : *it;
            };

            auto pickFreeOrEvict = [&](int curStep, int p1, int p2) -> int {
                for (int r = 0; r < P.regs; r++) {
                    if (occ[r] < 0) return r;
                    if (occ[r] != p1 && occ[r] != p2 && nextUse(occ[r], curStep) == INT_MAX) return r;
                }
                int bestR = -1;
                double bestScore = 1e18;
                for (int r = 0; r < P.regs; r++) {
                    int s = occ[r];
                    if (s == p1 || s == p2 || isS[s]) continue;
                    int nu = nextUse(s, curStep);
                    bool easy = (regOf[base.da[s]] >= 0 && regOf[base.db[s]] >= 0);
                    double cost = (easy ? 1.0 : 4.0) * 10000.0 - (double)nu + (tr ? (rng.u() - 0.5) * 400.0 : 0.0);
                    if (cost < bestScore) { bestScore = cost; bestR = r; }
                }
                return bestR;
            };

            auto ensureLoaded = [&](auto& self, int x, int curStep, int otherProtect, int depth) -> int {
                if (regOf[x] >= 0) return regOf[x];
                if (isS[x] || depth > 14 || (int)prog.size() + 1 >= curBestLen) { aborted = true; return -1; }
                int a = base.da[x], b = base.db[x];
                int ra = self(self, a, curStep, otherProtect, depth + 1);
                if (aborted) return -1;
                int rb = self(self, b, curStep, ra, depth + 1);
                if (aborted) return -1;
                int d = pickFreeOrEvict(curStep, ra, (otherProtect >= 0 ? occ[otherProtect] : -1));
                if (d < 0 || occ[d] == a || occ[d] == b || (int)prog.size() + 1 >= curBestLen) { aborted = true; return -1; }
                if (occ[d] >= 0) regOf[occ[d]] = -1;
                prog.push_back({base.op[x], ra, rb, d});
                occ[d] = x;
                regOf[x] = d;
                return d;
            };

            for (int i = 0; i < n && !aborted; i++) {
                int x = base.seq[i];
                int a = base.da[x], b = base.db[x];
                int ra = ensureLoaded(ensureLoaded, a, i, -1, 0);
                if (aborted) break;
                int rb = ensureLoaded(ensureLoaded, b, i, ra, 0);
                if (aborted) break;
                // Reclaim registers of a/b if this is their very last use in base.seq
                int freeA = (nextUse(a, i + 1) == INT_MAX) ? ra : -1;
                int freeB = (nextUse(b, i + 1) == INT_MAX) ? rb : -1;
                int d = -1;
                if (freeA >= 0) d = freeA;
                else if (freeB >= 0) d = freeB;
                else d = pickFreeOrEvict(i + 1, a, b);
                if (d < 0 || (int)prog.size() + 1 >= curBestLen) { aborted = true; break; }
                if (freeA >= 0 && d != freeA) { regOf[occ[freeA]] = -1; occ[freeA] = -1; }
                if (freeB >= 0 && d != freeB && occ[freeB] >= 0) { regOf[occ[freeB]] = -1; occ[freeB] = -1; }
                if (occ[d] >= 0) regOf[occ[d]] = -1;
                prog.push_back({base.op[x], ra, rb, d});
                if (nextUse(x, i + 1) < INT_MAX) {
                    occ[d] = x;
                    regOf[x] = d;
                } else {
                    occ[d] = -1;
                    regOf[x] = -1;
                }
            }
            if (!aborted && (int)prog.size() < curBestLen && verifyProgram(P, prog)) {
                curBestLen = (int)prog.size();
                bestOut = std::move(prog);
                gotAny = true;
            }
        }
        if (gotAny) { out = std::move(bestOut); return true; }
        return false;
    }

    // Stage D Helper: Exact 48/320-wide topological beam search over fixed derivations in targetSch
    bool beamSchedule(Sch& targetSch, int beamW, int maxPeak, int& bestPeakOut) {
        int N = (int)targetSch.seq.size();
        if (N <= 0) { bestPeakOut = 0; return true; }
        const int NW = (N + 63) / 64;
        if (NW > 12) return false;

        int slotToLocal[MV];
        memset(slotToLocal, 255, sizeof slotToLocal);
        for (int i = 0; i < N; i++) slotToLocal[targetSch.seq[i]] = i;

        int usersSlot[MV];
        memset(usersSlot, 0, sizeof usersSlot);
        for (int i = 0; i < N; i++) {
            int x = targetSch.seq[i];
            usersSlot[targetSch.da[x]]++;
            if (targetSch.db[x] != targetSch.da[x]) usersSlot[targetSch.db[x]]++;
        }

        int totalActive = N;
        for (int s : startSlots) {
            if (usersSlot[s] > 0) slotToLocal[s] = totalActive++;
        }
        int initLive = totalActive - N;
        if (initLive > maxPeak || totalActive > MV) return false;

        vector<int> pa(N), pb(N);
        vector<uint16_t> initRem(totalActive, 0);
        for (int i = 0; i < N; i++) {
            int x = targetSch.seq[i];
            pa[i] = slotToLocal[targetSch.da[x]];
            pb[i] = slotToLocal[targetSch.db[x]];
            if (pa[i] < 0 || pb[i] < 0) return false;
            initRem[i] = (uint16_t)usersSlot[x];
        }
        for (int s : startSlots) {
            int loc = slotToLocal[s];
            if (loc >= N) initRem[loc] = (uint16_t)usersSlot[s];
        }

        vector<u64> zob(N);
        for (int i = 0; i < N; i++) {
            u64 z = (u64)(i + 1) * 0x9E3779B97F4A7C15ULL;
            z ^= z >> 30; z *= 0xBF58476D1CE4E5B9ULL;
            z ^= z >> 27; z *= 0x94D049BB133111EBULL;
            z ^= z >> 31;
            zob[i] = z;
        }

        struct BeamState {
            array<u64, 12> done{};
            u64 zhash = 0;
            vector<uint16_t> rem;
            int curLive = 0;
            int peakLive = 0;
        };
        struct ParentLink { int prevIdx; int node; };

        vector<BeamState> beam;
        BeamState st0;
        st0.rem = std::move(initRem);
        st0.curLive = initLive;
        st0.peakLive = initLive;
        beam.push_back(std::move(st0));
        vector<vector<ParentLink>> layers(N);

        for (int step = 0; step < N; step++) {
            struct Cand {
                int bi, ci, nextLive, newPeak;
                u64 zhash;
                uint64_t key;
            };
            vector<Cand> cands;
            cands.reserve(beam.size() * 16);

            for (int bi = 0; bi < (int)beam.size(); bi++) {
                const BeamState& st = beam[bi];
                for (int ci = 0; ci < N; ci++) {
                    if ((st.done[ci >> 6] >> (ci & 63)) & 1ULL) continue;
                    int a = pa[ci], b = pb[ci];
                    if (a < N && !((st.done[a >> 6] >> (a & 63)) & 1ULL)) continue;
                    if (b < N && !((st.done[b >> 6] >> (b & 63)) & 1ULL)) continue;
                    int freed = (st.rem[a] == 1 ? 1 : 0) + (b != a && st.rem[b] == 1 ? 1 : 0);
                    int needNow = st.curLive - freed + 1;
                    int newPeak = max(st.peakLive, needNow);
                    if (newPeak > maxPeak + 4) continue;
                    int nextLive = st.curLive - freed + (initRem[ci] > 0 ? 1 : 0);
                    uint64_t kscore = ((uint64_t)newPeak << 42) | ((uint64_t)nextLive << 26) |
                                      ((uint64_t)(2 - freed) << 20) | (uint64_t)ci;
                    cands.push_back({bi, ci, nextLive, newPeak, st.zhash ^ zob[ci], kscore});
                }
            }
            if (cands.empty()) return false;
            sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) { return x.key < y.key; });

            vector<BeamState> nextBeam;
            nextBeam.reserve(beamW);
            layers[step].clear();
            unordered_map<u64, vector<int>> dedup;
            dedup.reserve(beamW * 3 + 16);

            for (const auto& cd : cands) {
                if (cd.newPeak > maxPeak && !nextBeam.empty() && nextBeam.back().peakLive <= maxPeak) break;
                array<u64, 12> ndone = beam[cd.bi].done;
                ndone[cd.ci >> 6] |= 1ULL << (cd.ci & 63);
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

                BeamState nst;
                nst.done = ndone;
                nst.zhash = cd.zhash;
                nst.rem = beam[cd.bi].rem;
                nst.rem[pa[cd.ci]]--;
                if (pb[cd.ci] != pa[cd.ci]) nst.rem[pb[cd.ci]]--;
                nst.curLive = cd.nextLive;
                nst.peakLive = cd.newPeak;

                int newIdx = (int)nextBeam.size();
                dedup[cd.zhash].push_back(newIdx);
                nextBeam.push_back(std::move(nst));
                layers[step].push_back({cd.bi, targetSch.seq[cd.ci]});
                if ((int)nextBeam.size() >= beamW) break;
            }
            beam.swap(nextBeam);
        }

        int bestIdx = -1, minPk = INT_MAX;
        for (int i = 0; i < (int)beam.size(); i++) {
            if (beam[i].peakLive < minPk) { minPk = beam[i].peakLive; bestIdx = i; }
        }
        bestPeakOut = min(bestPeakOut, minPk);
        if (bestIdx < 0 || minPk > maxPeak) return false;

        vector<int> newSeq(N);
        int cur = bestIdx;
        for (int step = N - 1; step >= 0; step--) {
            newSeq[step] = layers[step][cur].node;
            cur = layers[step][cur].prevIdx;
        }
        targetSch.seq = std::move(newSeq);
        sc = targetSch;
        return overflow(P.regs) == 0;
    }


    // Stage 6: Exact 10-op sliding-window subset-DP peak retiming
    bool windowDpRetime(Sch& targetSch, int maxPeak) {
        int N = (int)targetSch.seq.size();
        if (N <= 0) return true;
        for (int pass = 0; pass < 3; pass++) {
            int usersSlot[MV];
            memset(usersSlot, 0, sizeof usersSlot);
            for (int i = 0; i < N; i++) {
                int s = targetSch.seq[i];
                int a = targetSch.da[s], b = targetSch.db[s];
                usersSlot[a]++;
                if (b != a) usersSlot[b]++;
            }

            vector<int> startSlots;
            for (int s = 0; s < nStart; s++) if (usersSlot[s] > 0) startSlots.push_back(s);
            int U = (int)startSlots.size();
            int M = N + U;
            int idMap[MV];
            memset(idMap, 255, sizeof idMap);
            for (int i = 0; i < N; i++) idMap[targetSch.seq[i]] = i;
            for (int u = 0; u < U; u++) idMap[startSlots[u]] = N + u;

            vector<int> pa(N), pb(N), rem(M, 0), needNow(N, 0), liveBefore(N + 1, 0);
            for (int i = 0; i < N; i++) {
                int s = targetSch.seq[i];
                pa[i] = idMap[targetSch.da[s]];
                pb[i] = idMap[targetSch.db[s]];
                rem[pa[i]]++;
                if (pb[i] != pa[i]) rem[pb[i]]++;
            }
            vector<int> remInit = rem;

            int curLive = U, bestPk = U;
            for (int p = 0; p < N; p++) {
                liveBefore[p] = curLive;
                int a = pa[p], b = pb[p];
                int freed = (rem[a] == 1 ? 1 : 0) + (b != a && rem[b] == 1 ? 1 : 0);
                needNow[p] = curLive - freed + 1;
                bestPk = max(bestPk, needNow[p]);
                rem[a]--;
                if (b != a) rem[b]--;
                curLive = curLive - freed + (remInit[p] > 0 ? 1 : 0);
            }
            liveBefore[N] = curLive;
            if (bestPk <= maxPeak) {
                sc = targetSch;
                return overflow(P.regs) == 0;
            }

            vector<int> peaks;
            for (int p = 0; p < N; p++) {
                if (needNow[p] >= bestPk - 1 && (peaks.empty() || p - peaks.back() >= 4)) {
                    peaks.push_back(p);
                    if ((int)peaks.size() >= 6) break;
                }
            }

            bool improved = false;
            for (int pkPos : peaks) {
                int L = max(0, min(N - 10, pkPos - 4));
                int R = min(N, L + 10);
                int W = R - L;
                if (W <= 2 || W > 10) continue;

                int localPeakBefore = 0;
                for (int p = L; p < R; p++) localPeakBefore = max(localPeakBefore, needNow[p]);
                if (localPeakBefore <= maxPeak) continue;

                vector<int> remEntry = remInit;
                for (int p = 0; p < L; p++) {
                    remEntry[pa[p]]--;
                    if (pb[p] != pa[p]) remEntry[pb[p]]--;
                }

                int depMask[10] = {0};
                int iConsMask[10] = {0};
                int afterWinUses[10] = {0};
                vector<int> entryIds;
                int entryIdxOf[MV];
                memset(entryIdxOf, 255, sizeof entryIdxOf);

                for (int i = 0; i < W; i++) {
                    int p = L + i;
                    int ops[2] = {pa[p], pb[p]};
                    for (int t = 0; t < 2; t++) {
                        if (t == 1 && ops[1] == ops[0]) continue;
                        int u = ops[t];
                        if (u >= L && u < R) {
                            int ju = u - L;
                            depMask[i] |= (1 << ju);
                            iConsMask[ju] |= (1 << i);
                        } else {
                            if (entryIdxOf[u] < 0) {
                                entryIdxOf[u] = (int)entryIds.size();
                                entryIds.push_back(u);
                            }
                        }
                    }
                }
                for (int i = 0; i < W; i++) {
                    int p = L + i;
                    int inWin = __builtin_popcount(iConsMask[i]);
                    afterWinUses[i] = remInit[p] - inWin;
                }

                int K = (int)entryIds.size();
                vector<int> eConsMask(K, 0);
                vector<bool> eHasOut(K, false);
                for (int i = 0; i < W; i++) {
                    int p = L + i;
                    int ops[2] = {pa[p], pb[p]};
                    for (int t = 0; t < 2; t++) {
                        if (t == 1 && ops[1] == ops[0]) continue;
                        int u = ops[t];
                        if (u < L || u >= R) {
                            eConsMask[entryIdxOf[u]] |= (1 << i);
                        }
                    }
                }
                for (int e = 0; e < K; e++) {
                    int u = entryIds[e];
                    int inWin = __builtin_popcount(eConsMask[e]);
                    eHasOut[e] = (remEntry[u] - inWin) > 0;
                }

                const int FULL = (1 << W) - 1;
                vector<int> dp(1 << W, INT_MAX);
                vector<int> liveSt(1 << W, 0);
                vector<int8_t> parent(1 << W, -1);
                dp[0] = 0;
                liveSt[0] = liveBefore[L];

                for (int mask = 0; mask < FULL; mask++) {
                    if (dp[mask] == INT_MAX) continue;
                    int curL = liveSt[mask];
                    for (int i = 0; i < W; i++) {
                        if ((mask >> i) & 1) continue;
                        if ((depMask[i] & mask) != depMask[i]) continue;
                        int nmask = mask | (1 << i);
                        int freed = 0;
                        int p = L + i;
                        int ops[2] = {pa[p], pb[p]};
                        for (int t = 0; t < 2; t++) {
                            if (t == 1 && ops[1] == ops[0]) continue;
                            int u = ops[t];
                            if (u >= L && u < R) {
                                int ju = u - L;
                                if (afterWinUses[ju] == 0 && (iConsMask[ju] & ~nmask) == 0) freed++;
                            } else {
                                int e = entryIdxOf[u];
                                if (!eHasOut[e] && (eConsMask[e] & ~nmask) == 0) freed++;
                            }
                        }
                        int need = curL - freed + 1;
                        int npk = max(dp[mask], need);
                        if (npk < dp[nmask]) {
                            dp[nmask] = npk;
                            int prodLive = (afterWinUses[i] > 0 || (iConsMask[i] & ~nmask) != 0) ? 1 : 0;
                            liveSt[nmask] = curL - freed + prodLive;
                            parent[nmask] = (int8_t)i;
                        }
                    }
                }

                if (dp[FULL] < localPeakBefore) {
                    vector<int> perm(W);
                    int cur = FULL;
                    for (int pos = W - 1; pos >= 0; pos--) {
                        int i = parent[cur];
                        perm[pos] = targetSch.seq[L + i];
                        cur ^= (1 << i);
                    }
                    for (int i = 0; i < W; i++) targetSch.seq[L + i] = perm[i];
                    improved = true;
                    break;
                }
            }
            if (!improved) break;
        }
        sc = targetSch;
        return overflow(P.regs) == 0;
    }

    double schedTime = 0;
    bool schedule(vector<array<int, 4>>& out, int tries, int iters, int maxRematLen = -1) {
        stSched++;
        double t0 = now();
        bool ok = false;
        int minOv = INT_MAX;
        if (fastListSchedule(16, minOv) && emitSchedule(out)) ok = true;

        int minBeamPk = INT_MAX;
        Sch bestBeamCand;
        auto tryBeamOn = [&](Sch cand, int width, int& pkTrack) -> bool {
            int pk = INT_MAX;
            if (beamSchedule(cand, width, P.regs, pk) && emitSchedule(out)) {
                stBeamWin++;
                return true;
            }
            if (pk < pkTrack) { pkTrack = pk; bestBeamCand = cand; }
            return false;
        };

        if (!ok) {
            if ((int)bestOverflowSch.seq.size() == nal - nStart && tryBeamOn(bestOverflowSch, 48, minBeamPk)) {
                ok = true;
            }
            for (int d = 0; d < 2 && !ok; d++) {
                if (initSchedule()) {
                    int ov = overflow(P.regs);
                    if (ov < minOv) { minOv = ov; bestOverflowSch = sc; }
                    if (ov == 0 && emitSchedule(out)) { ok = true; break; }
                    if (tryBeamOn(sc, 48, minBeamPk)) { ok = true; break; }
                }
            }
            if (!ok && minBeamPk <= P.regs + 2 && !bestBeamCand.seq.empty()) {
                int pk2 = INT_MAX;
                if (beamSchedule(bestBeamCand, 320, P.regs, pk2) && emitSchedule(out)) {
                    stBeamWin++;
                    ok = true;
                }
            }
        }

        for (int i = 0; i < tries && !ok; i++) {
            if (initSchedule()) {
                int ov = overflow(P.regs);
                if (ov < minOv) { minOv = ov; bestOverflowSch = sc; }
                if ((ov == 0 || annealOrder(iters, minOv)) && emitSchedule(out)) ok = true;
            }
        }
        if (!ok && (int)bestOverflowSch.seq.size() == nal - nStart) {
            sc = bestOverflowSch;
            int pk = 0;
            overflow(P.regs, &pk);
            if (pk <= P.regs + 2) {
                int pk2 = INT_MAX;
                Sch cand = bestOverflowSch;
                if (beamSchedule(cand, 320, P.regs, pk2) && emitSchedule(out)) {
                    stBeamWin++;
                    ok = true;
                }
            }
        }
        if (!ok && !bestBeamCand.seq.empty() && minBeamPk <= P.regs + 3) {
            Sch dpCand = bestBeamCand;
            if (windowDpRetime(dpCand, P.regs) && emitSchedule(out)) {
                stBeamWin++;
                ok = true;
            }
        }
        if (!ok && maxRematLen > 0 && !bestOverflowSch.seq.empty() && cost() < maxRematLen) {
            if (rematSchedule(bestOverflowSch, out, maxRematLen)) {
                ok = true;
                stRematWin++;
            }
        }
        schedTime += now() - t0;
        if (!ok) stSchedFail++;
        return ok;
    }

    vector<u64> orderedSet() const {
        vector<u64> r;
        for (int x : sc.seq) r.push_back(val[x]);
        return r;
    }

    // ---------------- Walk & Moves ----------------
    vector<u64> bestSet, feasSet;
    vector<array<int, 4>> bestProg, endProg;
    int best = 0;
    vector<vector<u64>> altSets;

    void loadSet(const vector<u64>& S) {
        while (nal) { int s = al[nal - 1]; delLight(s); }
        memset(isS, 0, sizeof isS);
        memset(isT, 0, sizeof isT);
        nStart = 0;
        startSlots.clear();
        one = -1;
        auto put = [&](u64 v) { int s = look(v); if (s >= 0) return s; enumerate(v); return addLight(v); };
        for (u64 v : P.start) if (look(v) < 0) {
            nrel = 0;
            int s = addLight(v);
            isS[s] = true;
            startSlots.push_back(s);
            nStart++;
        }
        {
            vector<u64> st;
            for (int s : startSlots) st.push_back(val[s]);
            while (nal) delLight(al[nal - 1]);
            startSlots.clear();
            nStart = 0;
            for (u64 v : st) {
                int s = freeS.back();
                isS[s] = true;
                enumerate(v);
                int s2 = addLight(v);
                assert(s == s2);
                startSlots.push_back(s2);
                nStart++;
            }
        }
        for (int i = 0; i < nal; i++) posv[al[i]] = -1;
        {
            int ix = 0;
            for (u64 v : S) {
                if (nal >= MV - 8) break;
                if (look(v) < 0) { int sl = put(v); posv[sl] = ix++; }
            }
        }
        for (u64 t : P.targets) {
            int s = look(t);
            if (s >= 0) isT[s] = true;
        }
        rebuildPairs();
        zeroed.clear();
        memset(lost, 0, sizeof lost);
        buildSupport();
    }

    vector<u64> curSet() const {
        vector<u64> r;
        for (int i = 0; i < nal; i++) if (!isS[al[i]]) r.push_back(av[i]);
        return r;
    }

    int mark[MV], mark2[MV], mark3[MV], ep = 0;
    vector<int> lst, U;
    double T = 0.25, big = 0, rbFrac = 0, hotP = 0.35;
    int cap = 2, critFull = 64;
    ll accSince = 0;

    int pruneZeroed(int keep) {
        int removed = 0;
        while (!zeroed.empty()) {
            int j = rng(zeroed.size());
            int u = zeroed[j];
            zeroed[j] = zeroed.back();
            zeroed.pop_back();
            if (u == keep || !alive[u] || !removable(u) || crit[u] != 0) continue;
            if (tryRemove(u)) { commitRemove(u); removed++; }
        }
        return removed;
    }

    int pruneAll(int keep) {
        int removed = 0;
        bool ch = true;
        while (ch) {
            ch = false;
            vector<int> o;
            for (int i = 0; i < nal; i++) {
                if (removable(al[i]) && crit[al[i]] == 0 && al[i] != keep) o.push_back(al[i]);
            }
            for (size_t i = o.size(); i > 1; i--) swap(o[i - 1], o[rng(i)]);
            for (int u : o) {
                if (alive[u] && crit[u] == 0 && tryRemove(u)) { commitRemove(u); removed++; ch = true; }
            }
        }
        zeroed.clear();
        return removed;
    }

    // ---------------- Rebuild + Exact Quotient-Remainder + Shared-Helper Swap ----------------
    vector<u64> bits_, s1, sorted_;
    double deepP = 0.2, deepTime = 0, rbTime = 0;
    ll stDeep = 0, stDeepHit = 0, stDeepAcc = 0, lastF[8] = {};
    ll stRb = 0, stRbHit = 0, stRbAcc = 0, stRbGain = 0;
    static const int BB = 21, SB = 18;
    inline bool bit(u64 v) const { u64 h = hsh(v) >> (64 - BB); return (bits_[h >> 6] >> (h & 63)) & 1; }
    u64 kv[MV];
    int nk = 0;
    vector<u64> s1k = vector<u64>(1 << SB, 0);
    vector<uint32_t> s1pos;

    inline bool s1has(u64 v) const {
        size_t i = hsh(v) >> (64 - SB);
        while (s1k[i]) { if (s1k[i] == v) return true; i = (i + 1) & ((1 << SB) - 1); }
        return false;
    }
    inline bool s1put(u64 v) {
        size_t i = hsh(v) >> (64 - SB);
        while (s1k[i]) { if (s1k[i] == v) return false; i = (i + 1) & ((1 << SB) - 1); }
        if (s1pos.size() > (1u << SB) * 3 / 4) return false;
        s1k[i] = v;
        s1pos.push_back((uint32_t)i);
        return true;
    }
    template <class F>
    static inline void inv(u64 x, u64 a, u64 L, F f) {
        if (x > a) f(x - a); else if (a > x) f(a - x);
        if (x <= L - a) f(x + a);
        if (a > 1) {
            u64 q = x / a;
            if (q * a == x) f(q);
            if (a > x && a % x == 0) f(a / x);
            if (x <= L / a) f(x * a);
        }
    }
    inline bool inS1K(u64 w) const { return bit(w) && s1has(w); }

    bool helperSwapMove() {
        stHelper++;
        // Find a non-start, non-target node h with 2..4 direct consumers in sup[]
        vector<int> outdeg(MV, 0);
        for (int i = 0; i < nal; i++) {
            int c = al[i];
            int t = sup[c];
            if (t < 0) continue;
            for (int y : {ta[t], tb[t], tc[t]}) {
                if (y != c && !fre(y) && !isT[y]) outdeg[y]++;
            }
        }
        vector<int> cands;
        for (int i = 0; i < nal; i++) {
            int h = al[i];
            if (!fre(h) && !isT[h] && outdeg[h] >= 2 && outdeg[h] <= 4) cands.push_back(h);
        }
        if (cands.empty()) return false;
        int h = cands[rng(cands.size())];

        vector<int> consumers;
        for (int i = 0; i < nal; i++) {
            int c = al[i];
            int t = sup[c];
            if (t < 0) continue;
            if (ta[t] == h || tb[t] == h || tc[t] == h) consumers.push_back(c);
        }
        if (consumers.size() < 2) return false;

        // Collect h plus up to 3 exclusive removable ancestors of h
        vector<int> Rm = {h};
        vector<pair<int, int>> undo;
        gone[h] = lost[h] = true;
        int ts = sup[h];
        if (ts >= 0) {
            for (int y : {ta[ts], tb[ts], tc[ts]}) {
                if (y != h && !gone[y] && removable(y) && Rm.size() < 4) {
                    // Check if y only supports h in sup
                    bool onlyH = true;
                    for (int i = 0; i < nal; i++) {
                        int c = al[i];
                        if (c == h || gone[c]) continue;
                        int tc2 = sup[c];
                        if (tc2 >= 0 && (ta[tc2] == y || tb[tc2] == y || tc[tc2] == y)) { onlyH = false; break; }
                    }
                    if (onlyH) { gone[y] = lost[y] = true; Rm.push_back(y); }
                }
            }
        }

        // K = closure without Rm and without consumers? No: without Rm (and anything depending on Rm)!
        memcpy(rem_, tx, sizeof(int16_t) * tHigh);
        memset(tk, 0, tHigh);
        memset(vis, 0, sizeof vis);
        int qh = 0, qt = 0;
        for (int s : startSlots) { vis[s] = true; que[qt++] = s; }
        if (one >= 0 && !vis[one] && !gone[one]) { vis[one] = true; que[qt++] = one; }
        while (qh < qt) {
            int v = que[qh++];
            for (int t : inc[v]) {
                int th;
                if (ta[t] == tb[t]) { if (ta[t] != v) continue; th = tc[t]; }
                else { rem_[t] ^= v; if (++tk[t] != 2) continue; th = rem_[t]; }
                if (!vis[th] && !gone[th]) { vis[th] = true; que[qt++] = th; }
            }
        }
        bool allReachable = true;
        for (int c : consumers) if (!vis[c]) { allReachable = false; break; }
        if (allReachable) {
            // Consumers are already reachable without Rm!
            for (int r : Rm) gone[r] = lost[r] = false;
            if (tryRemove(h)) {
                zeroed.clear();
                commitRemove(h);
                pruneZeroed(-1);
                stHelperAcc++;
                onState();
                return true;
            }
            return false;
        }

        nk = qt;
        for (int i = 0; i < qt; i++) kv[i] = val[que[i]];
        // Find a single new value w (in S1(K) or derivable from K) that can derive ALL missing consumers in 1 step from K u {w}
        vector<u64> miss;
        for (int c : consumers) if (!vis[c]) miss.push_back(val[c]);
        if (miss.size() >= 2 && Rm.size() >= 2) {
            unordered_map<u64, int> hitCnt;
            hitCnt.reserve(miss.size() * nk * 4 + 16);
            u64 bestW = 0;
            for (size_t mi = 0; mi < miss.size() && !bestW; mi++) {
                u64 mc = miss[mi];
                for (int i = 0; i < nk; i++) {
                    inv(mc, kv[i], L, [&](u64 w) {
                        if (w <= 1 || look(w) >= 0) return;
                        int cnt = ++hitCnt[w];
                        if (cnt == (int)miss.size()) {
                            // Verify w is 1-step from K
                            for (int a = 0; a < nk; a++) {
                                u64 ka = kv[a];
                                bool ok1 = false;
                                inv(w, ka, L, [&](u64 kb) {
                                    int z = look(kb);
                                    if (z >= 0 && vis[z]) ok1 = true;
                                });
                                if (ok1) { bestW = w; break; }
                            }
                        }
                    });
                    if (bestW) break;
                }
            }
            for (int r : Rm) gone[r] = lost[r] = false;
            if (bestW) {
                zeroed.clear();
                addFull(bestW);
                int sW = look(bestW);
                if (sW >= 0) {
                    int remCnt = 0;
                    for (int r : Rm) if (alive[r] && removable(r) && tryRemove(r)) { commitRemove(r); remCnt++; }
                    if (remCnt >= 1) {
                        int extra = pruneZeroed(-1);
                        if (remCnt + extra >= 1) {
                            stHelperAcc++;
                            onState();
                            return true;
                        }
                    } else if (alive[sW] && tryRemove(sW)) {
                        commitRemove(sW);
                    }
                }
            }
            return false;
        }
        for (int r : Rm) gone[r] = lost[r] = false;
        return false;
    }

    bool rebuildMove() {
        stRb++;
        int x;
        do x = al[rng(nal)]; while (fre(x));
        vector<int> Rm;
        vector<pair<int, int>> undo;
        vector<int> qu;
        freeX = x;
        auto pushT = [&](int t) {
            if (t < 0) return;
            int m[3] = {ta[t], tb[t], tc[t]};
            for (int y : m) if (y != x) qu.push_back(y);
        };
        pushT(sup[x]);
        while (!qu.empty() && Rm.size() < 6) {
            int j = rng(qu.size()), r = qu[j];
            qu[j] = qu.back();
            qu.pop_back();
            if (gone[r] || !removable(r)) continue;
            if (tryRemove(r)) {
                for (auto& [y, t] : ns) { undo.push_back({y, sup[y]}); pushT(sup[y]); sup[y] = t; }
                pushT(sup[r]);
                gone[r] = lost[r] = true;
                Rm.push_back(r);
            }
        }
        int f = (int)Rm.size();
        bool found = false;
        u64 W1 = 0, W2 = 0;
        int g = 0;
        vector<u64> Wn;
        int effCap = max(cap, curSpareBudget);
        bool up1 = cost() + 1 <= best + effCap;
        if (f >= 2 || (f == 1 && up1 && rng(4) == 0)) {
            memcpy(rem_, tx, sizeof(int16_t) * tHigh);
            memset(tk, 0, tHigh);
            memset(vis, 0, sizeof vis);
            int qh = 0, qt = 0;
            for (int s : startSlots) { vis[s] = true; que[qt++] = s; }
            if (one >= 0 && !vis[one] && !gone[one] && one != x) { vis[one] = true; que[qt++] = one; }
            while (qh < qt) {
                int v = que[qh++];
                for (int t : inc[v]) {
                    int th;
                    if (ta[t] == tb[t]) { if (ta[t] != v) continue; th = tc[t]; }
                    else { rem_[t] ^= v; if (++tk[t] != 2) continue; th = rem_[t]; }
                    if (!vis[th] && th != x && !gone[th]) { vis[th] = true; que[qt++] = th; }
                }
            }
            nk = qt;
            for (int i = 0; i < qt; i++) kv[i] = val[que[i]];
            bits_.assign((1ULL << BB) >> 6, 0);
            s1.clear();
            for (uint32_t i : s1pos) s1k[i] = 0;
            s1pos.clear();
            auto put = [&](u64 r) {
                u64 h = hsh(r) >> (64 - BB);
                bits_[h >> 6] |= 1ULL << (h & 63);
                if (s1put(r)) s1.push_back(r);
            };
            for (int i = 0; i < nk; i++) {
                u64 y = kv[i], Ly = L / y;
                for (int j = 0; j <= i; j++) {
                    u64 z = kv[j];
                    if (z <= L - y) put(y + z);
                    if (z <= Ly && z > 1 && y > 1) put(y * z);
                    if (y > z) {
                        put(y - z);
                        if (z > 1 && y % z == 0) put(y / z);
                    } else if (z > y) {
                        put(z - y);
                        if (y > 1 && z % y == 0) put(z / y);
                    }
                }
            }
            u64 X = val[x];
            int nh = 0, nOK = 0;
            auto offer = [&](u64 w1, u64 w2, int gg) {
                if (nh > 400) return;
                nh++;
                if (w1 == X || w2 == X) return;
                int s1_ = look(w1);
                if (s1_ >= 0 && !gone[s1_]) return;
                if (w2) {
                    int s2_ = look(w2);
                    if (s2_ >= 0 && !gone[s2_]) return;
                }
                if (s1_ >= 0 && gone[s1_] && w2 && look(w2) >= 0 && gone[look(w2)]) return;
                if (!inS1K(w1)) return;
                if (gg == 3 && !inS1K(w2)) return;
                int real = (gg == 3 ? 2 : gg);
                if (real > f + (up1 ? 1 : 0)) return;
                if (!found || real < g || (real == g && rng(++nOK) == 0)) {
                    if (!found || real < g) nOK = 1;
                    found = true;
                    W1 = w1; W2 = w2; g = real;
                }
            };
            for (int i = 0; i < nk; i++) inv(X, kv[i], L, [&](u64 w) { if (bit(w)) offer(w, 0, 1); });
            if (!found || g > 1) {
                if (f >= 2 || up1) {
                    int off = rng(nk);
                    for (int ii = 0; ii < nk && nh < 400; ii++) {
                        int i = ii + off;
                        if (i >= nk) i -= nk;
                        inv(X, kv[i], L, [&](u64 w2) {
                            if (w2 == X || look(w2) >= 0) return;
                            for (int j = 0; j < nk; j++) inv(w2, kv[j], L, [&](u64 w1) { if (bit(w1)) offer(w1, w2, 2); });
                        });
                    }
                    size_t ns1 = s1.size(), o2 = ns1 ? rng(ns1) : 0;
                    for (size_t q = 0; q < ns1 && nh < 400; q++) {
                        u64 w1 = s1[q + o2 < ns1 ? q + o2 : q + o2 - ns1];
                        inv(X, w1, L, [&](u64 w2) { if (bit(w2) && w2 != w1) offer(w1, w2, 3); });
                    }
                }
            }
            int lim = f + (up1 ? 1 : 0);
            lastF[min(f, 7)]++;
            if (!found && lim >= 2 && f >= 2 && rng.u() < deepP) {
                stDeep++;
                double td0 = now();
                sorted_ = s1;
                for (int i = 0; i < nk; i++) sorted_.push_back(kv[i]);
                sort(sorted_.begin(), sorted_.end());
                sorted_.erase(unique(sorted_.begin(), sorted_.end()), sorted_.end());
                auto inK = [&](u64 v) { int z = look(v); return z >= 0 && vis[z]; };
                int bestN = lim + 1, ties = 0, checks = 0;
                auto take = [&](initializer_list<u64> l) {
                    vector<u64> nv;
                    size_t i = 0;
                    for (u64 v : l) {
                        i++;
                        if (v == X) return;
                        if (inK(v)) continue;
                        if (look(v) >= 0 && !gone[look(v)]) return;
                        if (find(nv.begin(), nv.end(), v) != nv.end()) continue;
                        if (i < l.size() && !inS1K(v)) return;
                        nv.push_back(v);
                    }
                    int n = (int)nv.size();
                    if (n > lim || n > bestN) return;
                    bool old = true;
                    for (u64 v : nv) if (look(v) < 0) old = false;
                    if (old) return;
                    if (n < bestN) { bestN = n; ties = 0; }
                    if (rng(++ties) == 0) Wn = nv;
                };

                // Exact quotient-remainder scan over B in K: X = q*B + r and X = (q+1)*B - (B-r)
                for (int i = 0; i < nk && checks < 24000; i++) {
                    u64 B = kv[i];
                    if (B < 2 || B >= X) continue;
                    u64 q = X / B, r = X % B;
                    if (r > 0) {
                        u64 Pp = q * B;
                        if (inK(r) || inS1K(r)) {
                            if (inK(q) || inS1K(q)) { checks++; take({q, r, Pp}); stQuotHit++; }
                            if (lim >= 3 && inK(r)) {
                                for (int j = 0; j < nk && checks < 24000; j++) {
                                    inv(q, kv[j], L, [&](u64 w1) {
                                        if (bit(w1) && inS1K(w1)) {
                                            checks++;
                                            vector<u64> nv;
                                            if (!inK(q) && look(q) < 0) nv = {w1, q, Pp};
                                            if (!nv.empty() && (int)nv.size() <= lim && (int)nv.size() <= bestN) {
                                                if ((int)nv.size() < bestN) { bestN = (int)nv.size(); ties = 0; }
                                                if (rng(++ties) == 0) { Wn = nv; stQuotHit++; }
                                            }
                                        }
                                    });
                                }
                            }
                        }
                        u64 r2 = B - r;
                        if (X <= L - r2) {
                            u64 q2 = q + 1, Pp2 = q2 * B;
                            if (inK(r2) || inS1K(r2)) {
                                if (inK(q2) || inS1K(q2)) { checks++; take({q2, r2, Pp2}); stQuotHit++; }
                            }
                        }
                    }
                }

                // Widened A*B +- R scan (d in [-6, 6])
                size_t nb = sorted_.size();
                size_t st = nb > 6000 ? nb / 6000 : 1, o = rng(st);
                auto tryB = [&](u64 B) {
                    if (B < 2 || B > X) return;
                    u64 q = X / B;
                    auto itp = lower_bound(sorted_.begin(), sorted_.end(), q);
                    size_t c = itp - sorted_.begin();
                    for (int d = -6; d <= 6; d++) {
                        ll ix = (ll)c + d;
                        if (ix < 0 || ix >= (ll)nb) continue;
                        u64 A = sorted_[ix];
                        if (A < 2 || A > L / B) continue;
                        u64 Pp = A * B;
                        if (Pp == X || Pp == 0) continue;
                        u64 R = Pp > X ? Pp - X : X - Pp;
                        if (R != X && (inK(R) || bit(R)) && checks < 24000) {
                            checks++;
                            take({A, B, R, Pp});
                        }
                    }
                };
                for (int i = 0; i < nk; i++) tryB(kv[i]);
                for (size_t i = o; i < nb; i += st) tryB(sorted_[i]);

                // 3-new-value chains WITHOUT the 2^40 cutoff!
                if (lim >= 3) {
                    for (int rep = 0; rep < 6; rep++) {
                        u64 a = kv[rng(nk)];
                        inv(X, a, L, [&](u64 y) {
                            if (look(y) >= 0) return;
                            if (rep < 2) {
                                for (u64 w1 : s1) inv(y, w1, L, [&](u64 w2) {
                                    if (w2 != w1 && bit(w2) && checks < 24000) { checks++; take({w1, w2, y}); }
                                });
                            } else {
                                for (int r2 = 0; r2 < 12; r2++) {
                                    u64 b = kv[rng(nk)];
                                    inv(y, b, L, [&](u64 z) {
                                        if (look(z) >= 0) return;
                                        for (int j = 0; j < nk; j++) inv(z, kv[j], L, [&](u64 w1) {
                                            if (bit(w1) && checks < 24000) {
                                                checks++;
                                                if (inS1K(w1)) {
                                                    vector<u64> nv{w1, z, y};
                                                    bool bad = false;
                                                    for (u64 v : nv) if (v == X || (look(v) >= 0 && !gone[look(v)])) bad = true;
                                                    if (bad) return;
                                                    bool old = true;
                                                    for (u64 v : nv) if (look(v) < 0) old = false;
                                                    if (old || 3 > lim || 3 > bestN) return;
                                                    if (3 < bestN) { bestN = 3; ties = 0; }
                                                    if (rng(++ties) == 0) Wn = nv;
                                                }
                                            }
                                        });
                                    });
                                }
                            }
                        });
                    }
                }
                if (!Wn.empty() && bestN <= lim) { found = true; g = bestN; stDeepHit++; }
                else Wn.clear();
                deepTime += now() - td0;
            }
        }
        for (size_t i = undo.size(); i-- > 0;) sup[undo[i].first] = undo[i].second;
        for (int r : Rm) gone[r] = lost[r] = false;
        freeX = -1;
        if (!found) return false;
        stRbHit++;
        vector<int> added;
        zeroed.clear();
        auto addReal = [&](u64 w) {
            if (look(w) >= 0 || nal >= MV - 4) return;
            enumerate(w);
            int s = addLight(w);
            sup[s] = -1;
            int nd = 0;
            for (int t : inc[s]) if (derives(t, s) && rng(++nd) == 0) sup[s] = t;
            posv[s] = posv[x] - 1e-3 * (1 + rng.u());
            if (sup[s] < 0) { delLight(s); return; }
            pairs<true>(w);
            added.push_back(s);
        };
        if (!Wn.empty()) {
            for (u64 w : Wn) addReal(w);
            if ((int)added.size() < (int)Wn.size()) {
                for (u64 w : Wn) if (look(w) < 0) addReal(w);
            }
        } else {
            addReal(W1);
            if (W2) addReal(W2);
        }
        if (nal >= MV - 4) return false;
        int removed = 0;
        for (int r : Rm) {
            if (alive[r] && removable(r) && find(added.begin(), added.end(), r) == added.end() && crit[r] == 0 && tryRemove(r)) {
                commitRemove(r);
                removed++;
            }
        }
        int net = (int)added.size() - removed;
        if (net > (up1 ? 1 : 0)) {
            for (size_t i = added.size(); i-- > 0;) {
                if (alive[added[i]] && tryRemove(added[i])) commitRemove(added[i]);
            }
            zeroed.clear();
            return false;
        }
        stRbAcc++;
        if (!Wn.empty()) stDeepAcc++;
        int r2 = pruneZeroed(-1);
        if (net - r2 < 0) stRbGain++;
        onState();
        return true;
    }

    void doCrossover() {
        if (altSets.empty()) return;
        stXover++;
        const auto& alt = altSets[rng(altSets.size())];
        vector<u64> u = bestSet;
        int keepPct = 30 + (int)rng(41);  // random 30..70% subset for richer hybrid recombination
        bool partial = (bestSet.size() + alt.size() >= (size_t)(MV - 32));
        int pct = partial ? min(keepPct, 50) : keepPct;
        for (u64 v : alt) {
            if ((int)rng(100) < pct) u.push_back(v);
        }
        if (u.size() >= (size_t)(MV - 16)) u.resize(MV - 16);
        int oldBest = best;
        loadSet(u);
        if (closureOK(-1)) {
            pruneAll(-1);
            onState();
            if (best < oldBest) stXoverWin++;
            if (cost() > best + maxUp + 4) {
                loadSet(feasSet.empty() ? bestSet : feasSet);
            }
        } else {
            loadSet(feasSet.empty() ? bestSet : feasSet);
        }
    }

    void onState() {
        int c = cost();
        if (c < best) {
            vector<array<int, 4>> out;
            if (schedule(out, 10, 180000, best) && (int)out.size() < best) {
                best = (int)out.size();
                bestProg = out;
                bestSet = orderedSet();
                if (bestSet.empty()) bestSet = curSet();
                stDown++;
                feasSet = bestSet;
            }
        }
    }

    // Theorem 5 bit-parallel exact greedy shrinks; if applyBest=true keeps the best minimal state for cold tail
    void fastShrinkCheck(int trials, bool applyBest = false) {
        int M = nal;
        int K = M - nStart;
        if (K <= 0 || K > MV) return;
        int W = (K + 63) / 64;

        int slotToIdx[MV];
        memset(slotToIdx, 255, sizeof slotToIdx);
        vector<u64> lval(M);
        vector<uint8_t> lisS(M, 0), lisT(M, 0), lisOne(M, 0);
        vector<int> nsBit(M, -1);
        int curBit = 0;
        for (int i = 0; i < M; i++) {
            int s = al[i];
            slotToIdx[s] = i;
            lval[i] = val[s];
            lisS[i] = isS[s] ? 1 : 0;
            lisT[i] = isT[s] ? 1 : 0;
            lisOne[i] = (s == one) ? 1 : 0;
            if (!lisS[i]) nsBit[i] = curBit++;
        }
        struct LTri { int a, b, c; };
        vector<LTri> ltris;
        ltris.reserve(nTri + 8);
        for (int i = 0; i < M; i++) {
            int s = al[i];
            for (int t : inc[s]) {
                if (tc[t] == s) {
                    int ia = slotToIdx[ta[t]], ib = slotToIdx[tb[t]], ic = i;
                    if (ia >= 0 && ib >= 0) ltris.push_back({ia, ib, ic});
                }
            }
        }

        int bestShrunkK = INT_MAX;
        vector<u64> bestShrunk;
        vector<u64> rho((size_t)M * W, 0);
        vector<u64> allOK(W, ~0ULL);

        for (int tr = 0; tr < trials; tr++) {
            vector<uint8_t> aliveL(M, 1);
            int curK = K;
            while (true) {
                fill(rho.begin(), rho.end(), 0ULL);
                for (int i = 0; i < M; i++) {
                    if (!aliveL[i]) continue;
                    u64* r = &rho[(size_t)i * W];
                    if (lisS[i]) {
                        for (int w = 0; w < W; w++) r[w] = ~0ULL;
                    } else if (lisOne[i]) {
                        for (int w = 0; w < W; w++) r[w] = ~0ULL;
                        int bt = nsBit[i];
                        r[bt >> 6] &= ~(1ULL << (bt & 63));
                    }
                }
                bool changed = true;
                for (int sw = 0; sw < 64 && changed; sw++) {
                    changed = false;
                    for (const auto& x : ltris) {
                        if (!aliveL[x.a] || !aliveL[x.b] || !aliveL[x.c]) continue;
                        if (!lisS[x.c]) {
                            u64* rt = &rho[(size_t)x.c * W];
                            const u64* r1 = &rho[(size_t)x.a * W];
                            const u64* r2 = &rho[(size_t)x.b * W];
                            int bt = nsBit[x.c];
                            for (int w = 0; w < W; w++) {
                                u64 nv = rt[w] | (r1[w] & r2[w]);
                                if (w == (bt >> 6)) nv &= ~(1ULL << (bt & 63));
                                if (nv != rt[w]) { rt[w] = nv; changed = true; }
                            }
                        }
                        if (x.a != x.b) {
                            if (!lisS[x.a]) {
                                u64* rt = &rho[(size_t)x.a * W];
                                const u64* r1 = &rho[(size_t)x.c * W];
                                const u64* r2 = &rho[(size_t)x.b * W];
                                int bt = nsBit[x.a];
                                for (int w = 0; w < W; w++) {
                                    u64 nv = rt[w] | (r1[w] & r2[w]);
                                    if (w == (bt >> 6)) nv &= ~(1ULL << (bt & 63));
                                    if (nv != rt[w]) { rt[w] = nv; changed = true; }
                                }
                            }
                            if (!lisS[x.b]) {
                                u64* rt = &rho[(size_t)x.b * W];
                                const u64* r1 = &rho[(size_t)x.c * W];
                                const u64* r2 = &rho[(size_t)x.a * W];
                                int bt = nsBit[x.b];
                                for (int w = 0; w < W; w++) {
                                    u64 nv = rt[w] | (r1[w] & r2[w]);
                                    if (w == (bt >> 6)) nv &= ~(1ULL << (bt & 63));
                                    if (nv != rt[w]) { rt[w] = nv; changed = true; }
                                }
                            }
                        }
                    }
                }
                fill(allOK.begin(), allOK.end(), ~0ULL);
                for (int j = 0; j < M; j++) {
                    if (!aliveL[j] || lisS[j]) continue;
                    const u64* r = &rho[(size_t)j * W];
                    int bj = nsBit[j];
                    for (int w = 0; w < W; w++) {
                        u64 m = r[w];
                        if (w == (bj >> 6)) m |= (1ULL << (bj & 63));
                        allOK[w] &= m;
                    }
                }
                vector<int> rm;
                for (int i = 0; i < M; i++) {
                    if (aliveL[i] && !lisS[i] && !lisT[i]) {
                        int bi = nsBit[i];
                        if ((allOK[bi >> 6] >> (bi & 63)) & 1ULL) rm.push_back(i);
                    }
                }
                if (rm.empty()) break;
                int pick = rm[rng(rm.size())];
                aliveL[pick] = 0;
                curK--;
            }
            if (curK < bestShrunkK) {
                bestShrunkK = curK;
                bestShrunk.clear();
                for (int i = 0; i < M; i++) if (aliveL[i] && !lisS[i]) bestShrunk.push_back(lval[i]);
            }
        }

        if (!bestShrunk.empty() && (applyBest || bestShrunkK < best || (bestShrunkK == best && endProg.empty()))) {
            vector<u64> saved = curSet();
            loadSet(bestShrunk);
            bool shrunkOK = false;
            if (closureOK(-1)) {
                pruneAll(-1);
                onState();
                if (endProg.empty() && cost() <= best) {
                    vector<array<int, 4>> o;
                    if (schedule(o, 1, 10000, -1) && (int)o.size() <= best) endProg = o;
                }
                shrunkOK = true;
            }
            if (!applyBest || !shrunkOK) loadSet(saved);
        }
    }

    double pu0 = 0, pu1 = 0, xoverEvery = 45.0, spareFrac = 0.45;
    int cycles = 1, trace = 0, chkEvery = 0, chkIters = 4000, maxUp = 12;
    int spareMax = 0, curSpareBudget = 0, shrinkEvery = 64, shrinkTrials = 3;
    ll stBack = 0, spareAcc = 0;

    void run(double secs, double resetEvery) {
        double t0 = now(), tReset = t0, tXover = t0, pUpCur = 0;
        int cyc = 0, lastTr = -1;
        memset(mark, 0, sizeof mark);
        memset(mark2, 0, sizeof mark2);
        memset(mark3, 255, sizeof mark3);
        const double pUp0 = exp(-1.0 / T);
        feasSet = bestSet;
        if (nal >= 150) chkEvery = 1200;
        curSpareBudget = spareMax;
        for (ll it = 0;; it++) {
            if ((it & 63) == 0) {
                double t = now();
                if (t - t0 > secs) break;
                if (pu0 > 0 || spareMax > 0) {
                    double f = (t - t0) / secs * cycles;
                    int c = min((int)f, cycles - 1);
                    f = min(1.0, f - c);
                    if (c != cyc) {
                        cyc = c;
                        tXover = t;
                        if (!altSets.empty() && rng(10) < 8) doCrossover();
                        else loadSet(bestSet);
                        curSpareBudget = spareMax;
                    } else if (!altSets.empty() && xoverEvery > 0 && t - tXover >= xoverEvery && f < 0.75) {
                        tXover = t;
                        doCrossover();
                    }
                    int prevBudget = curSpareBudget;
                    if (spareMax > 0) {
                        if (f < spareFrac) {
                            double u = max(0.0, 1.0 - f / max(1e-6, spareFrac));
                            curSpareBudget = (int)llround(spareMax * pow(u, 1.5));
                            pUpCur = 0.0;
                        } else {
                            curSpareBudget = 0;
                            double fc = (f - spareFrac) / max(1e-6, 1.0 - spareFrac);
                            pUpCur = (pu0 > 0) ? pu0 * pow(pu1 / pu0, fc) : 0.0;
                        }
                        if (prevBudget > 0 && curSpareBudget == 0) {
                            stSpareShrink++;
                            fastShrinkCheck(max(3, shrinkTrials), true);
                        }
                    } else {
                        curSpareBudget = 0;
                        pUpCur = (pu0 > 0) ? pu0 * pow(pu1 / pu0, f) : 0.0;
                    }
                    if (trace) {
                        int tr = (int)((t - t0) / secs * trace);
                        if (tr != lastTr) {
                            lastTr = tr;
                            cerr << "  t " << fixed << setprecision(1) << t - t0
                                 << " pUp " << setprecision(5) << pUpCur << " spare " << curSpareBudget
                                 << " cost " << cost() << " best " << best << " cand " << pt.cand.size() << " hot " << pt.hot.size() << "\n";
                        }
                    }
                } else if (t - tReset > resetEvery) {
                    tReset = t;
                    if (!altSets.empty() && rng(10) < 3) doCrossover();
                    else loadSet(chkEvery ? feasSet : bestSet);
                }
            }
            if (pt.cand.empty()) break;
            if (pt.used > pt.mask * 0.6) rebuildPairs();
            if (rbFrac > 0 && (it & 15) == 0 && rbTime < rbFrac * (now() - t0)) {
                double tb0 = now();
                rebuildMove();
                rbTime += now() - tb0;
                if (pt.used > pt.mask * 0.6) rebuildPairs();
            }
            u64 w = (hotP > 0 && !pt.hot.empty() && rng.u() < hotP)
                        ? pt.hot[rng(pt.hot.size())]
                        : pt.cand[rng(pt.cand.size())];
            if (big > 0 && rng.u() < big) {
                for (int q = 0; q < 5; q++) {
                    u64 w2 = pt.cand[rng(pt.cand.size())];
                    if (w2 > w) w = w2;
                }
            }
            if (w == 1 || look(w) >= 0) continue;
            stProp++;
            enumerate(w);
            bool der = false;
            for (int i = 0; i < nrel; i++) if (rel[i].k < 4) { der = true; break; }
            if (!der || nrel < 2) continue;
            if (nal >= MV - 8 || nTri + nrel > MT - 16) continue;

            if (spareMax > 0 && curSpareBudget > 0) {
                int targetSize = best + curSpareBudget;
                if (cost() < targetSize) {
                    zeroed.clear();
                    int s = addLight(w);
                    sup[s] = -1;
                    int nd = 0;
                    for (int t : inc[s]) if (derives(t, s) && rng(++nd) == 0) sup[s] = t;
                    if (sup[s] < 0) { delLight(s); zeroed.clear(); continue; }
                    double pm = -1, um = 1e18;
                    for (int y : {ta[sup[s]], tb[sup[s]], tc[sup[s]]}) if (y != s) pm = max(pm, posv[y]);
                    for (int t : inc[s]) for (int y : {ta[t], tb[t], tc[t]}) if (y != s && posv[y] > pm) um = min(um, posv[y]);
                    posv[s] = um < 1e17 ? (rng(2) ? um - 1e-3 * rng.u() : pm + (um - pm) * rng.u()) : pm + 1e-3 * rng.u();
                    pairs<true>(w);
                    stUp++;
                    spareAcc++;
                } else {
                    lst.clear(); U.clear(); ep++;
                    auto gain = [&](int x) {
                        if (fre(x) || mark[x] == ep) return;
                        mark[x] = ep;
                        int t = sup[x];
                        if (t < 0) return;
                        for (int p : {ta[t], tb[t], tc[t]}) {
                            if (p != x && removable(p) && mark2[p] != ep) { mark2[p] = ep; lst.push_back(p); }
                        }
                    };
                    for (int i = 0; i < nrel; i++) {
                        auto& r = rel[i];
                        if (r.k < 4) { gain(r.y); gain(r.z); }
                        else gain(r.z);
                    }
                    for (int p : lst) {
                        int c = crit[p];
                        if (c) {
                            for (int t : inc[p]) {
                                for (int x : {ta[t], tb[t], tc[t]}) {
                                    if (x != p && !fre(x) && deg[x] == 1 && mark[x] == ep && derives(t, x) && mark3[x] != p) {
                                        mark3[x] = p;
                                        c--;
                                    }
                                }
                            }
                        }
                        for (int t : inc[p]) for (int x : {ta[t], tb[t], tc[t]}) mark3[x] = -1;
                        if (c <= 0) U.push_back(p);
                    }
                    zeroed.clear();
                    int s = addLight(w);
                    sup[s] = -1;
                    {
                        int nd = 0;
                        for (int t : inc[s]) if (derives(t, s) && rng(++nd) == 0) sup[s] = t;
                        if (sup[s] < 0) { delLight(s); zeroed.clear(); continue; }
                        double pm = -1, um = 1e18;
                        for (int y : {ta[sup[s]], tb[sup[s]], tc[sup[s]]}) if (y != s) pm = max(pm, posv[y]);
                        for (int t : inc[s]) for (int y : {ta[t], tb[t], tc[t]}) if (y != s && posv[y] > pm) um = min(um, posv[y]);
                        posv[s] = um < 1e17 ? (rng(2) ? um - 1e-3 * rng.u() : pm + (um - pm) * rng.u()) : pm + 1e-3 * rng.u();
                    }
                    int u = -1;
                    if (!U.empty()) {
                        stU++;
                        for (size_t i = U.size(); i > 1; i--) swap(U[i - 1], U[rng(i)]);
                        for (int x : U) if (crit[x] == 0 && tryRemove(x)) { u = x; break; }
                    }
                    if (u < 0 && nal > nStart + 1) {
                        for (int tr = 0; tr < 24; tr++) {
                            int x = al[rng(nal)];
                            if (x != s && removable(x) && crit[x] == 0 && tryRemove(x)) { u = x; break; }
                        }
                    }
                    if (u < 0) { delLight(s); zeroed.clear(); continue; }
                    pairs<true>(w);
                    stSwap++;
                    commitRemove(u);
                    spareAcc++;
                    if (curSpareBudget == 0) {
                        int r = pruneZeroed(s);
                        if (spareAcc % critFull == 0) r += pruneAll(s);
                        if (r) onState();
                    } else {
                        if (cost() > targetSize + 1) {
                            for (int tr = 0; tr < 24; tr++) {
                                int x = al[rng(nal)];
                                if (x != s && removable(x) && crit[x] == 0 && tryRemove(x)) { commitRemove(x); break; }
                            }
                        }
                        zeroed.clear();
                    }
                }
                if (curSpareBudget > 0 && shrinkEvery > 0 && (spareAcc % shrinkEvery == 0)) {
                    stSpareShrink++;
                    fastShrinkCheck(shrinkTrials);
                }
                continue;
            }

            lst.clear(); U.clear(); ep++;
            auto gain = [&](int x) {
                if (fre(x) || mark[x] == ep) return;
                mark[x] = ep;
                int t = sup[x];
                if (t < 0) return;
                for (int p : {ta[t], tb[t], tc[t]}) {
                    if (p != x && removable(p) && mark2[p] != ep) { mark2[p] = ep; lst.push_back(p); }
                }
            };
            for (int i = 0; i < nrel; i++) {
                auto& r = rel[i];
                if (r.k < 4) { gain(r.y); gain(r.z); }
                else gain(r.z);
            }
            for (int p : lst) {
                int c = crit[p];
                if (c) {
                    for (int t : inc[p]) {
                        for (int x : {ta[t], tb[t], tc[t]}) {
                            if (x != p && !fre(x) && deg[x] == 1 && mark[x] == ep && derives(t, x) && mark3[x] != p) {
                                mark3[x] = p;
                                c--;
                            }
                        }
                    }
                }
                for (int t : inc[p]) for (int x : {ta[t], tb[t], tc[t]}) mark3[x] = -1;
                if (c <= 0) U.push_back(p);
            }
            bool upOK = pu0 > 0 ? (cost() + 1 <= best + maxUp && rng.u() < pUpCur) : (cost() + 1 <= best + cap && rng.u() < pUp0);
            if (U.empty() && !upOK) continue;
            zeroed.clear();
            int s = addLight(w);
            int u = -1;
            sup[s] = -1;
            {
                int nd = 0;
                for (int t : inc[s]) if (derives(t, s) && rng(++nd) == 0) sup[s] = t;
                if (sup[s] < 0) { delLight(s); zeroed.clear(); continue; }
                double pm = -1, um = 1e18;
                for (int y : {ta[sup[s]], tb[sup[s]], tc[sup[s]]}) if (y != s) pm = max(pm, posv[y]);
                for (int t : inc[s]) for (int y : {ta[t], tb[t], tc[t]}) if (y != s && posv[y] > pm) um = min(um, posv[y]);
                posv[s] = um < 1e17 ? (rng(2) ? um - 1e-3 * rng.u() : pm + (um - pm) * rng.u()) : pm + 1e-3 * rng.u();
            }
            if (!U.empty()) {
                stU++;
                for (size_t i = U.size(); i > 1; i--) swap(U[i - 1], U[rng(i)]);
                for (int x : U) if (crit[x] == 0 && tryRemove(x)) { u = x; break; }
            }
            if (u < 0 && !upOK) { delLight(s); zeroed.clear(); continue; }
            pairs<true>(w);
            if (u >= 0) {
                stSwap++;
                commitRemove(u);
                accSince++;
                int r = pruneZeroed(s);
                if (accSince % critFull == 0) r += pruneAll(s);
                if (r) onState();
                if (chkEvery > 0 && accSince % chkEvery == 0 && cost() <= best + 1) {
                    int minOv = INT_MAX;
                    if (fastListSchedule(8, minOv) && minOv <= 6) {
                        feasSet = orderedSet();
                    } else {
                        vector<array<int, 4>> o2;
                        if (schedule(o2, 1, chkIters, -1)) feasSet = orderedSet();
                        else if (minOv > 6) { stBack++; loadSet(feasSet); }
                    }
                }
            } else {
                stUp++;
                zeroed.clear();
            }
        }
    }
};

static bool extractSet(const Puzzle& p, const vector<array<int, 4>>& prog, vector<u64>& outSet) {
    vector<u64> regs(p.regs, 0);
    vector<char> def(p.regs, 0);
    unordered_set<u64> seen;
    for (size_t i = 0; i < p.start.size(); i++) {
        regs[i] = p.start[i];
        def[i] = 1;
        seen.insert(p.start[i]);
    }
    outSet.clear();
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
        if (seen.insert(r).second) outSet.push_back(r);
    }
    for (u64 t : p.targets) if (!seen.count(t)) return false;
    return outSet.size() + p.start.size() <= (size_t)(MV - 16);
}

int main(int argc, char** argv) {
    double tper = 10, T = 0.25, reset = 5;
    u64 seed = 1;
    int cap = 2, verbose = 0, cycles = 1, trace = 0, maxUp = 12;
    int spareMax = 0, shrinkEvery = 64, shrinkTrials = 3;
    double pu0 = 0, pu1 = 1e-5, big = 0, rbFrac = 0, deepP = 0, hotP = 0.35, xoverEvery = 45.0, spareFrac = 0.45;
    bool schedOnly = false;
    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        if (a == "--time") tper = atof(argv[++i]);
        else if (a == "--seed") seed = atoll(argv[++i]);
        else if (a == "--T") T = atof(argv[++i]);
        else if (a == "--cap") cap = atoi(argv[++i]);
        else if (a == "--max-up") maxUp = atoi(argv[++i]);
        else if (a == "--spare") spareMax = atoi(argv[++i]);
        else if (a == "--spare-frac") spareFrac = atof(argv[++i]);
        else if (a == "--shrink-every") shrinkEvery = atoi(argv[++i]);
        else if (a == "--shrink-trials") shrinkTrials = atoi(argv[++i]);
        else if (a == "--reset") reset = atof(argv[++i]);
        else if (a == "--verbose") verbose = 1;
        else if (a == "--cpu") CPU_CLOCK = true;
        else if (a == "--pu0") pu0 = atof(argv[++i]);
        else if (a == "--pu1") pu1 = atof(argv[++i]);
        else if (a == "--big") big = atof(argv[++i]);
        else if (a == "--rb") rbFrac = atof(argv[++i]);
        else if (a == "--deep") deepP = atof(argv[++i]);
        else if (a == "--hot") hotP = atof(argv[++i]);
        else if (a == "--cycles") cycles = atoi(argv[++i]);
        else if (a == "--xover-every") xoverEvery = atof(argv[++i]);
        else if (a == "--trace") trace = atoi(argv[++i]);
        else if (a == "--sched-only") schedOnly = true;
    }
    ios::sync_with_stdio(false);
    Puzzle p;
    u64 idx = 0;
    while (readBlock(cin, p)) {
        rng.s = (seed * 0x9E3779B97F4A7C15ULL) ^ (hash<string>{}(p.id) + idx++);
        if (!rng.s) rng.s = 1;
        for (int i = 0; i < 10; i++) rng.next();
        auto E = make_unique<Engine>(p);
        double t0 = now();
        vector<u64> S;
        if (!extractSet(p, p.prog, S)) {
            cerr << p.id << " skipped\n";
            continue;
        }
        if (schedOnly) {
            E->loadSet(S);
            if (!E->closureOK(-1)) { cerr << p.id << " closure-fail\n"; continue; }
            vector<array<int, 4>> out;
            int maxL = (int)p.prog.size() + 50;
            if (E->schedule(out, 6, 80000, maxL) && verifyProgram(p, out)) {
                cout << "R " << p.id << " " << p.prog.size() << " " << out.size() << "\n";
                for (auto& x : out) cout << (char)x[0] << " " << x[1] << " " << x[2] << " " << x[3] << "\n";
                cout.flush();
            } else {
                cerr << p.id << " sched-only-fail\n";
            }
            continue;
        }
        for (const auto& ap : p.alts) {
            vector<u64> aSet;
            if (extractSet(p, ap, aSet)) E->altSets.push_back(std::move(aSet));
        }
        E->T = T; E->big = big; E->rbFrac = rbFrac; E->deepP = deepP; E->hotP = hotP;
        E->cap = cap; E->maxUp = maxUp; E->pu0 = pu0; E->pu1 = pu1; E->cycles = cycles; E->xoverEvery = xoverEvery; E->trace = trace;
        E->spareMax = spareMax; E->spareFrac = spareFrac; E->shrinkEvery = shrinkEvery; E->shrinkTrials = shrinkTrials;
        E->best = (int)p.prog.size();
        E->bestProg = p.prog;
        E->bestSet = S;
        E->loadSet(S);
        if (!E->closureOK(-1)) { cerr << p.id << " closure-fail\n"; continue; }
        int c0 = E->cost();
        E->pruneAll(-1);
        E->onState();
        int tri0 = E->nTri, cand0 = (int)E->pt.cand.size();
        E->run(tper, reset);

        if (E->best == (int)p.prog.size()) {
            for (int k = 0; k < 2 && E->endProg.empty(); k++) {
                if (k) E->loadSet(E->feasSet.empty() ? E->bestSet : E->feasSet);
                E->pruneAll(-1);
                vector<array<int, 4>> o;
                if (E->cost() <= E->best && E->schedule(o, 2, 20000, -1) && (int)o.size() <= E->best) {
                    E->endProg = o;
                }
            }
        }
        double dt = now() - t0;
        if (verbose) {
            cerr << p.id << " prog " << p.prog.size() << " set " << c0 << " tri " << tri0 << " cand " << cand0
                 << " alts " << E->altSets.size()
                 << " | prop/s " << (ll)(E->stProp / dt) << " U/s " << (ll)(E->stU / dt)
                 << " swap/s " << (ll)(E->stSwap / dt) << " up/s " << (ll)(E->stUp / dt)
                 << " sched " << E->stSched << " fail " << E->stSchedFail << " beamWin " << E->stBeamWin << " rematWin " << E->stRematWin
                 << " spareShrink " << E->stSpareShrink
                 << " xover " << E->stXover << "/" << E->stXoverWin
                 << " hlp " << E->stHelper << "/" << E->stHelperAcc
                 << " quot " << E->stQuotHit
                 << " rb " << E->stRb << "/" << E->stRbHit << "/" << E->stRbAcc << "/" << E->stRbGain
                 << " back " << E->stBack << " ->";
        }
        cerr << " " << p.id << " " << p.prog.size() << " -> " << E->best << "\n";
        if (E->best < (int)p.prog.size() && verifyProgram(p, E->bestProg)) {
            cout << "R " << p.id << " " << p.prog.size() << " " << E->bestProg.size() << "\n";
            for (auto& x : E->bestProg) cout << (char)x[0] << " " << x[1] << " " << x[2] << " " << x[3] << "\n";
            cout.flush();
        } else if (!E->endProg.empty() && E->endProg.size() <= p.prog.size() && verifyProgram(p, E->endProg)) {
            cout << (E->endProg.size() < p.prog.size() ? "R " : "V ") << p.id << " " << p.prog.size() << " " << E->endProg.size() << "\n";
            for (auto& x : E->endProg) cout << (char)x[0] << " " << x[1] << " " << x[2] << " " << x[3] << "\n";
            cout.flush();
        }
    }
}
