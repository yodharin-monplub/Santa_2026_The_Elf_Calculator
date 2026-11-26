// Model 25A: Exact Internal Sub-DAG (2->1, 3->1, 3->2) Bridge Rewriter + Plateau Walk
// Targets connected 2-node and 3-node internal non-target subgraphs via exact inverse-bridge intersection
// over R1(V \ U) and chained R2, with full Kahn topological check, 3-stage 48-reg scheduling, and exact verifyProgram.
#include <bits/stdc++.h>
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
    u64 s = 88172645463325252ULL;
    u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    u64 operator()(u64 n) { return (u64)(((unsigned __int128)next() * n) >> 64); }
    double u() { return (next() >> 11) * 0x1.0p-53; }
};

struct Puzzle {
    string id;
    vector<u64> start, targets;
    u64 L;
    int regs;
    vector<array<int, 4>> prog;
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
    while (in >> ws) {
        if (in.peek() != 'A') break;
        string atag, apid;
        int an;
        in >> atag >> apid >> an;
        for (int i = 0; i < an; i++) {
            string op;
            int a, b, d;
            in >> op >> a >> b >> d;
        }
    }
    return true;
}

static inline u64 appOp(int op, u64 a, u64 b, u64 L) {
    if (a == 0 || b == 0) return 0;
    if (op == '+') return (a <= L - b) ? a + b : 0;
    if (op == '-') return (a > b) ? a - b : 0;
    if (op == '*') return (a <= L / b) ? a * b : 0;
    if (op == '/') return (a % b == 0) ? a / b : 0;
    return 0;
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
        u64 v = appOp(op, regs[i], regs[j], P.L);
        if (v < 1 || v > P.L) return false;
        regs[d] = v;
        def[d] = 1;
        seen.insert(v);
    }
    for (u64 t : P.targets) if (!seen.count(t)) return false;
    return true;
}

static constexpr int MAXN = 768;
static constexpr int NW = (MAXN + 63) / 64;
static constexpr uint16_t SELF_P = 0xFFFF;

struct Mask {
    u64 w[NW]{};
    void clear() { memset(w, 0, sizeof w); }
    inline void set(int i) { w[i >> 6] |= 1ULL << (i & 63); }
    inline void clr(int i) { w[i >> 6] &= ~(1ULL << (i & 63)); }
    inline bool test(int i) const { return (w[i >> 6] >> (i & 63)) & 1ULL; }
    inline void orWith(const Mask& o) {
        for (int k = 0; k < NW; k++) w[k] |= o.w[k];
    }
};

struct RawNode {
    u64 val;
    uint8_t op;  // 0 for start
    int pa, pb;  // indices in raw vector, -1 for start
};

struct AltRec {
    uint16_t a, b;
    uint8_t op;
};

struct InvCand {
    u64 x;
    uint16_t p;   // node idx or SELF_P
    uint8_t op;   // '+', '-', '*', '/'
    uint8_t xleft;// 1 if w = x op p, 0 if w = p op x
};

static inline u64 hsh(u64 v) {
    v ^= v >> 30; v *= 0xbf58476d1ce4e5b9ULL;
    v ^= v >> 27; v *= 0x94d049bb133111ebULL;
    return v ^ (v >> 31);
}

static inline u64 isqrt64(u64 n) {
    u64 r = (u64)sqrtl((long double)n);
    while (r * r > n) r--;
    while ((r + 1) <= n / (r + 1)) r++;
    return r;
}

struct R1Hash {
    static constexpr size_t SZ = 1ULL << 20;
    static constexpr size_t MASK = SZ - 1;
    struct Wit {
        uint16_t a, b;
        uint8_t op;
        int32_t next;
    };
    vector<u64> key;
    vector<int32_t> head;
    vector<uint16_t> cnt;
    vector<uint32_t> used;
    vector<Wit> pool;

    R1Hash() : key(SZ, 0), head(SZ, -1), cnt(SZ, 0) {
        used.reserve(250000);
        pool.reserve(400000);
    }

    void clear() {
        for (uint32_t idx : used) {
            key[idx] = 0;
            head[idx] = -1;
            cnt[idx] = 0;
        }
        used.clear();
        pool.clear();
    }

    inline size_t slot(u64 v) const {
        size_t i = hsh(v) & MASK;
        while (key[i] && key[i] != v) i = (i + 1) & MASK;
        return i;
    }

    inline void add(u64 v, uint16_t a, uint16_t b, uint8_t op) {
        size_t i = hsh(v) & MASK;
        while (key[i] && key[i] != v) i = (i + 1) & MASK;
        if (!key[i]) {
            key[i] = v;
            head[i] = -1;
            cnt[i] = 0;
            used.push_back((uint32_t)i);
        }
        if (cnt[i] >= 10) return;
        int32_t idx = (int32_t)pool.size();
        pool.push_back({a, b, op, head[i]});
        head[i] = idx;
        cnt[i]++;
    }

    inline int32_t lookupHead(u64 v) const {
        size_t i = hsh(v) & MASK;
        while (key[i]) {
            if (key[i] == v) return head[i];
            i = (i + 1) & MASK;
        }
        return -1;
    }

    bool findValid(u64 v, const Mask& forbid, AltRec& out) const {
        for (int32_t cur = lookupHead(v); cur >= 0; cur = pool[cur].next) {
            const auto& w = pool[cur];
            if (!forbid.test(w.a) && !forbid.test(w.b)) {
                out = {w.a, w.b, w.op};
                return true;
            }
        }
        return false;
    }
};

struct Val2Node {
    static constexpr size_t SZ = 1ULL << 13;
    static constexpr size_t MASK = SZ - 1;
    u64 key[SZ]{};
    int16_t val[SZ]{};
    vector<uint16_t> used;

    void clear() {
        for (uint16_t i : used) key[i] = 0;
        used.clear();
    }
    void put(u64 k, int16_t v) {
        size_t i = hsh(k) & MASK;
        while (key[i] && key[i] != k) i = (i + 1) & MASK;
        if (!key[i]) {
            key[i] = k;
            used.push_back((uint16_t)i);
        }
        val[i] = v;
    }
    inline int get(u64 k) const {
        size_t i = hsh(k) & MASK;
        while (key[i]) {
            if (key[i] == k) return val[i];
            i = (i + 1) & MASK;
        }
        return -1;
    }
};

struct SubdagEngine {
    const Puzzle& P;
    Rng rng;
    R1Hash r1;
    Val2Node v2n;

    int N = 0, ns = 0;
    vector<u64> vals;
    vector<uint8_t> op;
    vector<int> pa, pb;
    vector<char> isS, isT;
    vector<Mask> anc, desc;
    vector<vector<int>> users;
    vector<vector<AltRec>> alt_rec;
    vector<vector<InvCand>> Sw;

    // Stats
    ll stTry2 = 0, stWin2 = 0, stTry3 = 0, stWin3 = 0;
    ll stWin1 = 0, stPlat = 0, stSched = 0, stSchedFail = 0, stRematWin = 0;

    explicit SubdagEngine(const Puzzle& p, u64 seed) : P(p) { rng.s = seed; }

    // Decode input program to minimal DCE value DAG (preserving starts 0..ns-1)
    bool initFromProg(const vector<array<int, 4>>& prog, vector<RawNode>& outRaw) {
        outRaw.clear();
        unordered_map<u64, int> vmap;
        vector<int> reg(P.regs, -1);
        for (size_t i = 0; i < P.start.size(); i++) {
            u64 sv = P.start[i];
            auto it = vmap.find(sv);
            if (it == vmap.end()) {
                int idx = (int)outRaw.size();
                outRaw.push_back({sv, 0, -1, -1});
                vmap[sv] = idx;
                reg[i] = idx;
            } else {
                reg[i] = it->second;
            }
        }
        for (const auto& ins : prog) {
            int i = ins[1], j = ins[2], d = ins[3];
            int a = reg[i], b = reg[j];
            if (a < 0 || b < 0) return false;
            u64 v = appOp(ins[0], outRaw[a].val, outRaw[b].val, P.L);
            if (!v) return false;
            auto it = vmap.find(v);
            if (it != vmap.end()) {
                reg[d] = it->second;
            } else {
                int idx = (int)outRaw.size();
                outRaw.push_back({v, (uint8_t)ins[0], a, b});
                vmap[v] = idx;
                reg[d] = idx;
            }
        }
        return true;
    }

    // Topological sort + DCE from targets + cycle check + check size < MAXN
    bool canonicalizeRaw(const vector<RawNode>& rawIn, vector<RawNode>& canonOut, int nsIn) {
        int m = (int)rawIn.size();
        if (m >= MAXN) return false;
        unordered_map<u64, int> vmap;
        vmap.reserve(m * 2 + 16);
        for (int i = 0; i < m; i++) vmap[rawIn[i].val] = i;

        vector<char> need(m, 0);
        vector<int> st;
        for (u64 t : P.targets) {
            auto it = vmap.find(t);
            if (it == vmap.end()) return false;
            if (!need[it->second]) { need[it->second] = 1; st.push_back(it->second); }
        }
        for (int i = 0; i < nsIn; i++) need[i] = 1;
        while (!st.empty()) {
            int u = st.back();
            st.pop_back();
            if (rawIn[u].op == 0) continue;
            int a = rawIn[u].pa, b = rawIn[u].pb;
            if (a < 0 || b < 0 || a >= m || b >= m) return false;
            if (!need[a]) { need[a] = 1; st.push_back(a); }
            if (!need[b]) { need[b] = 1; st.push_back(b); }
        }

        // Verify arithmetic & run Kahn topological sort on needed subgraph
        vector<int> indeg(m, 0);
        vector<vector<int>> adj(m);
        int needCnt = 0;
        for (int i = 0; i < m; i++) {
            if (!need[i]) continue;
            needCnt++;
            if (rawIn[i].op == 0) continue;
            int a = rawIn[i].pa, b = rawIn[i].pb;
            if (a == i || b == i) return false;
            if (appOp(rawIn[i].op, rawIn[a].val, rawIn[b].val, P.L) != rawIn[i].val) return false;
            adj[a].push_back(i);
            indeg[i]++;
            if (b != a) {
                adj[b].push_back(i);
                indeg[i]++;
            }
        }

        vector<int> order;
        order.reserve(needCnt);
        // Starts first in exact order 0..nsIn-1
        for (int i = 0; i < nsIn; i++) {
            if (indeg[i] != 0) return false;
            order.push_back(i);
        }
        deque<int> q;
        for (int i = 0; i < nsIn; i++) {
            for (int nxt : adj[i]) {
                if (--indeg[nxt] == 0) q.push_back(nxt);
            }
        }
        while (!q.empty()) {
            int u = q.front();
            q.pop_front();
            order.push_back(u);
            for (int nxt : adj[u]) {
                if (--indeg[nxt] == 0) q.push_back(nxt);
            }
        }
        if ((int)order.size() != needCnt) return false;

        vector<int> remap(m, -1);
        canonOut.clear();
        canonOut.reserve(needCnt);
        for (int oldIdx : order) {
            remap[oldIdx] = (int)canonOut.size();
            RawNode rn = rawIn[oldIdx];
            if (rn.op != 0) {
                rn.pa = remap[rn.pa];
                rn.pb = remap[rn.pb];
            }
            canonOut.push_back(rn);
        }
        return true;
    }

    // Populate DAG structures & precompute R1, alt_rec, Sw
    void loadCanonical(const vector<RawNode>& canon, int nsIn, bool buildAllCaches = true) {
        N = (int)canon.size();
        ns = nsIn;
        vals.resize(N);
        op.resize(N);
        pa.resize(N);
        pb.resize(N);
        isS.assign(N, 0);
        isT.assign(N, 0);
        anc.assign(N, Mask{});
        desc.assign(N, Mask{});
        users.assign(N, {});
        alt_rec.assign(N, {});
        v2n.clear();

        unordered_set<u64> tset(P.targets.begin(), P.targets.end());
        for (int i = 0; i < N; i++) {
            vals[i] = canon[i].val;
            op[i] = canon[i].op;
            pa[i] = canon[i].pa;
            pb[i] = canon[i].pb;
            isS[i] = (i < ns);
            isT[i] = (tset.count(vals[i]) > 0);
            v2n.put(vals[i], (int16_t)i);

            anc[i].clear();
            anc[i].set(i);
            if (!isS[i]) {
                anc[i].orWith(anc[pa[i]]);
                anc[i].orWith(anc[pb[i]]);
                users[pa[i]].push_back(i);
                if (pb[i] != pa[i]) users[pb[i]].push_back(i);
            }
        }
        for (int i = 0; i < N; i++) {
            for (int j = i; j < N; j++) {
                if (anc[j].test(i)) desc[i].set(j);
            }
        }
        if (!buildAllCaches) return;

        r1.clear();
        for (int i = 0; i < N; i++) {
            u64 a = vals[i];
            for (int j = 0; j <= i; j++) {
                u64 b = vals[j];
                auto rec = [&](u64 v, uint8_t opk, int aa, int bb) {
                    if (!v) return;
                    int ex = v2n.get(v);
                    if (ex >= 0) {
                        if (!isS[ex] && aa < ex && bb < ex && alt_rec[ex].size() < 48) {
                            alt_rec[ex].push_back({(uint16_t)aa, (uint16_t)bb, opk});
                        }
                    } else {
                        r1.add(v, (uint16_t)aa, (uint16_t)bb, opk);
                    }
                };
                if (a <= P.L - b) rec(a + b, '+', i, j);
                if (b > 1 && a > 1 && a <= P.L / b) rec(a * b, '*', i, j);
                if (a > b) {
                    rec(a - b, '-', i, j);
                    if (b > 1 && a % b == 0) rec(a / b, '/', i, j);
                } else if (b > a) {
                    rec(b - a, '-', j, i);
                    if (a > 1 && b % a == 0) rec(b / a, '/', j, i);
                } else {
                    // a == b -> 1
                    rec(1, '/', i, j);
                }
            }
        }

        Sw.assign(N, {});
        for (int w = ns; w < N; w++) {
            u64 T = vals[w];
            auto& vec = Sw[w];
            vec.reserve(N * 3);
            for (int p = 0; p < N; p++) {
                if (anc[p].test(w)) continue;  // descendant of w -> cycle
                u64 pv = vals[p];
                if (T > pv) vec.push_back({T - pv, (uint16_t)p, '+', 1});
                if (T <= P.L - pv) vec.push_back({T + pv, (uint16_t)p, '-', 1});
                if (pv > T) vec.push_back({pv - T, (uint16_t)p, '-', 0});
                if (pv > 1 && T % pv == 0) vec.push_back({T / pv, (uint16_t)p, '*', 1});
                if (pv > 1 && T <= P.L / pv) vec.push_back({T * pv, (uint16_t)p, '/', 1});
                if (pv > T && pv % T == 0) vec.push_back({pv / T, (uint16_t)p, '/', 0});
            }
            if ((T & 1ULL) == 0 && T >= 2) vec.push_back({T >> 1, SELF_P, '+', 1});
            u64 sr = isqrt64(T);
            if (sr > 1 && sr * sr == T) vec.push_back({sr, SELF_P, '*', 1});
            sort(vec.begin(), vec.end(), [](const InvCand& A, const InvCand& B) {
                return A.x < B.x;
            });
        }
    }

    // ---------------- 3-Stage 48-Register Scheduler ----------------
    struct Sch {
        vector<int> seq, da, db;
        vector<uint8_t> sop;
    };

    int overflow(const Sch& sc, vector<int>& liveAt) const {
        int m = (int)sc.seq.size();
        vector<int> lastU(N, -1), die(m + 1, 0);
        for (int i = 0; i < m; i++) {
            int x = sc.seq[i];
            lastU[sc.da[x]] = i;
            lastU[sc.db[x]] = i;
        }
        int cur = 0, ov = 0;
        for (int s = 0; s < ns; s++) if (lastU[s] >= 0) { cur++; die[lastU[s]]++; }
        liveAt.assign(m, 0);
        for (int i = 0; i < m; i++) {
            int x = sc.seq[i];
            int need = cur - die[i] + 1;
            liveAt[i] = need;
            if (need > P.regs) ov += (need - P.regs);
            cur -= die[i];
            if (lastU[x] > i) { cur++; die[lastU[x]]++; }
        }
        return ov;
    }

    bool emitSchedule(const Sch& sc, vector<array<int, 4>>& out) const {
        int m = (int)sc.seq.size();
        vector<int> lastU(N, -1), reg(N, -1), occ(P.regs, -1);
        for (int i = 0; i < m; i++) {
            int x = sc.seq[i];
            lastU[sc.da[x]] = i;
            lastU[sc.db[x]] = i;
        }
        unordered_map<u64, int> sreg;
        for (int k = 0; k < (int)P.start.size(); k++) sreg.emplace(P.start[k], k);
        for (int s = 0; s < ns; s++) {
            int k = sreg.at(vals[s]);
            if (lastU[s] >= 0) { reg[s] = k; occ[k] = s; }
        }
        out.clear();
        out.reserve(m);
        for (int i = 0; i < m; i++) {
            int x = sc.seq[i], a = sc.da[x], b = sc.db[x];
            int r1 = reg[a], r2 = reg[b];
            if (r1 < 0 || r2 < 0) return false;
            if (lastU[a] == i) occ[r1] = -1;
            if (lastU[b] == i) occ[r2] = -1;
            int d = -1;
            for (int r = 0; r < P.regs; r++) if (occ[r] < 0) { d = r; break; }
            if (d < 0) return false;
            out.push_back({sc.sop[x], r1, r2, d});
            reg[x] = d;
            if (lastU[x] > i) occ[d] = x;
        }
        return verifyProgram(P, out);
    }

    bool fastListSchedule(int trials, int& minOv, Sch& bestOvSch) {
        int m = N - ns;
        // Include primary recipe + earlier alt_rec as candidate derivations
        for (int tr = 0; tr < trials; tr++) {
            double noise = (tr == 0) ? 0.0 : (0.15 + 2.5 * tr / max(1, trials - 1));
            Sch cur;
            cur.seq.reserve(m);
            cur.da.assign(N, -1);
            cur.db.assign(N, -1);
            cur.sop.assign(N, 0);
            vector<char> done(N, 0), inR(N, 0);
            vector<int> ready, degApprox(N, 0);
            for (int i = 0; i < ns; i++) done[i] = 1;
            for (int u = ns; u < N; u++) {
                degApprox[pa[u]]++;
                if (pb[u] != pa[u]) degApprox[pb[u]]++;
            }
            auto pushReady = [&]() {
                ready.clear();
                for (int u = ns; u < N; u++) {
                    if (done[u]) continue;
                    if (done[pa[u]] && done[pb[u]]) { ready.push_back(u); continue; }
                    for (const auto& al : alt_rec[u]) {
                        if (done[al.a] && done[al.b]) { ready.push_back(u); break; }
                    }
                }
            };
            pushReady();
            while ((int)cur.seq.size() < m) {
                if (ready.empty()) break;
                int bIdx = -1, bda = -1, bdb = -1;
                uint8_t bop = 0;
                double bSc = -1e18;
                for (size_t ri = 0; ri < ready.size(); ri++) {
                    int x = ready[ri];
                    int da = -1, db = -1;
                    uint8_t sop = 0;
                    double nodeSc = -1e18;
                    auto eval = [&](int a, int b, uint8_t okind, int bonus) {
                        if (!done[a] || !done[b]) return;
                        int frees = bonus;
                        if (degApprox[a] <= 1) frees += 2;
                        if (b != a && degApprox[b] <= 1) frees += 2;
                        double s = frees + (isT[x] ? 0.4 : 0.0) - 0.002 * x;
                        if (s > nodeSc) { nodeSc = s; da = a; db = b; sop = okind; }
                    };
                    eval(pa[x], pb[x], op[x], 1);
                    for (const auto& al : alt_rec[x]) eval(al.a, al.b, al.op, 0);
                    if (da < 0) continue;
                    double tot = nodeSc + noise * (rng.u() - 0.5);
                    if (tot > bSc) { bSc = tot; bIdx = (int)ri; bda = da; bdb = db; bop = sop; }
                }
                if (bIdx < 0) break;
                int x = ready[bIdx];
                done[x] = 1;
                cur.da[x] = bda; cur.db[x] = bdb; cur.sop[x] = bop;
                cur.seq.push_back(x);
                degApprox[bda]--;
                if (bdb != bda) degApprox[bdb]--;
                // Incremental ready update
                ready[bIdx] = ready.back();
                ready.pop_back();
                inR.assign(N, 0);
                for (int r : ready) inR[r] = 1;
                for (int u : users[x]) {
                    if (!done[u] && !inR[u] && done[pa[u]] && done[pb[u]]) {
                        inR[u] = 1;
                        ready.push_back(u);
                    }
                }
                if (ready.empty() && (int)cur.seq.size() < m) pushReady();
            }
            if ((int)cur.seq.size() != m) continue;
            vector<int> la;
            int ov = overflow(cur, la);
            if (ov < minOv) { minOv = ov; bestOvSch = cur; }
            if (ov == 0) { bestOvSch = std::move(cur); return true; }
        }
        return false;
    }

    bool annealOrder(Sch& sc, int iters, int& minOv, Sch& bestOvSch) {
        int m = (int)sc.seq.size();
        vector<int> liveAt;
        int cur = overflow(sc, liveAt);
        if (cur == 0) return true;
        vector<int> idxOf(N, -1);
        for (int i = 0; i < m; i++) idxOf[sc.seq[i]] = i;
        vector<vector<int>> ulist(N);
        for (int x : sc.seq) {
            ulist[sc.da[x]].push_back(x);
            if (sc.db[x] != sc.da[x]) ulist[sc.db[x]].push_back(x);
        }
        vector<int> hot;
        double Ts = 1.5;
        for (int it = 0; it < iters; it++) {
            double T = Ts * (1.0 - (double)it / iters) + 0.05;
            if ((it & 31) == 0) {
                hot.clear();
                for (int k = 0; k < m; k++) if (liveAt[k] > P.regs) hot.push_back(k);
            }
            int i = (int)rng(m);
            if (!hot.empty() && rng(10) < 7) {
                int hk = hot[rng(hot.size())];
                i = (rng(2) == 0) ? max(0, hk - (int)rng(20)) : hk;
            }
            int x = sc.seq[i];
            int lo = max(idxOf[sc.da[x]], idxOf[sc.db[x]]) + 1, hi = m - 1;
            for (int u : ulist[x]) hi = min(hi, idxOf[u] - 1);
            if (hi <= lo) continue;
            int j = lo + (int)rng(hi - lo + 1);
            if (j == i) continue;
            auto mv = [&](int f, int t) {
                if (f < t) rotate(sc.seq.begin() + f, sc.seq.begin() + f + 1, sc.seq.begin() + t + 1);
                else rotate(sc.seq.begin() + t, sc.seq.begin() + f, sc.seq.begin() + f + 1);
            };
            mv(i, j);
            int c2 = overflow(sc, liveAt);
            if (c2 < minOv) { minOv = c2; bestOvSch = sc; }
            if (c2 <= cur || rng.u() < exp((cur - c2) / T)) {
                cur = c2;
                for (int k = min(i, j); k <= max(i, j); k++) idxOf[sc.seq[k]] = k;
                if (cur == 0) return true;
            } else {
                mv(j, i);
                overflow(sc, liveAt);
            }
        }
        return false;
    }

    bool rematSchedule(const Sch& base, vector<array<int, 4>>& out, int maxLen) {
        int m = (int)base.seq.size();
        if (m >= maxLen) return false;
        vector<vector<int>> uses(N);
        for (int i = 0; i < m; i++) {
            int x = base.seq[i];
            uses[base.da[x]].push_back(i);
            if (base.db[x] != base.da[x]) uses[base.db[x]].push_back(i);
        }
        bool gotAny = false;
        vector<array<int, 4>> bestOut;
        int curBest = maxLen;
        unordered_map<u64, int> sreg;
        for (int k = 0; k < (int)P.start.size(); k++) sreg.emplace(P.start[k], k);

        for (int tr = 0; tr < 16; tr++) {
            vector<int> occ(P.regs, -1), regOf(N, -1);
            for (int s = 0; s < ns; s++) {
                if (!uses[s].empty()) {
                    int k = sreg.at(vals[s]);
                    regOf[s] = k;
                    occ[k] = s;
                }
            }
            vector<array<int, 4>> prog;
            prog.reserve(maxLen);
            bool aborted = false;

            auto nextUse = [&](int s, int curStep) -> int {
                const auto& u = uses[s];
                auto it = lower_bound(u.begin(), u.end(), curStep);
                return (it == u.end()) ? INT_MAX : *it;
            };
            auto pickEvict = [&](int curStep, int p1, int p2) -> int {
                for (int r = 0; r < P.regs; r++) {
                    if (occ[r] < 0) return r;
                    if (occ[r] != p1 && occ[r] != p2 && nextUse(occ[r], curStep) == INT_MAX) return r;
                }
                int br = -1;
                double bsc = 1e18;
                for (int r = 0; r < P.regs; r++) {
                    int s = occ[r];
                    if (s == p1 || s == p2 || isS[s]) continue;
                    int nu = nextUse(s, curStep);
                    bool easy = (regOf[base.da[s]] >= 0 && regOf[base.db[s]] >= 0);
                    double c = (easy ? 1.0 : 4.0) * 10000.0 - (double)nu + (tr ? (rng.u() - 0.5) * 400.0 : 0.0);
                    if (c < bsc) { bsc = c; br = r; }
                }
                return br;
            };
            auto ensureLoaded = [&](auto& self, int x, int curStep, int otherProt, int depth) -> int {
                if (regOf[x] >= 0) return regOf[x];
                if (isS[x] || depth > 14 || (int)prog.size() + 1 >= curBest) { aborted = true; return -1; }
                int a = base.da[x], b = base.db[x];
                int ra = self(self, a, curStep, otherProt, depth + 1);
                if (aborted) return -1;
                int rb = self(self, b, curStep, ra, depth + 1);
                if (aborted) return -1;
                int d = pickEvict(curStep, ra, (otherProt >= 0 ? occ[otherProt] : -1));
                if (d < 0 || occ[d] == a || occ[d] == b || (int)prog.size() + 1 >= curBest) { aborted = true; return -1; }
                if (occ[d] >= 0) regOf[occ[d]] = -1;
                prog.push_back({base.sop[x], ra, rb, d});
                occ[d] = x;
                regOf[x] = d;
                return d;
            };
            for (int i = 0; i < m && !aborted; i++) {
                int x = base.seq[i], a = base.da[x], b = base.db[x];
                int ra = ensureLoaded(ensureLoaded, a, i, -1, 0);
                if (aborted) break;
                int rb = ensureLoaded(ensureLoaded, b, i, ra, 0);
                if (aborted) break;
                int freeA = (nextUse(a, i + 1) == INT_MAX) ? ra : -1;
                int freeB = (nextUse(b, i + 1) == INT_MAX) ? rb : -1;
                int d = (freeA >= 0) ? freeA : ((freeB >= 0) ? freeB : pickEvict(i + 1, a, b));
                if (d < 0 || (int)prog.size() + 1 >= curBest) { aborted = true; break; }
                if (freeA >= 0 && d != freeA) { regOf[occ[freeA]] = -1; occ[freeA] = -1; }
                if (freeB >= 0 && d != freeB && occ[freeB] >= 0) { regOf[occ[freeB]] = -1; occ[freeB] = -1; }
                if (occ[d] >= 0) regOf[occ[d]] = -1;
                prog.push_back({base.sop[x], ra, rb, d});
                if (nextUse(x, i + 1) < INT_MAX) { occ[d] = x; regOf[x] = d; }
                else { occ[d] = -1; regOf[x] = -1; }
            }
            if (!aborted && (int)prog.size() < curBest && verifyProgram(P, prog)) {
                curBest = (int)prog.size();
                bestOut = std::move(prog);
                gotAny = true;
            }
        }
        if (gotAny) { out = std::move(bestOut); return true; }
        return false;
    }

    bool scheduleDAG(vector<array<int, 4>>& out, int tries, int iters, int maxRematLen) {
        stSched++;
        int minOv = INT_MAX;
        Sch bestOv;
        if (fastListSchedule(24, minOv, bestOv) && emitSchedule(bestOv, out)) return true;
        for (int i = 0; i < tries; i++) {
            Sch sc = bestOv;
            if (!sc.seq.empty() && annealOrder(sc, iters, minOv, bestOv) && emitSchedule(bestOv, out)) return true;
        }
        if (maxRematLen > 0 && !bestOv.seq.empty() && (N - ns) < maxRematLen) {
            if (rematSchedule(bestOv, out, maxRematLen)) {
                stRematWin++;
                return true;
            }
        }
        stSchedFail++;
        return false;
    }

    // ---------------- Splice Builder & Verifier ----------------
    struct BrokenFix {
        int w;
        u64 partnerVal;  // ignored if usesSelf
        uint8_t op;
        bool xleft;
        uint8_t whichNew;  // 0 = first new val, 1 = second new val
        bool usesSelf;     // true if w = x op x
    };
    struct NewNodeSpec {
        u64 v;
        uint8_t op;
        int paIdx;  // index in V if < N, or N + k if k-th new node
        int pbIdx;
    };

    bool tryCommitSplice(const vector<char>& inU, const vector<int>& B,
                         const vector<AltRec>& rewires, const vector<int>& rewireNodes,
                         const vector<NewNodeSpec>& newNodes, const vector<BrokenFix>& fixes,
                         vector<array<int, 4>>& outProg, int maxLenLimit) {
        int mNew = (int)newNodes.size();
        int totalRaw = N + mNew;
        if (totalRaw >= MAXN) return false;

        vector<RawNode> raw(totalRaw);
        for (int i = 0; i < N; i++) {
            raw[i] = {vals[i], op[i], pa[i], pb[i]};
        }
        for (int k = 0; k < mNew; k++) {
            raw[N + k] = {newNodes[k].v, newNodes[k].op, newNodes[k].paIdx, newNodes[k].pbIdx};
        }
        for (size_t i = 0; i < rewireNodes.size(); i++) {
            int w = rewireNodes[i];
            raw[w].op = rewires[i].op;
            raw[w].pa = rewires[i].a;
            raw[w].pb = rewires[i].b;
        }
        for (const auto& f : fixes) {
            int newIdx = N + f.whichNew;
            int pIdx = newIdx;
            if (!f.usesSelf) {
                pIdx = v2n.get(f.partnerVal);
                if (pIdx < 0) {
                    // partner could also be newNodes[0] if N1 feeds N2, handle lookup
                    bool foundNew = false;
                    for (int k = 0; k < mNew; k++) {
                        if (newNodes[k].v == f.partnerVal) { pIdx = N + k; foundNew = true; break; }
                    }
                    if (!foundNew) return false;
                }
            }
            raw[f.w].op = f.op;
            if (f.xleft) { raw[f.w].pa = newIdx; raw[f.w].pb = pIdx; }
            else { raw[f.w].pa = pIdx; raw[f.w].pb = newIdx; }
        }
        // Sever deleted U so canonicalizeRaw confirms they are dead / unreachable
        for (int i = 0; i < N; i++) {
            if (inU[i]) {
                raw[i].val = 0;  // cannot match any target or valid intermediate
            }
        }
        vector<RawNode> canon;
        if (!canonicalizeRaw(raw, canon, ns)) return false;
        if ((int)canon.size() - ns >= maxLenLimit) return false;

        SubdagEngine tmp(P, rng.next());
        tmp.loadCanonical(canon, ns, true);
        vector<array<int, 4>> schedOut;
        if (!tmp.scheduleDAG(schedOut, 4, 3000, maxLenLimit)) return false;
        if ((int)schedOut.size() >= maxLenLimit) return false;

        outProg = std::move(schedOut);
        return true;
    }

    // Collect broken set B and alt-rewires for deletion set U
    bool analyzeU(const vector<int>& U, vector<char>& inU, vector<int>& B,
                  vector<int>& rewireNodes, vector<AltRec>& rewires) const {
        inU.assign(N, 0);
        for (int u : U) inU[u] = 1;
        B.clear();
        rewireNodes.clear();
        rewires.clear();
        for (int w = ns; w < N; w++) {
            if (inU[w]) continue;
            if (!inU[pa[w]] && !inU[pb[w]]) continue;
            bool fixedAlt = false;
            for (const auto& al : alt_rec[w]) {
                if (!inU[al.a] && !inU[al.b]) {
                    rewireNodes.push_back(w);
                    rewires.push_back(al);
                    fixedAlt = true;
                    break;
                }
            }
            if (!fixedAlt) B.push_back(w);
        }
        return true;
    }

    struct IntHit {
        u64 x;
        int swIdx[6];  // index into Sw[B[k]]
    };

    // Intersect Sw[B[k]] across k where (subMask >> k) & 1, filtering !inU[p]
    void intersectB(const vector<int>& B, int subMask, const vector<char>& inU,
                    vector<IntHit>& out, int capOut = 256) const {
        out.clear();
        int nb = (int)B.size();
        int first = -1;
        for (int k = 0; k < nb; k++) if ((subMask >> k) & 1) { first = k; break; }
        if (first < 0) return;

        const auto& v0 = Sw[B[first]];
        u64 lastX = 0;
        for (int idx = 0; idx < (int)v0.size(); idx++) {
            const auto& e = v0[idx];
            if (e.p != SELF_P && inU[e.p]) continue;
            if (v2n.get(e.x) >= 0) continue;  // skip existing V values (alt_rec already covers)
            if (e.x != lastX) {
                IntHit h{};
                h.x = e.x;
                h.swIdx[first] = idx;
                out.push_back(h);
                lastX = e.x;
            }
        }
        for (int k = first + 1; k < nb && !out.empty(); k++) {
            if (!((subMask >> k) & 1)) continue;
            const auto& vk = Sw[B[k]];
            vector<IntHit> nxt;
            nxt.reserve(min(out.size(), (size_t)128));
            size_t j = 0;
            for (const auto& h : out) {
                while (j < vk.size() && vk[j].x < h.x) j++;
                size_t j2 = j;
                int chosen = -1;
                while (j2 < vk.size() && vk[j2].x == h.x) {
                    if (vk[j2].p == SELF_P || !inU[vk[j2].p]) { chosen = (int)j2; break; }
                    j2++;
                }
                if (chosen >= 0) {
                    IntHit nh = h;
                    nh.swIdx[k] = chosen;
                    nxt.push_back(nh);
                    if ((int)nxt.size() >= capOut) break;
                }
            }
            out.swap(nxt);
        }
        if ((int)out.size() > capOut) out.resize(capOut);
    }

    // Attempt k -> 0 or k -> 1 replacement for deletion set U
    bool solveKto1(const vector<int>& U, vector<array<int, 4>>& outProg, int curLen) {
        vector<char> inU;
        vector<int> B, rNodes;
        vector<AltRec> rAlts;
        analyzeU(U, inU, B, rNodes, rAlts);

        if (B.empty()) {
            return tryCommitSplice(inU, B, rAlts, rNodes, {}, {}, outProg, curLen);
        }
        if ((int)B.size() > 6) return false;

        Mask forbid;
        for (int u : U) forbid.set(u);
        for (int w : B) forbid.orWith(desc[w]);

        vector<IntHit> hits;
        int fullMask = (1 << B.size()) - 1;
        intersectB(B, fullMask, inU, hits, 2000);
        int tried = 0;
        for (const auto& h : hits) {
            AltRec w0{};
            if (!r1.findValid(h.x, forbid, w0)) continue;
            vector<NewNodeSpec> nsSpec = {{h.x, w0.op, (int)w0.a, (int)w0.b}};
            vector<BrokenFix> fixes;
            fixes.reserve(B.size());
            for (size_t k = 0; k < B.size(); k++) {
                const auto& e = Sw[B[k]][h.swIdx[k]];
                fixes.push_back({B[k], e.p == SELF_P ? 0 : vals[e.p], e.op, e.xleft != 0, 0, e.p == SELF_P});
            }
            if (tryCommitSplice(inU, B, rAlts, rNodes, nsSpec, fixes, outProg, curLen)) return true;
            if (++tried >= 4) break;
        }
        return false;
    }

    // Attempt 3 -> 2 replacement (parallel R1 x R1 AND chained x in R1 -> y = x op p)
    bool solve3to2(const vector<int>& U, vector<array<int, 4>>& outProg, int curLen, int& singleBCnt) {
        vector<char> inU;
        vector<int> B, rNodes;
        vector<AltRec> rAlts;
        analyzeU(U, inU, B, rNodes, rAlts);
        int nb = (int)B.size();
        if (nb == 0) {
            return tryCommitSplice(inU, B, rAlts, rNodes, {}, {}, outProg, curLen);
        }
        if (nb > 5) return false;

        Mask forbidAll;
        for (int u : U) forbidAll.set(u);
        for (int w : B) forbidAll.orWith(desc[w]);

        int fullMask = (1 << nb) - 1;
        // 1) Try 3 -> 1 first
        {
            vector<IntHit> hits;
            intersectB(B, fullMask, inU, hits, 2000);
            int tried = 0;
            for (const auto& h : hits) {
                AltRec w0{};
                if (!r1.findValid(h.x, forbidAll, w0)) continue;
                vector<NewNodeSpec> nsSpec = {{h.x, w0.op, (int)w0.a, (int)w0.b}};
                vector<BrokenFix> fixes;
                for (int k = 0; k < nb; k++) {
                    const auto& e = Sw[B[k]][h.swIdx[k]];
                    fixes.push_back({B[k], e.p == SELF_P ? 0 : vals[e.p], e.op, e.xleft != 0, 0, e.p == SELF_P});
                }
                if (tryCommitSplice(inU, B, rAlts, rNodes, nsSpec, fixes, outProg, curLen)) return true;
                if (++tried >= 4) break;
            }
        }

        // 2) Parallel 3 -> 2: partition B into B1 (bit 0 in B1) and B2 = B \ B1
        if (nb >= 2) {
            for (int m1 = 1; m1 < fullMask; m1++) {
                if (!(m1 & 1)) continue;
                int m2 = fullMask ^ m1;
                Mask f1, f2;
                for (int u : U) { f1.set(u); f2.set(u); }
                for (int k = 0; k < nb; k++) {
                    if ((m1 >> k) & 1) f1.orWith(desc[B[k]]);
                    else f2.orWith(desc[B[k]]);
                }
                vector<IntHit> h1, h2;
                intersectB(B, m1, inU, h1, 1500);
                if (h1.empty()) continue;
                AltRec wx{}, wy{};
                int idx1 = -1;
                for (size_t i = 0; i < h1.size(); i++) {
                    if (r1.findValid(h1[i].x, f1, wx)) { idx1 = (int)i; break; }
                }
                if (idx1 < 0) continue;
                intersectB(B, m2, inU, h2, 1500);
                for (size_t j = 0; j < h2.size(); j++) {
                    if (h2[j].x == h1[idx1].x) continue;
                    if (!r1.findValid(h2[j].x, f2, wy)) continue;
                    vector<NewNodeSpec> nsSpec = {
                        {h1[idx1].x, wx.op, (int)wx.a, (int)wx.b},
                        {h2[j].x, wy.op, (int)wy.a, (int)wy.b}
                    };
                    vector<BrokenFix> fixes;
                    for (int k = 0; k < nb; k++) {
                        bool in1 = ((m1 >> k) & 1) != 0;
                        const auto& e = Sw[B[k]][in1 ? h1[idx1].swIdx[k] : h2[j].swIdx[k]];
                        fixes.push_back({B[k], e.p == SELF_P ? 0 : vals[e.p], e.op, e.xleft != 0,
                                         (uint8_t)(in1 ? 0 : 1), e.p == SELF_P});
                    }
                    if (tryCommitSplice(inU, B, rAlts, rNodes, nsSpec, fixes, outProg, curLen)) return true;
                    break;
                }
            }
        }

        // 3) Chained 3 -> 2: x in R1(V \ forbidAll), y = x op p (or x op x) -> fixes B2, x fixes B1 = B \ B2
        // Case A: B1 != empty, B2 = B \ B1 (B2 != empty)
        if (nb >= 2) {
            for (int m1 = 1; m1 < fullMask; m1++) {
                int m2 = fullMask ^ m1;
                vector<IntHit> h1, h2;
                intersectB(B, m1, inU, h1, 1500);
                if (h1.empty()) continue;
                vector<pair<int, AltRec>> validX;
                for (size_t i = 0; i < h1.size(); i++) {
                    AltRec wx{};
                    if (r1.findValid(h1[i].x, forbidAll, wx)) {
                        validX.push_back({(int)i, wx});
                        if (validX.size() >= 12) break;
                    }
                }
                if (validX.empty()) continue;
                intersectB(B, m2, inU, h2, 1500);
                if (h2.empty()) continue;
                auto findH2 = [&](u64 y) -> int {
                    int lo = 0, hi = (int)h2.size() - 1;
                    while (lo <= hi) {
                        int mid = (lo + hi) >> 1;
                        if (h2[mid].x == y) return mid;
                        if (h2[mid].x < y) lo = mid + 1;
                        else hi = mid - 1;
                    }
                    return -1;
                };
                for (auto& [ix, wx] : validX) {
                    u64 xv = h1[ix].x;
                    auto testY = [&](u64 yv, uint8_t yop, int pIdx, bool xIsA) -> bool {
                        if (!yv || yv == xv || v2n.get(yv) >= 0) return false;
                        int jy = findH2(yv);
                        if (jy < 0) return false;
                        int paN = xIsA ? N : pIdx;
                        int pbN = xIsA ? pIdx : N;
                        vector<NewNodeSpec> nsSpec = {
                            {xv, wx.op, (int)wx.a, (int)wx.b},
                            {yv, yop, paN, pbN}
                        };
                        vector<BrokenFix> fixes;
                        for (int k = 0; k < nb; k++) {
                            bool in1 = ((m1 >> k) & 1) != 0;
                            const auto& e = Sw[B[k]][in1 ? h1[ix].swIdx[k] : h2[jy].swIdx[k]];
                            fixes.push_back({B[k], e.p == SELF_P ? 0 : vals[e.p], e.op, e.xleft != 0,
                                             (uint8_t)(in1 ? 0 : 1), e.p == SELF_P});
                        }
                        return tryCommitSplice(inU, B, rAlts, rNodes, nsSpec, fixes, outProg, curLen);
                    };
                    if (xv <= P.L - xv && testY(xv + xv, '+', N, true)) return true;
                    if (xv > 1 && xv <= P.L / xv && testY(xv * xv, '*', N, true)) return true;
                    for (int p = 0; p < N; p++) {
                        if (forbidAll.test(p)) continue;
                        u64 pv = vals[p];
                        if (xv <= P.L - pv && testY(xv + pv, '+', p, true)) return true;
                        if (xv > pv && testY(xv - pv, '-', p, true)) return true;
                        if (pv > xv && testY(pv - xv, '-', p, false)) return true;
                        if (xv > 1 && pv > 1 && xv <= P.L / pv && testY(xv * pv, '*', p, true)) return true;
                        if (pv > 1 && xv % pv == 0 && testY(xv / pv, '/', p, true)) return true;
                        if (xv > 1 && pv % xv == 0 && testY(pv / xv, '/', p, false)) return true;
                    }
                }
            }
        }

        // Case B: B1 == empty, B2 == B (y fixes all broken nodes B, x in R1(V') -> y = x op p)
        {
            vector<IntHit> h2;
            intersectB(B, fullMask, inU, h2, 1500);
            if (!h2.empty()) {
                int maxCheck = (nb == 1) ? (++singleBCnt <= 150 ? min((int)h2.size(), 90) : 0)
                                         : min((int)h2.size(), 64);
                // If nb == 1 prioritize smaller-bit y candidates which have higher chance in R1
                vector<int> idxOrder(h2.size());
                iota(idxOrder.begin(), idxOrder.end(), 0);
                if (nb == 1 && (int)h2.size() > maxCheck && maxCheck > 0) {
                    partial_sort(idxOrder.begin(), idxOrder.begin() + maxCheck, idxOrder.end(),
                                 [&](int a, int b) { return h2[a].x < h2[b].x; });
                }
                for (int oi = 0; oi < maxCheck; oi++) {
                    const auto& hy = h2[idxOrder[oi]];
                    u64 yv = hy.x;
                    auto tryX = [&](u64 xv, uint8_t yop, int pIdx, bool xIsA) -> bool {
                        if (!xv || xv == yv || v2n.get(xv) >= 0) return false;
                        AltRec wx{};
                        if (!r1.findValid(xv, forbidAll, wx)) return false;
                        int paN = xIsA ? N : pIdx;
                        int pbN = xIsA ? pIdx : N;
                        vector<NewNodeSpec> nsSpec = {
                            {xv, wx.op, (int)wx.a, (int)wx.b},
                            {yv, yop, paN, pbN}
                        };
                        vector<BrokenFix> fixes;
                        for (int k = 0; k < nb; k++) {
                            const auto& e = Sw[B[k]][hy.swIdx[k]];
                            fixes.push_back({B[k], e.p == SELF_P ? 0 : vals[e.p], e.op, e.xleft != 0, 1, e.p == SELF_P});
                        }
                        return tryCommitSplice(inU, B, rAlts, rNodes, nsSpec, fixes, outProg, curLen);
                    };
                    if ((yv & 1ULL) == 0 && yv >= 2 && tryX(yv >> 1, '+', N, true)) return true;
                    u64 sr = isqrt64(yv);
                    if (sr > 1 && sr * sr == yv && tryX(sr, '*', N, true)) return true;
                    for (int p = 0; p < N; p++) {
                        if (forbidAll.test(p)) continue;
                        u64 pv = vals[p];
                        if (yv > pv && tryX(yv - pv, '+', p, true)) return true;
                        if (yv <= P.L - pv && tryX(yv + pv, '-', p, true)) return true;
                        if (pv > yv && tryX(pv - yv, '-', p, false)) return true;
                        if (pv > 1 && yv % pv == 0 && tryX(yv / pv, '*', p, true)) return true;
                        if (pv > 1 && yv <= P.L / pv && tryX(yv * pv, '/', p, true)) return true;
                        if (pv > yv && pv % yv == 0 && tryX(pv / yv, '/', p, false)) return true;
                    }
                }
            }
        }
        return false;
    }

    // Enumerate all connected pairs & triples of removable (non-start, non-target) internal nodes
    void genCandidates(vector<vector<int>>& pairsOut, vector<vector<int>>& triplesOut) {
        pairsOut.clear();
        triplesOut.clear();
        auto rem = [&](int u) { return u >= ns && !isS[u] && !isT[u]; };
        vector<vector<int>> adj(N);
        auto addEdge = [&](int a, int b) {
            if (a == b || !rem(a) || !rem(b)) return;
            adj[a].push_back(b);
            adj[b].push_back(a);
        };
        for (int u = ns; u < N; u++) {
            if (rem(u)) {
                addEdge(u, pa[u]);
                addEdge(u, pb[u]);
            }
            // Co-parents of u (u may be target!)
            addEdge(pa[u], pb[u]);
        }
        // Co-parents across users of shared parents? Also connect pairs sharing a consumer w
        for (int p = ns; p < N; p++) {
            if (!rem(p)) continue;
            // siblings: nodes u1, u2 that both feed some consumer w via different paths? Already covered by pa/pb of w.
        }
        for (int i = 0; i < N; i++) {
            sort(adj[i].begin(), adj[i].end());
            adj[i].erase(unique(adj[i].begin(), adj[i].end()), adj[i].end());
        }
        unordered_set<u64> seen2, seen3;
        for (int a = ns; a < N; a++) {
            if (!rem(a)) continue;
            for (int b : adj[a]) {
                if (a < b) {
                    u64 k2 = ((u64)a << 16) | (u64)b;
                    if (seen2.insert(k2).second) pairsOut.push_back({a, b});
                }
                for (int c : adj[b]) {
                    if (c == a) continue;
                    int x[3] = {a, b, c};
                    sort(x, x + 3);
                    u64 k3 = ((u64)x[0] << 32) | ((u64)x[1] << 16) | (u64)x[2];
                    if (seen3.insert(k3).second) triplesOut.push_back({x[0], x[1], x[2]});
                }
            }
        }
        shuffle(pairsOut.begin(), pairsOut.end(), mt19937_64(rng.next()));
        shuffle(triplesOut.begin(), triplesOut.end(), mt19937_64(rng.next()));
    }

    // 1->1 internal node plateau perturbation (equal cost, distinct value, valid 48-reg schedule)
    bool perturb1to1(vector<array<int, 4>>& outProg, int curLen) {
        vector<int> cands;
        for (int u = ns; u < N; u++) if (!isS[u] && !isT[u]) cands.push_back(u);
        shuffle(cands.begin(), cands.end(), mt19937_64(rng.next()));
        int tries = 0;
        for (int u : cands) {
            if (++tries > 24) break;
            vector<int> U = {u};
            vector<char> inU;
            vector<int> B, rNodes;
            vector<AltRec> rAlts;
            analyzeU(U, inU, B, rNodes, rAlts);
            if (B.empty()) {
                if (tryCommitSplice(inU, B, rAlts, rNodes, {}, {}, outProg, curLen)) return true;
                continue;
            }
            if (B.size() > 4) continue;
            Mask forbid;
            forbid.set(u);
            for (int w : B) forbid.orWith(desc[w]);
            vector<IntHit> hits;
            intersectB(B, (1 << B.size()) - 1, inU, hits, 200);
            shuffle(hits.begin(), hits.end(), mt19937_64(rng.next()));
            int htry = 0;
            for (const auto& h : hits) {
                if (h.x == vals[u]) continue;
                AltRec wx{};
                if (!r1.findValid(h.x, forbid, wx)) continue;
                vector<NewNodeSpec> nsSpec = {{h.x, wx.op, (int)wx.a, (int)wx.b}};
                vector<BrokenFix> fixes;
                for (size_t k = 0; k < B.size(); k++) {
                    const auto& e = Sw[B[k]][h.swIdx[k]];
                    fixes.push_back({B[k], e.p == SELF_P ? 0 : vals[e.p], e.op, e.xleft != 0, 0, e.p == SELF_P});
                }
                if (tryCommitSplice(inU, B, rAlts, rNodes, nsSpec, fixes, outProg, curLen + 1)) {
                    return true;
                }
                if (++htry >= 3) break;
            }
        }
        return false;
    }
};

int main(int argc, char** argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    double tPerPuzzle = 45.0;
    u64 baseSeed = 42;
    int maxTriples = 12000;
    bool alwaysEmit = false;

    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        if (a == "--time" && i + 1 < argc) tPerPuzzle = stod(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) baseSeed = stoull(argv[++i]);
        else if (a == "--max-triples" && i + 1 < argc) maxTriples = stoi(argv[++i]);
        else if (a == "--cpu") CPU_CLOCK = true;
        else if (a == "--always-emit") alwaysEmit = true;
    }

    vector<Puzzle> puzzles;
    Puzzle pz;
    while (readBlock(cin, pz)) puzzles.push_back(std::move(pz));

    for (size_t pi = 0; pi < puzzles.size(); pi++) {
        const Puzzle& P = puzzles[pi];
        double t0 = now();
        double deadline = t0 + tPerPuzzle;

        vector<array<int, 4>> bestProg = P.prog;
        int initLen = (int)P.prog.size();
        int bestLen = initLen;

        SubdagEngine eng(P, baseSeed + pi * 1000003ULL);
        vector<RawNode> raw, canon;
        if (!eng.initFromProg(P.prog, raw) || !eng.canonicalizeRaw(raw, canon, (int)raw.size())) {
            // Compute ns carefully: distinct starts count
            //Wait: raw contains distinct starts first!
        }

        // Exact ns count from initFromProg starts:
        int ns = 0;
        {
            unordered_set<u64> sset;
            for (u64 sv : P.start) if (sset.insert(sv).second) ns++;
        }

        if (!eng.initFromProg(P.prog, raw) || !eng.canonicalizeRaw(raw, canon, ns)) {
            cerr << P.id << " init failed\n";
            continue;
        }
        eng.loadCanonical(canon, ns, true);

        // If pure DCE + reschedule already shorter than initLen, capture win immediately!
        if (eng.N - ns < bestLen) {
            vector<array<int, 4>> dceOut;
            if (eng.scheduleDAG(dceOut, 6, 4000, bestLen) && (int)dceOut.size() < bestLen) {
                bestLen = (int)dceOut.size();
                bestProg = std::move(dceOut);
                cerr << P.id << " DCE win: " << initLen << " -> " << bestLen << "\n";
            }
        }

        vector<array<int, 4>> curProg = bestProg;
        int curLen = bestLen;
        int round = 0;

        while (now() < deadline) {
            // Reload curProg cleanly into fresh engine
            vector<RawNode> rCur, cCur;
            if (!eng.initFromProg(curProg, rCur) || !eng.canonicalizeRaw(rCur, cCur, ns)) break;
            eng.loadCanonical(cCur, ns, true);

            bool improved = false;
            // 1) Check 1 -> 0 singleton redundancy
            for (int u = ns; u < eng.N && now() < deadline; u++) {
                if (eng.isS[u] || eng.isT[u]) continue;
                vector<array<int, 4>> cand;
                vector<int> U = {u};
                vector<char> inU;
                vector<int> B, rN;
                vector<AltRec> rA;
                eng.analyzeU(U, inU, B, rN, rA);
                if (B.empty() && eng.tryCommitSplice(inU, B, rA, rN, {}, {}, cand, curLen)) {
                    curProg = cand; curLen = (int)cand.size();
                    eng.stWin1++; improved = true;
                    break;
                }
            }
            if (improved) {
                if (curLen < bestLen) { bestLen = curLen; bestProg = curProg; }
                continue;
            }

            vector<vector<int>> pairs, triples;
            eng.genCandidates(pairs, triples);

            // 2) Exhaustive connected pairs (2 -> 1)
            for (const auto& U : pairs) {
                if (now() >= deadline) break;
                eng.stTry2++;
                vector<array<int, 4>> cand;
                if (eng.solveKto1(U, cand, curLen)) {
                    curProg = cand; curLen = (int)cand.size();
                    eng.stWin2++; improved = true;
                    break;
                }
            }
            if (improved) {
                if (curLen < bestLen) { bestLen = curLen; bestProg = curProg; }
                continue;
            }

            // 3) Connected triples (3 -> 1 and 3 -> 2)
            int singleBCnt = 0;
            int lim3 = min((int)triples.size(), maxTriples);
            for (int ti = 0; ti < lim3 && now() < deadline; ti++) {
                eng.stTry3++;
                vector<array<int, 4>> cand;
                if (eng.solve3to2(triples[ti], cand, curLen, singleBCnt)) {
                    curProg = cand; curLen = (int)cand.size();
                    eng.stWin3++; improved = true;
                    break;
                }
            }
            if (improved) {
                if (curLen < bestLen) { bestLen = curLen; bestProg = curProg; }
                continue;
            }

            // 4) Stuck on local optimum: perform 1->1 internal plateau move
            if (now() >= deadline) break;
            vector<array<int, 4>> platProg;
            if (eng.perturb1to1(platProg, bestLen)) {
                curProg = std::move(platProg);
                curLen = (int)curProg.size();
                eng.stPlat++;
            } else {
                // Reload bestProg occasionally if perturbation dried up
                curProg = bestProg;
                curLen = bestLen;
                if (++round > 5 && now() - t0 > 2.0) break;
            }
        }

        cerr << P.id << " " << initLen << " -> " << bestLen
             << " | try2=" << eng.stTry2 << " win2=" << eng.stWin2
             << " try3=" << eng.stTry3 << " win3=" << eng.stWin3
             << " plat=" << eng.stPlat << " schedFail=" << eng.stSchedFail
             << " t=" << fixed << setprecision(1) << (now() - t0) << "s\n";

        if ((bestLen < initLen || alwaysEmit) && verifyProgram(P, bestProg)) {
            cout << "R " << P.id << " " << bestProg.size() << "\n";
            for (const auto& ins : bestProg) {
                cout << (char)ins[0] << " " << ins[1] << " " << ins[2] << " " << ins[3] << "\n";
            }
        }
    }
    return 0;
}
