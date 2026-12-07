// bilin_lns.cpp — Model 33: Bilinear (R0xR2, R1xR1, R1xR2, R2xR2) + Wide-Congruence
// Beam LNS & Fresh Constructive Solver with Exact DAG Deduplication and 48-Reg Scheduling.
//
// Compile: g++ -O3 -march=native -std=c++17 -Wall -Wextra -o Other/bin/bilin_lns Model/model33/bilin_lns.cpp

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace std;
using u64 = uint64_t;
using u128 = __uint128_t;

static double now_sec() {
    return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}

static inline u64 mix64(u64 x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

enum OpCode : int { OP_NONE = -1, OP_ADD = 0, OP_SUB = 1, OP_MUL = 2, OP_DIV = 3 };
static inline char op_to_char(int op) {
    static const char T[4] = {'+', '-', '*', '/'};
    return (op >= 0 && op < 4) ? T[op] : '?';
}
static inline int char_to_op(char c) {
    if (c == '+') return OP_ADD;
    if (c == '-') return OP_SUB;
    if (c == '*') return OP_MUL;
    if (c == '/') return OP_DIV;
    return -1;
}

static inline u64 apply_op(int op, u64 a, u64 b, u64 limit) {
    if (a == 0 || b == 0) return 0;
    switch (op) {
        case OP_ADD: {
            if (a > limit - b) return 0;
            return a + b;
        }
        case OP_SUB: {
            return (a > b && a - b <= limit) ? (a - b) : 0;
        }
        case OP_MUL: {
            u128 p = (u128)a * (u128)b;
            return (p >= 1 && p <= (u128)limit) ? (u64)p : 0;
        }
        case OP_DIV: {
            if (b == 0 || a % b != 0) return 0;
            u64 v = a / b;
            return (v >= 1 && v <= limit) ? v : 0;
        }
    }
    return 0;
}

struct Inst {
    int op, a, b, d;
};

struct Puzzle {
    string id;
    u64 limit = 0;
    int nreg = 48;
    vector<u64> starts;
    vector<u64> targets;
    vector<Inst> prog;
};

struct Node {
    u64 v = 0;
    int op = OP_NONE;
    int a = -1, b = -1;
};

// -------------------- Independent Exact Replay Verifier --------------------
static bool verify_program(const Puzzle& P, const vector<Inst>& prog, string* err = nullptr) {
    if ((int)prog.size() > 4096) {
        if (err) *err = "too many instructions";
        return false;
    }
    vector<u64> regs(P.nreg, 0);
    vector<uint8_t> def(P.nreg, 0);
    unordered_set<u64> need(P.targets.begin(), P.targets.end());
    for (size_t i = 0; i < P.starts.size(); i++) {
        if ((int)i >= P.nreg) {
            if (err) *err = "too many starts";
            return false;
        }
        regs[i] = P.starts[i];
        def[i] = 1;
        need.erase(P.starts[i]);
    }
    for (size_t k = 0; k < prog.size(); k++) {
        const auto& ins = prog[k];
        if (ins.op < 0 || ins.op > 3 || ins.a < 0 || ins.a >= P.nreg ||
            ins.b < 0 || ins.b >= P.nreg || ins.d < 0 || ins.d >= P.nreg) {
            if (err) *err = "invalid register/op index at step " + to_string(k);
            return false;
        }
        if (!def[ins.a] || !def[ins.b]) {
            if (err) *err = "undefined register read at step " + to_string(k);
            return false;
        }
        u64 v = apply_op(ins.op, regs[ins.a], regs[ins.b], P.limit);
        if (v == 0) {
            if (err) *err = "illegal op/value at step " + to_string(k);
            return false;
        }
        regs[ins.d] = v;
        def[ins.d] = 1;
        need.erase(v);
    }
    if (!need.empty()) {
        if (err) *err = "missing targets: " + to_string(need.size());
        return false;
    }
    return true;
}

// -------------------- DAG Conversion, DCE & 48-Reg Scheduling --------------------
static vector<Node> dce_nodes(const Puzzle& P, const vector<Node>& raw) {
    int n = (int)raw.size();
    unordered_set<u64> tset(P.targets.begin(), P.targets.end());
    vector<uint8_t> keep(n, 0);
    vector<int> st;
    for (int i = 0; i < n; i++) {
        if (tset.count(raw[i].v)) st.push_back(i);
    }
    while (!st.empty()) {
        int u = st.back();
        st.pop_back();
        if (keep[u]) continue;
        keep[u] = 1;
        if (raw[u].op >= 0) {
            st.push_back(raw[u].a);
            st.push_back(raw[u].b);
        }
    }
    vector<int> remap(n, -1);
    vector<Node> out;
    out.reserve(n);
    for (int i = 0; i < n; i++) {
        if (raw[i].op < 0 || keep[i]) {
            Node x = raw[i];
            if (x.op >= 0) {
                x.a = remap[x.a];
                x.b = remap[x.b];
                if (x.a < 0 || x.b < 0) continue;
            }
            remap[i] = (int)out.size();
            out.push_back(x);
        }
    }
    return out;
}

static vector<Node> prog_to_nodes(const Puzzle& P, const vector<Inst>& prog) {
    vector<Node> nodes;
    unordered_map<u64, int> idx;
    vector<int> reg(P.nreg, -1);
    for (size_t i = 0; i < P.starts.size(); i++) {
        u64 s = P.starts[i];
        auto it = idx.find(s);
        if (it == idx.end()) {
            idx[s] = (int)nodes.size();
            reg[i] = (int)nodes.size();
            nodes.push_back({s, OP_NONE, -1, -1});
        } else {
            reg[i] = it->second;
        }
    }
    for (const auto& ins : prog) {
        int pa = reg[ins.a], pb = reg[ins.b];
        u64 v = apply_op(ins.op, nodes[pa].v, nodes[pb].v, P.limit);
        auto it = idx.find(v);
        if (it != idx.end()) {
            reg[ins.d] = it->second;
            continue;
        }
        int id = (int)nodes.size();
        idx[v] = id;
        reg[ins.d] = id;
        nodes.push_back({v, ins.op, pa, pb});
    }
    return dce_nodes(P, nodes);
}

static int count_nonstart(const vector<Node>& nodes) {
    int c = 0;
    for (const auto& nd : nodes) if (nd.op >= 0) c++;
    return c;
}

// Emit register program for topological node list (starts first or anywhere before use).
// Returns true if fits in P.nreg registers and verifies.
static bool emit_nodes_in_order(const Puzzle& P, const vector<Node>& nodes, vector<Inst>& prog) {
    int n = (int)nodes.size();
    prog.clear();
    vector<int> last(n, -1);
    for (int k = 0; k < n; k++) {
        if (nodes[k].op >= 0) {
            last[nodes[k].a] = k;
            last[nodes[k].b] = k;
        }
    }
    vector<int> regof(n, -1);
    vector<uint8_t> busy(P.nreg, 0);
    for (size_t i = 0; i < P.starts.size(); i++) {
        for (int k = 0; k < n; k++) {
            if (nodes[k].op < 0 && nodes[k].v == P.starts[i]) {
                regof[k] = (int)i;
                if (last[k] >= 0) busy[i] = 1;
            }
        }
    }
    for (int k = 0; k < n; k++) {
        const Node& x = nodes[k];
        if (x.op < 0) continue;
        int ra = regof[x.a], rb = regof[x.b];
        if (ra < 0 || rb < 0) return false;
        if (last[x.a] == k) busy[ra] = 0;
        if (last[x.b] == k) busy[rb] = 0;
        int d = -1;
        for (int r = 0; r < P.nreg; r++) {
            if (!busy[r]) { d = r; break; }
        }
        if (d < 0) return false;
        prog.push_back({x.op, ra, rb, d});
        regof[k] = d;
        if (last[k] > k) busy[d] = 1;
    }
    return verify_program(P, prog);
}

static vector<Node> reorder_nodes(const vector<Node>& nodes, const vector<int>& order) {
    int n = (int)nodes.size();
    vector<int> pos(n, -1);
    for (int i = 0; i < n; i++) pos[order[i]] = i;
    vector<Node> out(n);
    for (int i = 0; i < n; i++) {
        Node x = nodes[order[i]];
        if (x.op >= 0) {
            x.a = pos[x.a];
            x.b = pos[x.b];
        }
        out[i] = x;
    }
    return out;
}

static bool greedy_list_schedule(const Puzzle& P, const vector<Node>& nodes, vector<Inst>& prog) {
    int n = (int)nodes.size();
    vector<vector<int>> users(n);
    vector<int> indeg(n, 0), rem(n, 0);
    for (int k = 0; k < n; k++) {
        if (nodes[k].op >= 0) {
            users[nodes[k].a].push_back(k);
            if (nodes[k].b != nodes[k].a) users[nodes[k].b].push_back(k);
            indeg[k] = (nodes[k].a == nodes[k].b) ? 1 : 2;
        }
    }
    for (int k = 0; k < n; k++) rem[k] = (int)users[k].size();
    vector<int> order;
    order.reserve(n);
    vector<int> ready;
    for (int k = 0; k < n; k++) if (nodes[k].op < 0) order.push_back(k);
    for (int k = 0; k < n; k++) if (nodes[k].op < 0) {
        for (int u : users[k]) if (--indeg[u] == 0) ready.push_back(u);
    }
    while (!ready.empty()) {
        int bi = -1, bscore = numeric_limits<int>::min();
        for (int idx = 0; idx < (int)ready.size(); idx++) {
            int u = ready[idx];
            const Node& x = nodes[u];
            int fr = (rem[x.a] == 1) + (x.b != x.a && rem[x.b] == 1);
            int stay = (rem[u] > 0) ? 1 : 0;
            int sc = (fr - stay) * 100000 - u;
            if (sc > bscore) { bscore = sc; bi = idx; }
        }
        int u = ready[bi];
        ready[bi] = ready.back();
        ready.pop_back();
        order.push_back(u);
        rem[nodes[u].a]--;
        if (nodes[u].b != nodes[u].a) rem[nodes[u].b]--;
        for (int w : users[u]) if (--indeg[w] == 0) ready.push_back(w);
    }
    if ((int)order.size() != n) return false;
    return emit_nodes_in_order(P, reorder_nodes(nodes, order), prog);
}

static bool randomized_list_schedule(const Puzzle& P, const vector<Node>& nodes, vector<Inst>& prog,
                                     int trials, u64 seed, vector<Node>* best_overflow_nodes = nullptr) {
    int n = (int)nodes.size();
    vector<vector<int>> users(n);
    vector<int> indeg0(n, 0);
    for (int k = 0; k < n; k++) {
        if (nodes[k].op >= 0) {
            users[nodes[k].a].push_back(k);
            if (nodes[k].b != nodes[k].a) users[nodes[k].b].push_back(k);
            indeg0[k] = (nodes[k].a == nodes[k].b) ? 1 : 2;
        }
    }
    mt19937_64 R(seed);
    vector<int> rem(n), indeg(n), order;
    order.reserve(n);
    int best_peak = numeric_limits<int>::max();
    vector<int> best_order;

    for (int t = 0; t < trials; t++) {
        for (int k = 0; k < n; k++) { rem[k] = (int)users[k].size(); indeg[k] = indeg0[k]; }
        order.clear();
        int live = 0, peak = 0;
        vector<int> ready;
        for (int k = 0; k < n; k++) {
            if (nodes[k].op < 0) {
                order.push_back(k);
                if (rem[k] > 0) live++;
            }
        }
        peak = live;
        for (int k = 0; k < n; k++) if (nodes[k].op < 0) {
            for (int u : users[k]) if (--indeg[u] == 0) ready.push_back(u);
        }
        double noise = 0.05 + 3.5 * t / max(1, trials - 1);
        while (!ready.empty()) {
            int bi = -1;
            double bs = -1e18;
            for (int idx = 0; idx < (int)ready.size(); idx++) {
                int u = ready[idx];
                const Node& x = nodes[u];
                int fr = (rem[x.a] == 1) + (x.b != x.a && rem[x.b] == 1);
                int post = live - fr + 1;
                double pen = (post > P.nreg) ? -1000.0 * (post - P.nreg) : 0.0;
                int stays = (rem[u] > 0) ? 1 : 0;
                double look = 0.0;
                for (int w : users[u]) {
                    if (indeg[w] == 1) {
                        const Node& y = nodes[w];
                        int o = (y.a == u) ? y.b : y.a;
                        look += 0.5 + ((rem[o] == 1 && o != u) ? 1.0 : 0.0) + (rem[u] == 1 ? 1.0 : 0.0);
                    }
                }
                double sc = pen + 10.0 * (fr - stays) + 1.5 * look + noise * ((double)(R() % 1000) / 1000.0);
                if (sc > bs) { bs = sc; bi = idx; }
            }
            if (bi < 0) break;
            int u = ready[bi];
            ready[bi] = ready.back();
            ready.pop_back();
            const Node& x = nodes[u];
            order.push_back(u);
            int fr = 0;
            if (--rem[x.a] == 0) fr++;
            if (x.b != x.a && --rem[x.b] == 0) fr++;
            // Check peak during instruction execution (destination can reuse freed operand reg!)
            int peak_step = live - fr + 1;
            if (peak_step > peak) peak = peak_step;
            live = live - fr + (rem[u] > 0 ? 1 : 0);
            for (int w : users[u]) if (--indeg[w] == 0) ready.push_back(w);
        }
        if ((int)order.size() != n) continue;
        if (peak < best_peak) {
            best_peak = peak;
            best_order = order;
        }
        if (peak <= P.nreg) {
            if (emit_nodes_in_order(P, reorder_nodes(nodes, order), prog)) return true;
        }
    }
    if (best_overflow_nodes && !best_order.empty()) {
        *best_overflow_nodes = reorder_nodes(nodes, best_order);
    }
    return false;
}

// Bottleneck-focused topological order SA (ported from triwalk_v3 for DAGs that exceed nreg under list scheduling)
static bool sa_order_schedule(const Puzzle& P, const vector<Node>& base_nodes, vector<Inst>& prog,
                              int iters, u64 seed, vector<Node>* out_best_nodes = nullptr) {
    int n = (int)base_nodes.size();
    vector<int> starts_vec, seq;
    for (int i = 0; i < n; i++) {
        if (base_nodes[i].op < 0) starts_vec.push_back(i);
        else seq.push_back(i);
    }
    int m = (int)seq.size();
    if (m == 0) return emit_nodes_in_order(P, base_nodes, prog);

    vector<int> idxOf(n, -1);
    for (int i = 0; i < m; i++) idxOf[seq[i]] = i;

    vector<vector<int>> users(n);
    for (int x : seq) {
        users[base_nodes[x].a].push_back(x);
        if (base_nodes[x].b != base_nodes[x].a) users[base_nodes[x].b].push_back(x);
    }

    vector<int> liveAt(m, 0), endC(m + 1, 0), startLast(n, -1);
    auto eval_overflow = [&]() -> int {
        fill(startLast.begin(), startLast.end(), -1);
        fill(endC.begin(), endC.end(), 0);
        for (int i = 0; i < m; i++) {
            int x = seq[i];
            startLast[base_nodes[x].a] = i;
            startLast[base_nodes[x].b] = i;
        }
        int live = 0;
        for (int s : starts_vec) {
            if (startLast[s] >= 0) { live++; endC[startLast[s]]++; }
        }
        int ov = 0;
        for (int i = 0; i < m; i++) {
            int x = seq[i];
            live -= endC[i];
            live += 1;
            liveAt[i] = live;
            if (live > P.nreg) ov += (live - P.nreg) * 3 + 1;
            if (startLast[x] > i) endC[startLast[x]]++;
            else live -= 1;
        }
        return ov;
    };

    int cur = eval_overflow();
    int minOv = cur;
    vector<int> best_seq = seq;
    if (cur == 0) {
        vector<int> ord = starts_vec;
        ord.insert(ord.end(), seq.begin(), seq.end());
        if (emit_nodes_in_order(P, reorder_nodes(base_nodes, ord), prog)) return true;
    }

    mt19937_64 R(seed);
    vector<int> hot;
    for (int it = 0; it < iters; it++) {
        double T = 1.5 * (1.0 - (double)it / iters) + 0.05;
        if ((it & 31) == 0) {
            hot.clear();
            for (int k = 0; k < m; k++) if (liveAt[k] > P.nreg) hot.push_back(k);
        }
        int i = (int)(R() % m);
        if (!hot.empty() && (R() % 10) < 7) {
            int hk = hot[R() % hot.size()];
            i = (R() % 2 == 0) ? max(0, hk - (int)(R() % 20)) : hk;
        }
        int x = seq[i];
        int lo = max(idxOf[base_nodes[x].a], idxOf[base_nodes[x].b]) + 1;
        int hi = m - 1;
        for (int u : users[x]) hi = min(hi, idxOf[u] - 1);
        if (hi <= lo) continue;
        int j = lo + (int)(R() % (hi - lo + 1));
        if (j == i) continue;
        if (i < j) rotate(seq.begin() + i, seq.begin() + i + 1, seq.begin() + j + 1);
        else rotate(seq.begin() + j, seq.begin() + i, seq.begin() + i + 1);

        int c2 = eval_overflow();
        if (c2 < minOv) { minOv = c2; best_seq = seq; }
        double u01 = (double)(R() % 1000000) / 1000000.0;
        if (c2 <= cur || u01 < exp((cur - c2) / T)) {
            cur = c2;
            for (int k = min(i, j); k <= max(i, j); k++) idxOf[seq[k]] = k;
            if (cur == 0) {
                vector<int> ord = starts_vec;
                ord.insert(ord.end(), seq.begin(), seq.end());
                if (emit_nodes_in_order(P, reorder_nodes(base_nodes, ord), prog)) return true;
            }
        } else {
            if (i < j) rotate(seq.begin() + i, seq.begin() + j, seq.begin() + j + 1);
            else rotate(seq.begin() + j, seq.begin() + j + 1, seq.begin() + i + 1);
        }
    }
    if (out_best_nodes) {
        vector<int> ord = starts_vec;
        ord.insert(ord.end(), best_seq.begin(), best_seq.end());
        *out_best_nodes = reorder_nodes(base_nodes, ord);
    }
    return false;
}

static bool schedule_dag(const Puzzle& P, const vector<Node>& raw_nodes, vector<Inst>& prog,
                         int list_trials = 200, int sa_iters = 40000, u64 seed = 12345) {
    vector<Node> nodes = dce_nodes(P, raw_nodes);
    if (emit_nodes_in_order(P, nodes, prog)) return true;
    if (greedy_list_schedule(P, nodes, prog)) return true;
    vector<Node> best_ov;
    if (randomized_list_schedule(P, nodes, prog, list_trials, seed, &best_ov)) return true;
    if (!best_ov.empty() && sa_iters > 0) {
        if (sa_order_schedule(P, best_ov, prog, sa_iters, seed ^ 0x9e3779b97f4a7c15ULL)) return true;
    }
    return false;
}

// -------------------- Dictionary (R0, R1, R2) + Bloom + Wide ResidueIndex --------------------
struct Expr {
    u64 v;
    int a, b;
    int op;   // OP_NONE for R0 leaves
    int cost; // 0, 1, 2
};

struct FlatIndex {
    vector<u64> keys;
    vector<int32_t> ids;
    vector<uint32_t> used;
    vector<uint64_t> bloom; // 2MB L2-resident bitset (1 << 24 bits)
    size_t mask = 0;

    explicit FlatIndex(int bits = 21) {
        size_t cap = size_t(1) << bits;
        keys.assign(cap, 0);
        ids.assign(cap, -1);
        mask = cap - 1;
        bloom.assign(1u << 18, 0); // 2^18 * 64 = 2^24 bits = 2 MB
    }
    inline void bloom_set(u64 v) {
        u64 h = mix64(v);
        bloom[(h >> 6) & ((1u << 18) - 1)] |= (1ULL << (h & 63));
    }
    inline bool bloom_may_have(u64 v) const {
        u64 h = mix64(v);
        return (bloom[(h >> 6) & ((1u << 18) - 1)] >> (h & 63)) & 1ULL;
    }
    inline size_t find_slot(u64 v) const {
        size_t i = mix64(v) & mask;
        while (keys[i] && keys[i] != v) i = (i + 1) & mask;
        return i;
    }
    inline int get(u64 v) const {
        if (!bloom_may_have(v)) return -1;
        size_t i = find_slot(v);
        return keys[i] ? ids[i] : -1;
    }
    inline bool insert(u64 v, int id) {
        if (used.size() * 8 > keys.size() * 6) return false;
        size_t i = find_slot(v);
        if (keys[i]) return false;
        keys[i] = v;
        ids[i] = id;
        used.push_back((uint32_t)i);
        bloom_set(v);
        return true;
    }
    void clear() {
        if (used.size() > keys.size() / 4) {
            fill(keys.begin(), keys.end(), 0);
        } else {
            for (uint32_t i : used) keys[i] = 0;
        }
        used.clear();
        fill(bloom.begin(), bloom.end(), 0);
    }
};

struct ModTable {
    u64 modulus = 0;
    int mod_id = -1;
    // Open addressing residue -> smallest/largest cost0, cost1, cost2 expr ids
    struct Bucket {
        u64 rem = numeric_limits<u64>::max();
        int lo[3] = {-1, -1, -1};
        int hi[3] = {-1, -1, -1};
    };
    vector<Bucket> tbl;
    size_t mask = 0;
    void build(int id, u64 m, const vector<Expr>& exprs, int upto_n, int max_cost_incl) {
        modulus = m;
        mod_id = id;
        size_t cap = 16;
        while (cap < (size_t)upto_n * 2 + 16 && cap < (size_t)131072) cap <<= 1;
        if (m < cap && (m * 2) <= 131072) {
            cap = 16;
            while (cap < m * 2) cap <<= 1;
        }
        tbl.assign(cap, Bucket{});
        mask = cap - 1;
        size_t fill_cnt = 0;
        for (int i = 0; i < upto_n; i++) {
            int c = exprs[i].cost;
            if (c > max_cost_incl) continue;
            u64 v = exprs[i].v;
            u64 r = v % m;
            size_t slot = mix64(r) & mask;
            while (tbl[slot].rem != numeric_limits<u64>::max() && tbl[slot].rem != r) {
                slot = (slot + 1) & mask;
            }
            if (tbl[slot].rem == numeric_limits<u64>::max()) {
                if (fill_cnt * 4 >= cap * 3) continue; // cap load at 75%
                tbl[slot].rem = r;
                fill_cnt++;
            }
            Bucket& b = tbl[slot];
            if (b.lo[c] < 0 || v < exprs[b.lo[c]].v) b.lo[c] = i;
            if (b.hi[c] < 0 || v > exprs[b.hi[c]].v) b.hi[c] = i;
        }
    }
    inline const Bucket* find(u64 r) const {
        size_t slot = mix64(r) & mask;
        while (tbl[slot].rem != numeric_limits<u64>::max()) {
            if (tbl[slot].rem == r) return &tbl[slot];
            slot = (slot + 1) & mask;
        }
        return nullptr;
    }
};

struct Dictionary {
    u64 limit;
    int max_r2;
    FlatIndex index;
    vector<Expr> e;
    array<vector<pair<u64, int>>, 3> sorted;
    vector<ModTable> res_tables;
    int n0 = 0, n1 = 0;

    explicit Dictionary(u64 limit, int idx_bits = 21, int max_r2 = 600000)
        : limit(limit), max_r2(max_r2), index(idx_bits) {}

    inline void add(u64 v, int a, int b, int op, int cost) {
        if (v > 0 && v <= limit && index.insert(v, (int)e.size())) {
            e.push_back({v, a, b, op, cost});
        }
    }
    inline void combine(int i, int j, int cost) {
        u64 a = e[i].v, b = e[j].v;
        if (a <= limit - b) add(a + b, i, j, OP_ADD, cost);
        if (a != b) add(a > b ? a - b : b - a, a > b ? i : j, a > b ? j : i, OP_SUB, cost);
        if ((u128)a * (u128)b <= (u128)limit) add(a * b, i, j, OP_MUL, cost);
        if (a > b && a % b == 0) add(a / b, i, j, OP_DIV, cost);
        if (b > a && b % a == 0) add(b / a, j, i, OP_DIV, cost);
    }

    void build(const vector<u64>& leaves, bool build_res = true) {
        index.clear();
        e.clear();
        for (auto& s : sorted) s.clear();
        res_tables.clear();

        for (u64 v : leaves) add(v, -1, -1, OP_NONE, 0);
        n0 = (int)e.size();
        for (int i = 0; i < n0; i++) {
            for (int j = 0; j <= i; j++) combine(i, j, 1);
        }
        n1 = (int)e.size();
        // Stride R1 ordering for R2 so we don't starve large R1 entries if max_r2 caps early
        vector<int> r1_ord(max(0, n1 - n0));
        iota(r1_ord.begin(), r1_ord.end(), n0);
        sort(r1_ord.begin(), r1_ord.end(), [&](int x, int y) { return e[x].v < e[y].v; });
        int n_r1_only = (int)r1_ord.size();
        for (int step = 0; step < n_r1_only && (int)e.size() < n1 + max_r2; step++) {
            // Interleave small/mid/large from sorted R1
            int idx = (step & 1) ? r1_ord[n_r1_only - 1 - (step >> 1)] : r1_ord[step >> 1];
            for (int j = 0; j < n0 && (int)e.size() < n1 + max_r2; j++) {
                combine(idx, j, 2);
            }
            // Also square x*x when within limit
            if ((int)e.size() < n1 + max_r2) {
                u64 x = e[idx].v;
                if ((u128)x * (u128)x <= (u128)limit) add(x * x, idx, idx, OP_MUL, 2);
            }
        }
        for (int i = 0; i < (int)e.size(); i++) {
            sorted[e[i].cost].emplace_back(e[i].v, i);
        }
        for (auto& s : sorted) sort(s.begin(), s.end());

        if (build_res) {
            // Select up to 36 non-power-of-2 moduli from R0 U R1 (prioritize R0, then R1 spread)
            vector<pair<u64, int>> mods;
            for (int i = 0; i < n1; i++) {
                u64 v = e[i].v;
                if (v >= 16 && v <= 2000000000ULL && (v & (v - 1)) != 0) {
                    // Prefer cost 0 moduli first, then small/medium R1
                    mods.emplace_back(v, i);
                }
            }
            sort(mods.begin(), mods.end(), [&](auto& A, auto& B) {
                if (e[A.second].cost != e[B.second].cost) return e[A.second].cost < e[B.second].cost;
                return A.first < B.first;
            });
            // Pick up to 36 diverse moduli
            vector<int> chosen;
            for (auto& pr : mods) {
                if ((int)chosen.size() >= 36) break;
                chosen.push_back(pr.second);
            }
            res_tables.resize(chosen.size());
            for (size_t k = 0; k < chosen.size(); k++) {
                int mid = chosen[k];
                // For the first 12 R0 moduli in [500, 1e8], also index R2 if <= 150k (fast ~5ms); else R0 U R1
                int upto = (k < 8 && e[mid].v >= 500 && (int)e.size() <= 350000) ? (int)e.size() : n1;
                int maxc = (upto > n1) ? 2 : 1;
                res_tables[k].build(mid, e[mid].v, e, upto, maxc);
            }
        }
    }
};

// -------------------- Bilinear + Congruence Backward Beam Search --------------------
enum MoveKind : uint8_t {
    MK_LIN = 0,     // v = err op e1  OR  e1 - err  (via link_op: '+', '-', 'r', '*', '/')
    MK_CONG = 1,    // v = (err * f) op a  OR  a - err * f
    MK_BILIN = 2,   // v = (e1 * e2) +/- err  (err is child state, or terminal in dict!)
    MK_TERM_PROD = 3 // exact terminal: v = e1 * e2
};

struct BLink {
    MoveKind kind = MK_LIN;
    char op = '+'; // '+', '-', 'r', '*', '/'
    int e1 = -1;
    int e2 = -1;
    uint8_t src_tag = 0; // 0=lin/cong, 1=B1(R0xR2), 2=B2(R1xR1), 3=B3(R1xR2), 4=B4(R2xR2)
};

struct BState {
    u64 v = 0;
    int cost = 0;
    int parent = -1;
    BLink link;
    double rank = 0.0;
};

struct BCandidate {
    int end_state = -1;
    int term_id = -1;
    BLink term_link; // if terminal is direct e1 * e2 or (e1*e2)+/-e3 without child state
    int est_cost = 0;
    uint8_t src_tag = 0;
};

struct BilinSearch {
    const Dictionary& d;
    int width;
    int budget; // max allowed est_cost for candidates is budget + 2 (so exact dedup can win!)
    double alpha;
    vector<BState> hist, next_beam;
    unordered_map<u64, int> visited;
    vector<BCandidate> cands;
    int best_est = 1000000;

    BilinSearch(const Dictionary& d, int width, int budget, double alpha = 0.18)
        : d(d), width(width), budget(budget), alpha(alpha) {}

    inline int expr_cost(int id) const { return id < 0 ? 0 : (1 + d.e[id].cost); }

    void add_cand(int p, int term_id, BLink tlink, int est_cost, uint8_t tag) {
        if (est_cost > budget + 2) return;
        if (est_cost < best_est) best_est = est_cost;
        cands.push_back({p, term_id, tlink, est_cost, tag});
    }

    void offer_state(int p, u64 nv, int extra_cost, BLink lnk) {
        if (nv == 0 || nv > d.limit) return;
        int ncost = hist[p].cost + extra_cost;
        if (ncost > budget + 2) return;

        int tid = d.index.get(nv);
        if (tid >= 0) {
            // Complete candidate via reaching nv in dict!
            int total = ncost + d.e[tid].cost;
            if (total <= budget + 2) {
                int sid = (int)hist.size();
                hist.push_back({nv, ncost, p, lnk, 0.0});
                add_cand(sid, tid, {}, total, lnk.src_tag);
            }
            return;
        }
        if (ncost + 1 > budget + 2 || nv >= hist[p].v) return;
        double rk = ncost + alpha * log2((double)nv);
        if ((int)next_beam.size() == width && rk >= next_beam.back().rank) return;
        auto vit = visited.find(nv);
        if (vit != visited.end() && vit->second <= ncost) return;
        for (auto it = next_beam.begin(); it != next_beam.end(); ++it) {
            if (it->v == nv) {
                if (it->cost <= ncost) return;
                next_beam.erase(it);
                break;
            }
        }
        BState s{nv, ncost, p, lnk, rk};
        auto pos = upper_bound(next_beam.begin(), next_beam.end(), rk,
                               [](double k, const BState& x) { return k < x.rank; });
        next_beam.insert(pos, s);
        if ((int)next_beam.size() > width) next_beam.pop_back();
    }

    void shifted(int p, u64 diff, int atom_id, char op) {
        int k = 0;
        while (((diff >> k) & 1ULL) == 0) k++;
        for (; k >= 3; k--) {
            int fid = d.index.get(1ULL << k);
            if (fid >= 0) {
                int ec = expr_cost(fid) + expr_cost(atom_id);
                offer_state(p, diff >> k, ec, {MK_CONG, op, fid, atom_id, 0});
                break;
            }
        }
    }

    // Binary search S_target for a * b ~ v (a comes from S_outer)
    void scan_bilinear_bsearch(int p, u64 v, const vector<pair<u64, int>>& S_outer,
                               const vector<pair<u64, int>>& S_inner, uint8_t tag, int keep_top) {
        struct Hit { u64 err; int e1, e2; char op; int cost; };
        vector<Hit> top;
        top.reserve(keep_top + 1);
        int base_c = hist[p].cost;

        for (auto [a, aid] : S_outer) {
            if (a < 2 || a > d.limit) continue;
            int ca = d.e[aid].cost;
            // If ca + min_cb + 2 > budget + 2, could skip? min_cb is 0 or 1 or 2.
            u64 q = v / a;
            auto it = lower_bound(S_inner.begin(), S_inner.end(), make_pair(q, -1));
            int pos0 = (int)(it - S_inner.begin());
            for (int dk = -1; dk <= 1; dk++) {
                int idx = pos0 + dk;
                if (idx < 0 || idx >= (int)S_inner.size()) continue;
                auto [b, bid] = S_inner[idx];
                if (b < 2) continue;
                if ((u128)a * (u128)b > (u128)d.limit) continue;
                u64 prod = a * b;
                int mul_c = ca + d.e[bid].cost + 1;
                if (base_c + mul_c > budget + 2) continue;
                if (prod == v) {
                    add_cand(p, -1, {MK_TERM_PROD, '*', aid, bid, tag}, base_c + mul_c, tag);
                    continue;
                }
                u64 err = (prod < v) ? (v - prod) : (prod - v);
                char op = (prod < v) ? '+' : '-'; // v = prod + err OR v = prod - err
                int eid = d.index.get(err);
                if (eid >= 0) {
                    int tot = base_c + mul_c + 1 + d.e[eid].cost;
                    if (tot <= budget + 2) {
                        int sid = (int)hist.size();
                        hist.push_back({err, base_c + mul_c + 1, p, {MK_BILIN, op, aid, bid, tag}, 0.0});
                        add_cand(sid, eid, {}, tot, tag);
                    }
                } else if (keep_top > 0 && base_c + mul_c + 2 <= budget + 2) {
                    if ((int)top.size() < keep_top || err < top.back().err) {
                        Hit h{err, aid, bid, op, mul_c + 1};
                        auto ins = upper_bound(top.begin(), top.end(), err,
                                               [](u64 e, const Hit& x) { return e < x.err; });
                        top.insert(ins, h);
                        if ((int)top.size() > keep_top) top.pop_back();
                    }
                }
            }
        }
        for (const auto& h : top) {
            offer_state(p, h.err, h.cost, {MK_BILIN, h.op, h.e1, h.e2, tag});
        }
    }

    // Two-pointer scan on a single sorted array S for a * b ~ v
    void scan_bilinear_twoptr(int p, u64 v, const vector<pair<u64, int>>& S, uint8_t tag, int keep_top) {
        if (S.empty()) return;
        struct Hit { u64 err; int e1, e2; char op; int cost; };
        vector<Hit> top;
        top.reserve(keep_top + 1);
        int base_c = hist[p].cost;

        int lo = 0, hi = (int)S.size() - 1;
        while (lo <= hi) {
            u64 a = S[lo].first, b = S[hi].first;
            if (a < 2) { lo++; continue; }
            u128 prod128 = (u128)a * (u128)b;
            if (prod128 > (u128)d.limit) { hi--; continue; }
            u64 prod = (u64)prod128;
            int aid = S[lo].second, bid = S[hi].second;
            int mul_c = d.e[aid].cost + d.e[bid].cost + 1;

            if (base_c + mul_c <= budget + 2) {
                if (prod == v) {
                    add_cand(p, -1, {MK_TERM_PROD, '*', aid, bid, tag}, base_c + mul_c, tag);
                } else {
                    u64 err = (prod < v) ? (v - prod) : (prod - v);
                    char op = (prod < v) ? '+' : '-';
                    int eid = d.index.get(err);
                    if (eid >= 0) {
                        int tot = base_c + mul_c + 1 + d.e[eid].cost;
                        if (tot <= budget + 2) {
                            int sid = (int)hist.size();
                            hist.push_back({err, base_c + mul_c + 1, p, {MK_BILIN, op, aid, bid, tag}, 0.0});
                            add_cand(sid, eid, {}, tot, tag);
                        }
                    } else if (keep_top > 0 && base_c + mul_c + 2 <= budget + 2) {
                        if ((int)top.size() < keep_top || err < top.back().err) {
                            Hit h{err, aid, bid, op, mul_c + 1};
                            auto ins = upper_bound(top.begin(), top.end(), err,
                                                   [](u64 e, const Hit& x) { return e < x.err; });
                            top.insert(ins, h);
                            if ((int)top.size() > keep_top) top.pop_back();
                        }
                    }
                }
            }
            if (prod < v) lo++;
            else hi--;
        }
        for (const auto& h : top) {
            offer_state(p, h.err, h.cost, {MK_BILIN, h.op, h.e1, h.e2, tag});
        }
    }

    void expand(int p, int depth) {
        u64 v = hist[p].v;
        int rem_budget = (budget + 2) - hist[p].cost;

        // 1. Wide ResidueIndex congruence
        for (const auto& rt : d.res_tables) {
            u64 m = rt.modulus;
            if (m >= v) continue;
            u64 rem = v % m;
            auto from = [&](u64 r, char shape) {
                const auto* b = rt.find(r);
                if (!b) return;
                for (int c = 0; c < 3; c++) {
                    for (int aid : {b->lo[c], b->hi[c]}) {
                        if (aid < 0) continue;
                        u64 atom = d.e[aid].v;
                        u64 num = 0;
                        if (shape == '-') {
                            if (atom > d.limit - v) continue;
                            num = v + atom;
                        } else if (shape == '+') {
                            if (atom >= v) continue;
                            num = v - atom;
                        } else {
                            if (atom <= v) continue;
                            num = atom - v;
                        }
                        int ec = expr_cost(rt.mod_id) + expr_cost(aid);
                        offer_state(p, num / m, ec, {MK_CONG, shape, rt.mod_id, aid, 0});
                    }
                }
            };
            from(rem, '+');
            from(rem, 'r');
            from(rem ? (m - rem) : 0, '-');
        }

        // 2. Direct neighbors in S0, S1, S2
        for (int c = 0; c < 3; c++) {
            const auto& arr = d.sorted[c];
            auto it = lower_bound(arr.begin(), arr.end(), make_pair(v, -1));
            for (int k = -6; k <= 6; k++) {
                int pos = (int)(it - arr.begin()) + k;
                if (pos < 0 || pos >= (int)arr.size()) continue;
                auto [a, id] = arr[pos];
                if (a == v) continue;
                u64 diff = (v > a) ? (v - a) : (a - v);
                offer_state(p, diff, expr_cost(id), {MK_LIN, (v > a ? '+' : 'r'), id, -1, 0});
            }
        }

        // 3. Exact divisions & shifts across R0 U R1
        for (int i = 0; i < d.n1; i++) {
            u64 a = d.e[i].v;
            if (a <= 1) continue;
            if (a != v) {
                u64 diff = (v > a) ? (v - a) : (a - v);
                if (d.index.get(diff) >= 0) {
                    offer_state(p, diff, expr_cost(i), {MK_LIN, (v > a ? '+' : 'r'), i, -1, 0});
                }
                if ((diff & 7ULL) == 0) {
                    shifted(p, diff, i, (v > a ? '+' : 'r'));
                }
            }
            if (a <= d.limit - v) {
                u64 s = v + a;
                if (d.index.get(s) >= 0) {
                    offer_state(p, s, expr_cost(i), {MK_LIN, '-', i, -1, 0});
                }
                if ((s & 7ULL) == 0) {
                    shifted(p, s, i, '-');
                }
            }
            // Division step: v = err / a -> err = v * a
            if (d.e[i].cost == 0 && (u128)v * (u128)a <= (u128)d.limit) {
                if (d.index.get(v * a) >= 0) {
                    offer_state(p, v * a, expr_cost(i), {MK_LIN, '/', i, -1, 0});
                }
            }
            if (a < v) {
                u64 q = v / a, r = v % a;
                if (r == 0) {
                    offer_state(p, q, expr_cost(i), {MK_LIN, '*', i, -1, 0});
                } else {
                    int rid = d.index.get(r);
                    if (rid >= 0) {
                        offer_state(p, q, expr_cost(i) + expr_cost(rid), {MK_CONG, '+', i, rid, 0});
                    }
                    u64 mr = a - r;
                    if (mr <= d.limit - v) {
                        int rid2 = d.index.get(mr);
                        if (rid2 >= 0) {
                            offer_state(p, q + 1, expr_cost(i) + expr_cost(rid2), {MK_CONG, '-', i, rid2, 0});
                        }
                    }
                }
            }
            // Also keep konbu's R0 x (S0/S1/S2) approximate product neighbor fallback
            if (i < d.n0 && v / a > 64) {
                u64 q = v / a;
                for (int c = 0; c < 2; c++) {
                    const auto& arr = d.sorted[c];
                    auto it = lower_bound(arr.begin(), arr.end(), make_pair(q, -1));
                    for (int k = -1; k <= 0; k++) {
                        int pos = (int)(it - arr.begin()) + k;
                        if (pos < 0 || pos >= (int)arr.size()) continue;
                        u64 b = arr[pos].first;
                        if ((u128)a * (u128)b > (u128)d.limit) continue;
                        u64 mul = a * b;
                        int mid = d.index.get(mul);
                        if (mid >= 0 && mul != v) {
                            u64 diff = (v > mul) ? (v - mul) : (mul - v);
                            offer_state(p, diff, expr_cost(mid), {MK_LIN, (v > mul ? '+' : 'r'), mid, -1, 0});
                        }
                    }
                }
            }
        }

        // 4. TRUE BILINEAR DECOMPOSITIONS (B1..B4)
        // B1: R0 x R2 (cost of prod = 3)
        if (rem_budget >= 4 && !d.sorted[2].empty()) {
            scan_bilinear_bsearch(p, v, d.sorted[0], d.sorted[2], 1, 16);
        }
        // B2: R1 x R1 (cost of prod = 3)
        if (rem_budget >= 4 && !d.sorted[1].empty()) {
            scan_bilinear_twoptr(p, v, d.sorted[1], 2, 16);
        }
        // B3: R1 x R2 (cost of prod = 4, only at depth <= 1 when rem_budget >= 5)
        if (depth <= 1 && rem_budget >= 5 && !d.sorted[2].empty()) {
            scan_bilinear_bsearch(p, v, d.sorted[1], d.sorted[2], 3, (depth == 0 ? 24 : 8));
        }
        // B4: R2 x R2 two-pointer at depth 0 ONLY when rem_budget >= 6
        if (depth == 0 && rem_budget >= 6 && !d.sorted[2].empty()) {
            scan_bilinear_twoptr(p, v, d.sorted[2], 4, 16);
        }
    }

    void run(u64 target) {
        hist.clear();
        next_beam.clear();
        visited.clear();
        cands.clear();
        best_est = 1000000;

        hist.push_back({target, 0, -1, {}, 0.0});
        int tid0 = d.index.get(target);
        if (tid0 >= 0) {
            add_cand(0, tid0, {}, d.e[tid0].cost, 0);
            return;
        }
        vector<int> front{0};
        for (int depth = 0; depth < 14 && !front.empty(); depth++) {
            next_beam.clear();
            for (int p : front) {
                if (hist[p].cost < budget + 2) expand(p, depth);
            }
            front.clear();
            for (const auto& s : next_beam) {
                if (s.cost >= budget + 2) continue;
                visited[s.v] = s.cost;
                front.push_back((int)hist.size());
                hist.push_back(s);
            }
        }
    }
};

// -------------------- Exact Materializer against Existing Node Map --------------------
struct NewOp {
    u64 v;
    int op;
    u64 a, b;
};

static bool materialize_candidate(const Dictionary& d, const BilinSearch& bs, const BCandidate& cand,
                                  const unordered_map<u64, int>& existing, u64 limit,
                                  vector<NewOp>& out_ops) {
    out_ops.clear();
    unordered_set<u64> have;
    have.reserve(existing.size() * 2 + 64);
    for (const auto& kv : existing) have.insert(kv.first);

    auto emit_op = [&](int op, u64 a, u64 b) -> u64 {
        u64 v = apply_op(op, a, b, limit);
        if (v == 0) return 0;
        if (have.insert(v).second) {
            out_ops.push_back({v, op, a, b});
        }
        return v;
    };

    auto mat_expr = [&](auto& self, int id) -> u64 {
        const Expr& ex = d.e[id];
        if (have.count(ex.v)) return ex.v;
        if (ex.op < 0) return 0; // should have been in existing!
        u64 va = self(self, ex.a);
        u64 vb = self(self, ex.b);
        if (!va || !vb) return 0;
        return emit_op(ex.op, va, vb);
    };

    u64 cur_val = 0;
    int p = cand.end_state;
    if (cand.term_id >= 0) {
        cur_val = mat_expr(mat_expr, cand.term_id);
        if (!cur_val) return false;
    } else if (cand.term_link.kind == MK_TERM_PROD) {
        u64 v1 = mat_expr(mat_expr, cand.term_link.e1);
        u64 v2 = mat_expr(mat_expr, cand.term_link.e2);
        if (!v1 || !v2) return false;
        cur_val = emit_op(OP_MUL, v1, v2);
        if (!cur_val) return false;
    } else {
        return false;
    }

    while (p >= 0 && bs.hist[p].parent >= 0) {
        const BLink& l = bs.hist[p].link;
        if (l.kind == MK_LIN) {
            u64 a = mat_expr(mat_expr, l.e1);
            if (!a) return false;
            if (l.op == 'r') cur_val = emit_op(OP_SUB, a, cur_val);
            else cur_val = emit_op(char_to_op(l.op), cur_val, a);
        } else if (l.kind == MK_CONG) {
            u64 f = mat_expr(mat_expr, l.e1);
            u64 a = mat_expr(mat_expr, l.e2);
            if (!f || !a) return false;
            u64 pr = emit_op(OP_MUL, cur_val, f);
            if (!pr) return false;
            if (l.op == 'r') cur_val = emit_op(OP_SUB, a, pr);
            else cur_val = emit_op(char_to_op(l.op), pr, a);
        } else if (l.kind == MK_BILIN) {
            u64 v1 = mat_expr(mat_expr, l.e1);
            u64 v2 = mat_expr(mat_expr, l.e2);
            if (!v1 || !v2) return false;
            u64 pr = emit_op(OP_MUL, v1, v2);
            if (!pr) return false;
            cur_val = emit_op(char_to_op(l.op), pr, cur_val);
        }
        if (!cur_val) return false;
        p = bs.hist[p].parent;
    }
    return cur_val == bs.hist[0].v;
}

static bool solve_target_best(const Dictionary& d, u64 target, int width, int max_new_allowed,
                              const unordered_map<u64, int>& existing, u64 limit,
                              vector<NewOp>& best_ops, uint8_t& best_tag) {
    BilinSearch bs(d, width, max_new_allowed);
    bs.run(target);
    if (bs.cands.empty()) return false;

    sort(bs.cands.begin(), bs.cands.end(), [](const BCandidate& A, const BCandidate& B) {
        return A.est_cost < B.est_cost;
    });

    bool found = false;
    int best_sz = max_new_allowed + 1;
    vector<NewOp> ops;
    int checked = 0;
    for (const auto& c : bs.cands) {
        if (checked >= 48 && found) break;
        checked++;
        if (!materialize_candidate(d, bs, c, existing, limit, ops)) continue;
        if ((int)ops.size() < best_sz) {
            best_sz = (int)ops.size();
            best_ops = ops;
            // Collect move tag from cand or chain
            uint8_t tag = c.src_tag;
            int pp = c.end_state;
            while (tag == 0 && pp >= 0 && bs.hist[pp].parent >= 0) {
                if (bs.hist[pp].link.src_tag > tag) tag = bs.hist[pp].link.src_tag;
                pp = bs.hist[pp].parent;
            }
            best_tag = tag;
            found = true;
        }
    }
    return found && (int)best_ops.size() <= max_new_allowed;
}

// -------------------- LNS Engine --------------------
struct LnsStats {
    int dag_wins = 0, reg_wins = 0, reg_rejects = 0;
    int hits[5] = {0, 0, 0, 0, 0}; // 0:lin/cong, 1:B1, 2:B2, 3:B3, 4:B4
    int hub23_wins = 0;
};

static vector<u64> select_local_window_pool(const vector<Node>& nodes, const vector<uint8_t>& forbidden,
                                            int target_pos_hint, int k0, const vector<u64>& starts) {
    vector<u64> pool;
    unordered_set<u64> seen;
    auto push = [&](u64 v) {
        if (v > 0 && seen.insert(v).second) pool.push_back(v);
    };
    for (u64 s : starts) push(s);
    // Prioritize tiny universal constants if present in allowed nodes
    unordered_set<u64> allowed_set;
    for (int i = 0; i < (int)nodes.size(); i++) {
        if (!forbidden[i]) allowed_set.insert(nodes[i].v);
    }
    for (u64 c : {1ULL,2ULL,3ULL,4ULL,5ULL,6ULL,7ULL,8ULL,9ULL,10ULL,15ULL,16ULL,32ULL,64ULL,256ULL,4096ULL}) {
        if (allowed_set.count(c) && (int)pool.size() < k0) push(c);
    }
    // Live-like values near target_pos_hint + backward preceding nodes
    for (int i = min((int)nodes.size() - 1, target_pos_hint); i >= 0 && (int)pool.size() < k0; i--) {
        if (!forbidden[i]) push(nodes[i].v);
    }
    for (int i = 0; i < (int)nodes.size() && (int)pool.size() < k0; i++) {
        if (!forbidden[i]) push(nodes[i].v);
    }
    return pool;
}

static vector<u64> select_wide_pool(const vector<Node>& nodes, const vector<uint8_t>& forbidden,
                                    int k0, const vector<u64>& starts) {
    int n = (int)nodes.size();
    vector<int> outdeg(n, 0);
    for (int i = 0; i < n; i++) {
        if (!forbidden[i] && nodes[i].op >= 0) {
            outdeg[nodes[i].a]++;
            outdeg[nodes[i].b]++;
        }
    }
    vector<pair<int, int>> cands; // (score, idx)
    for (int i = 0; i < n; i++) {
        if (forbidden[i]) continue;
        int bl = 64 - __builtin_clzll(nodes[i].v);
        int sc = outdeg[i] * 10 + (bl <= 16 ? 15 : 0);
        cands.emplace_back(sc, i);
    }
    sort(cands.begin(), cands.end(), greater<>());

    vector<u64> pool;
    unordered_set<u64> seen;
    auto push = [&](u64 v) {
        if (v > 0 && seen.insert(v).second) pool.push_back(v);
    };
    for (u64 s : starts) push(s);
    // Bucket by bit length (at least 1-2 per 4-bit band) for wide bit spread
    int band_cnt[16] = {};
    for (auto [sc, idx] : cands) {
        if ((int)pool.size() >= k0) break;
        int b = (63 - __builtin_clzll(nodes[idx].v)) / 4;
        if (band_cnt[b] < max(2, k0 / 16)) {
            band_cnt[b]++;
            push(nodes[idx].v);
        }
    }
    for (auto [sc, idx] : cands) {
        if ((int)pool.size() >= k0) break;
        push(nodes[idx].v);
    }
    return pool;
}

static bool splice_and_schedule(const Puzzle& P, const vector<Node>& old_nodes,
                                const vector<uint8_t>& remove_mask, const vector<NewOp>& new_ops,
                                int old_prog_len, vector<Inst>& out_prog,
                                int& dag_wins, int& reg_wins, int& reg_rejects, u64 seed) {
    vector<Node> merged;
    unordered_map<u64, int> val_to_id;
    int n = (int)old_nodes.size();
    vector<int> old_to_new(n, -1);

    for (int i = 0; i < n; i++) {
        if (remove_mask[i]) continue;
        Node x = old_nodes[i];
        if (x.op >= 0) {
            x.a = old_to_new[x.a];
            x.b = old_to_new[x.b];
            if (x.a < 0 || x.b < 0) return false;
        }
        int id = (int)merged.size();
        old_to_new[i] = id;
        val_to_id[x.v] = id;
        merged.push_back(x);
    }
    for (const auto& op : new_ops) {
        if (val_to_id.count(op.v)) continue;
        auto ia = val_to_id.find(op.a);
        auto ib = val_to_id.find(op.b);
        if (ia == val_to_id.end() || ib == val_to_id.end()) return false;
        int id = (int)merged.size();
        val_to_id[op.v] = id;
        merged.push_back({op.v, op.op, ia->second, ib->second});
    }
    vector<Node> dced = dce_nodes(P, merged);
    int old_ns = count_nonstart(old_nodes);
    int new_ns = count_nonstart(dced);
    if (new_ns >= old_ns && new_ns >= old_prog_len) return false;
    if (new_ns < old_ns) dag_wins++;

    if (schedule_dag(P, dced, out_prog, 250, 60000, seed) && (int)out_prog.size() < old_prog_len) {
        reg_wins++;
        return true;
    } else {
        reg_rejects++;
        return false;
    }
}

static LnsStats run_lns_puzzle(Puzzle& P, double time_budget, int beam_width, int max_r2, u64 seed) {
    LnsStats st;
    double t_start = now_sec();
    double deadline = t_start + time_budget;

    if (P.targets.size() > 64) return st; // safety for 64-bit reach mask

    Dictionary dict(P.limit, 21, max_r2);
    u64 cur_seed = seed;

    while (now_sec() < deadline) {
        bool improved = false;
        vector<Node> nodes = prog_to_nodes(P, P.prog);
        int n = (int)nodes.size();
        unordered_map<u64, int> t_to_idx;
        for (size_t ti = 0; ti < P.targets.size(); ti++) t_to_idx[P.targets[ti]] = (int)ti;

        vector<uint64_t> reach(n, 0);
        for (int i = 0; i < n; i++) {
            auto it = t_to_idx.find(nodes[i].v);
            if (it != t_to_idx.end()) reach[i] |= (1ULL << it->second);
        }
        for (int i = n - 1; i >= 0; i--) {
            if (nodes[i].op >= 0) {
                reach[nodes[i].a] |= reach[i];
                reach[nodes[i].b] |= reach[i];
            }
        }

        // Build children adjacency for strict descendant computation
        vector<vector<int>> children(n);
        for (int i = 0; i < n; i++) {
            if (nodes[i].op >= 0) {
                children[nodes[i].a].push_back(i);
                if (nodes[i].b != nodes[i].a) children[nodes[i].b].push_back(i);
            }
        }

        // ---------------- Pass 1: Single-Target Exclusive Cones (>= 3) ----------------
        struct ConeTask { int c_len, ti, t_nid; uint64_t mask; };
        vector<ConeTask> single_tasks;
        for (size_t ti = 0; ti < P.targets.size(); ti++) {
            uint64_t m = 1ULL << ti;
            int cnt = 0, t_nid = -1;
            for (int i = 0; i < n; i++) {
                if (nodes[i].op >= 0 && reach[i] == m) cnt++;
                if (nodes[i].v == P.targets[ti]) t_nid = i;
            }
            if (t_nid >= 0 && nodes[t_nid].op >= 0 && cnt >= 3) {
                single_tasks.push_back({cnt, (int)ti, t_nid, m});
            }
        }
        sort(single_tasks.begin(), single_tasks.end(), [](const ConeTask& A, const ConeTask& B) {
            return A.c_len > B.c_len;
        });

        for (const auto& task : single_tasks) {
            if (now_sec() >= deadline) break;
            vector<uint8_t> remove_mask(n, 0), forbidden(n, 0);
            for (int i = 0; i < n; i++) {
                if (nodes[i].op >= 0 && reach[i] == task.mask) {
                    remove_mask[i] = 1;
                    forbidden[i] = 1;
                }
            }
            // Also forbid strict descendants of task.t_nid (in case target feeds other targets)
            vector<int> q{task.t_nid};
            while (!q.empty()) {
                int u = q.back();
                q.pop_back();
                for (int w : children[u]) {
                    if (!forbidden[w]) {
                        forbidden[w] = 1;
                        q.push_back(w);
                    }
                }
            }

            unordered_map<u64, int> existing;
            for (int i = 0; i < n; i++) {
                if (!forbidden[i]) existing[nodes[i].v] = i;
            }

            // Try 2 leaf pools: Local-Window (K0=56) then Wide (K0=84)
            vector<vector<u64>> pools;
            pools.push_back(select_local_window_pool(nodes, forbidden, task.t_nid, 56, P.starts));
            if (task.c_len >= 4) {
                pools.push_back(select_wide_pool(nodes, forbidden, 84, P.starts));
            }

            for (const auto& pool : pools) {
                if (now_sec() >= deadline) break;
                dict.build(pool, true);
                vector<NewOp> ops;
                uint8_t tag = 0;
                if (solve_target_best(dict, P.targets[task.ti], beam_width, task.c_len - 1,
                                      existing, P.limit, ops, tag)) {
                    vector<Inst> new_prog;
                    if (splice_and_schedule(P, nodes, remove_mask, ops, (int)P.prog.size(), new_prog,
                                            st.dag_wins, st.reg_wins, st.reg_rejects, cur_seed++)) {
                        P.prog = std::move(new_prog);
                        if (tag < 5) st.hits[tag]++;
                        improved = true;
                        break;
                    }
                }
            }
            if (improved) break;
        }
        if (improved) continue;

        // ---------------- Pass 2: Shared-Hub 2..3 Target Cluster Cones (c >= 7) ----------------
        struct HubTask { double ratio; int c_len; uint64_t mask; vector<int> tis; };
        vector<HubTask> hub_tasks;
        unordered_set<uint64_t> seen_masks;
        for (int i = 0; i < n; i++) {
            if (nodes[i].op < 0) continue;
            uint64_t m = reach[i];
            int k = __builtin_popcountll(m);
            if (k < 2 || k > 3 || !seen_masks.insert(m).second) continue;

            // Removable cone D = non-start nodes with reach[u] != 0 and (reach[u] & ~m) == 0
            int cnt = 0;
            vector<int> tis;
            for (int u = 0; u < n; u++) {
                if (nodes[u].op >= 0 && reach[u] != 0 && (reach[u] & ~m) == 0) cnt++;
            }
            for (size_t ti = 0; ti < P.targets.size(); ti++) {
                if ((m >> ti) & 1ULL) {
                    // Check target node itself is inside D
                    for (int u = 0; u < n; u++) {
                        if (nodes[u].v == P.targets[ti] && nodes[u].op >= 0 && (reach[u] & ~m) == 0) {
                            tis.push_back((int)ti);
                            break;
                        }
                    }
                }
            }
            if ((int)tis.size() >= 2 && cnt >= 7) {
                hub_tasks.push_back({(double)cnt / tis.size(), cnt, m, std::move(tis)});
            }
        }
        sort(hub_tasks.begin(), hub_tasks.end(), [](const HubTask& A, const HubTask& B) {
            return A.ratio > B.ratio;
        });
        if ((int)hub_tasks.size() > 24) hub_tasks.resize(24);

        for (const auto& ht : hub_tasks) {
            if (now_sec() >= deadline) break;
            vector<uint8_t> remove_mask(n, 0), forbidden(n, 0);
            for (int u = 0; u < n; u++) {
                if (nodes[u].op >= 0 && reach[u] != 0 && (reach[u] & ~ht.mask) == 0) {
                    remove_mask[u] = 1;
                    forbidden[u] = 1;
                }
            }
            // Try 2 target rebuild orders: ascending value, descending value
            for (int ord_type = 0; ord_type < 2; ord_type++) {
                if (now_sec() >= deadline) break;
                vector<int> order = ht.tis;
                sort(order.begin(), order.end(), [&](int a, int b) {
                    return ord_type == 0 ? (P.targets[a] < P.targets[b]) : (P.targets[a] > P.targets[b]);
                });

                unordered_map<u64, int> cur_existing;
                for (int u = 0; u < n; u++) {
                    if (!forbidden[u]) cur_existing[nodes[u].v] = u;
                }
                vector<u64> pool = select_wide_pool(nodes, forbidden, 76, P.starts);
                vector<NewOp> total_ops;
                int rem_allowed = ht.c_len - 1;
                bool ok_all = true;
                uint8_t best_t_tag = 0;

                for (size_t idx = 0; idx < order.size(); idx++) {
                    int ti = order[idx];
                    u64 tval = P.targets[ti];
                    if (cur_existing.count(tval)) continue;
                    dict.build(pool, true);
                    vector<NewOp> ops;
                    uint8_t tag = 0;
                    int t_budget = rem_allowed - (int)(order.size() - 1 - idx); // leave at least 1 for later targets
                    if (t_budget < 1) t_budget = rem_allowed;
                    if (!solve_target_best(dict, tval, beam_width, min(rem_allowed, t_budget + 1),
                                          cur_existing, P.limit, ops, tag)) {
                        ok_all = false;
                        break;
                    }
                    if (tag > best_t_tag) best_t_tag = tag;
                    for (const auto& op : ops) {
                        if (!cur_existing.count(op.v)) {
                            cur_existing[op.v] = 1;
                            total_ops.push_back(op);
                            if ((int)pool.size() < 92) pool.push_back(op.v);
                        }
                    }
                    rem_allowed = (ht.c_len - 1) - (int)total_ops.size();
                    if (rem_allowed < 0) { ok_all = false; break; }
                }

                if (ok_all && (int)total_ops.size() < ht.c_len) {
                    vector<Inst> new_prog;
                    if (splice_and_schedule(P, nodes, remove_mask, total_ops, (int)P.prog.size(), new_prog,
                                            st.dag_wins, st.reg_wins, st.reg_rejects, cur_seed++)) {
                        P.prog = std::move(new_prog);
                        if (best_t_tag < 5) st.hits[best_t_tag]++;
                        st.hub23_wins++;
                        improved = true;
                        break;
                    }
                }
            }
            if (improved) break;
        }
        if (!improved) break; // Saturated under current LNS neighborhood
    }
    return st;
}

// -------------------- Fresh Constructive Solver (--mode fresh) --------------------
static bool run_fresh_puzzle(Puzzle& P, int beam_width, int max_r2, int order_mode, int k0_budget, u64 seed) {
    vector<Node> nodes;
    unordered_map<u64, int> existing;
    vector<u64> palette;

    auto add_node = [&](int op, u64 va, u64 vb) -> u64 {
        u64 v = apply_op(op, va, vb, P.limit);
        if (v == 0) return 0;
        if (!existing.count(v)) {
            int pa = existing.at(va), pb = existing.at(vb);
            int id = (int)nodes.size();
            existing[v] = id;
            nodes.push_back({v, op, pa, pb});
        }
        return v;
    };
    auto make_binary = [&](auto& self, u64 v) -> u64 {
        if (existing.count(v)) return v;
        u64 h = self(self, v / 2);
        u64 tw = add_node(OP_ADD, h, h);
        return (v & 1ULL) ? add_node(OP_ADD, tw, 1) : tw;
    };

    for (u64 s : P.starts) {
        if (!existing.count(s)) {
            existing[s] = (int)nodes.size();
            nodes.push_back({s, OP_NONE, -1, -1});
        }
    }
    if (!existing.count(1) && !P.starts.empty()) {
        add_node(OP_DIV, P.starts[0], P.starts[0]);
    }
    palette.push_back(1);
    for (int k : {1, 2, 3, 4, 6, 8, 12, 16}) {
        u64 p = 1ULL << k;
        if (p <= P.limit) {
            // build power compactly
            function<u64(int)> build_pow = [&](int e) -> u64 {
                u64 val = 1ULL << e;
                if (existing.count(val)) return val;
                if (e == 1) return add_node(OP_ADD, 1, 1);
                u64 l = build_pow(e / 2);
                u64 r = build_pow(e - e / 2);
                return add_node(OP_MUL, l, r);
            };
            build_pow(k);
            palette.push_back(p);
        }
    }
    for (u64 odd : {3ULL, 5ULL, 7ULL, 9ULL, 15ULL}) {
        if (odd <= P.limit && !existing.count(odd)) {
            if (odd == 3) add_node(OP_ADD, 2, 1);
            else if (odd == 5) add_node(OP_ADD, 4, 1);
            else if (odd == 7) add_node(OP_SUB, 8, 1);
            else if (odd == 9) add_node(OP_ADD, 8, 1);
            else if (odd == 15) add_node(OP_SUB, 16, 1);
        }
        if (odd <= P.limit) palette.push_back(odd);
    }

    vector<u64> order = P.targets;
    if (order_mode == 1) sort(order.begin(), order.end());
    else if (order_mode == 2) sort(order.rbegin(), order.rend());
    else if (order_mode == 3 && order.size() > 1) {
        // Greedy proximity chain (like konbu TARGET_ORDER=2)
        vector<u64> rem = order;
        sort(rem.begin(), rem.end());
        order = {rem.front()};
        rem.erase(rem.begin());
        while (!rem.empty()) {
            auto score_fn = [&](u64 x) {
                double c = log2((double)x) + 1.0;
                for (u64 d : order) {
                    u64 diff = x > d ? x - d : d - x;
                    u64 g = std::gcd(x, d);
                    double lin = 1.0 + log2((double)max<u64>(1, diff));
                    double prd = 2.0 + log2((double)(x / g)) + log2((double)(d / g));
                    c = min(c, min(lin, prd));
                }
                return c;
            };
            auto it = min_element(rem.begin(), rem.end(), [&](u64 a, u64 b) {
                return score_fn(a) < score_fn(b);
            });
            order.push_back(*it);
            rem.erase(it);
        }
    }

    Dictionary dict(P.limit, 21, max_r2);
    vector<u64> done_targets;

    for (u64 t : order) {
        if (existing.count(t)) { done_targets.push_back(t); continue; }
        vector<u64> leaves;
        unordered_set<u64> seen;
        auto push = [&](u64 v) {
            if ((int)leaves.size() < k0_budget && seen.insert(v).second) leaves.push_back(v);
        };
        for (u64 v : P.starts) push(v);
        for (u64 v : palette) push(v);
        for (int i = (int)done_targets.size() - 1; i >= 0 && (int)leaves.size() < k0_budget - 12; i--) {
            push(done_targets[i]);
        }
        for (int i = (int)nodes.size() - 1; i >= 0 && (int)leaves.size() < k0_budget; i--) {
            push(nodes[i].v);
        }

        dict.build(leaves, true);
        vector<NewOp> ops;
        uint8_t tag = 0;
        if (solve_target_best(dict, t, beam_width, 16, existing, P.limit, ops, tag)) {
            for (const auto& op : ops) add_node(op.op, op.a, op.b);
        }
        if (!existing.count(t)) {
            make_binary(make_binary, t);
        }
        done_targets.push_back(t);
    }

    vector<Inst> prog;
    if (schedule_dag(P, nodes, prog, 250, 80000, seed)) {
        P.prog = std::move(prog);
        return true;
    }
    return false;
}

static string prog_to_json(const vector<Inst>& prog) {
    ostringstream oss;
    oss << '[';
    for (size_t i = 0; i < prog.size(); i++) {
        if (i) oss << ',';
        oss << "[\"" << op_to_char(prog[i].op) << "\"," << prog[i].a << ',' << prog[i].b << ',' << prog[i].d << ']';
    }
    oss << ']';
    return oss.str();
}

int main(int argc, char** argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    string mode = "lns";
    double secs = 15.0;
    int width = 8;
    int max_r2 = 500000;
    int order_mode = 3;
    int k0 = 56;
    u64 seed = 12345;
    bool verify_only = false;

    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--time" && i + 1 < argc) secs = stod(argv[++i]);
        else if (a == "--width" && i + 1 < argc) width = stoi(argv[++i]);
        else if (a == "--max-r2" && i + 1 < argc) max_r2 = stoi(argv[++i]);
        else if (a == "--order" && i + 1 < argc) order_mode = stoi(argv[++i]);
        else if (a == "--k0" && i + 1 < argc) k0 = stoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = stoull(argv[++i]);
        else if (a == "--verify-only") verify_only = true;
    }

    string tag;
    while (cin >> tag) {
        if (tag != "P") continue;
        Puzzle P;
        int ns = 0, nt = 0, ng = 0;
        cin >> P.id >> P.limit >> P.nreg >> ns;
        P.starts.resize(ns);
        for (int i = 0; i < ns; i++) cin >> P.starts[i];
        cin >> nt;
        P.targets.resize(nt);
        for (int i = 0; i < nt; i++) cin >> P.targets[i];
        cin >> tag >> ng; // G <ng>
        P.prog.resize(ng);
        for (int i = 0; i < ng; i++) {
            string ops;
            cin >> ops >> P.prog[i].a >> P.prog[i].b >> P.prog[i].d;
            P.prog[i].op = char_to_op(ops[0]);
        }

        if (verify_only) {
            string err;
            bool ok = verify_program(P, P.prog, &err);
            auto nd = prog_to_nodes(P, P.prog);
            cout << "VERIFY " << P.id << " ok=" << (ok ? 1 : 0) << " len=" << P.prog.size()
                 << " nodes=" << count_nonstart(nd) << " err=" << (ok ? "none" : err) << "\n" << flush;
            continue;
        }

        double t0 = now_sec();
        int old_len = (int)P.prog.size();
        if (mode == "fresh") {
            bool ok = run_fresh_puzzle(P, width, max_r2, order_mode, k0, seed++);
            double dt = now_sec() - t0;
            int new_len = ok ? (int)P.prog.size() : -1;
            cout << "RES " << P.id << " " << old_len << " " << new_len << " 0 " << (ok ? 1 : 0)
                 << " 0 0 0 0 0 0 0 " << dt << "\n";
            if (ok) cout << "PROG " << P.id << " " << new_len << " " << prog_to_json(P.prog) << "\n";
            cout << flush;
        } else {
            LnsStats st = run_lns_puzzle(P, secs, width, max_r2, seed++);
            double dt = now_sec() - t0;
            int new_len = (int)P.prog.size();
            cout << "RES " << P.id << " " << old_len << " " << new_len << " "
                 << st.dag_wins << " " << st.reg_wins << " " << st.reg_rejects << " "
                 << st.hits[0] << " " << st.hits[1] << " " << st.hits[2] << " "
                 << st.hits[3] << " " << st.hits[4] << " " << st.hub23_wins << " " << dt << "\n";
            if (new_len < old_len) {
                cout << "PROG " << P.id << " " << new_len << " " << prog_to_json(P.prog) << "\n";
            }
            cout << flush;
        }
    }
    return 0;
}
