// bilin_wide.cpp — Model 33 v2: Single-Build 4M R2 forb_mask LNS, Incremental-R2
// Suffix Ruin-and-Recreate, and Wide Fresh Bilinear Solver + Belady Remat Fallback.
//
// Compile: /home/agy2/venv/bin/python-zig c++ -O3 -std=c++17 -Wall -Wextra -o Other/bin/bilin_wide Model/model33/bilin_wide.cpp

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <functional>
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
        case OP_ADD: return (a <= limit - b) ? (a + b) : 0;
        case OP_SUB: return (a > b && a - b <= limit) ? (a - b) : 0;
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

struct Inst { int op, a, b, d; };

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
        if ((int)i >= P.nreg) { if (err) *err = "too many starts"; return false; }
        regs[i] = P.starts[i];
        def[i] = 1;
        need.erase(P.starts[i]);
    }
    for (size_t k = 0; k < prog.size(); k++) {
        const auto& ins = prog[k];
        if (ins.op < 0 || ins.op > 3 || ins.a < 0 || ins.a >= P.nreg ||
            ins.b < 0 || ins.b >= P.nreg || ins.d < 0 || ins.d >= P.nreg) {
            if (err) *err = "invalid index at " + to_string(k);
            return false;
        }
        if (!def[ins.a] || !def[ins.b]) {
            if (err) *err = "undef reg at " + to_string(k);
            return false;
        }
        u64 v = apply_op(ins.op, regs[ins.a], regs[ins.b], P.limit);
        if (v == 0) {
            if (err) *err = "illegal op at " + to_string(k);
            return false;
        }
        regs[ins.d] = v;
        def[ins.d] = 1;
        need.erase(v);
    }
    if (!need.empty()) {
        if (err) *err = "missing targets " + to_string(need.size());
        return false;
    }
    return true;
}

// -------------------- DAG Conversion, DCE, Schedule + Belady Remat --------------------
static vector<Node> dce_nodes(const Puzzle& P, const vector<Node>& raw) {
    int n = (int)raw.size();
    unordered_set<u64> tset(P.targets.begin(), P.targets.end());
    vector<uint8_t> keep(n, 0);
    vector<int> st;
    for (int i = 0; i < n; i++) if (tset.count(raw[i].v)) st.push_back(i);
    while (!st.empty()) {
        int u = st.back(); st.pop_back();
        if (keep[u]) continue;
        keep[u] = 1;
        if (raw[u].op >= 0) { st.push_back(raw[u].a); st.push_back(raw[u].b); }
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
        } else reg[i] = it->second;
    }
    for (const auto& ins : prog) {
        int pa = reg[ins.a], pb = reg[ins.b];
        u64 v = apply_op(ins.op, nodes[pa].v, nodes[pb].v, P.limit);
        auto it = idx.find(v);
        if (it != idx.end()) { reg[ins.d] = it->second; continue; }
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

static bool emit_nodes_in_order(const Puzzle& P, const vector<Node>& nodes, vector<Inst>& prog) {
    int n = (int)nodes.size();
    prog.clear();
    vector<int> last(n, -1);
    for (int k = 0; k < n; k++) {
        if (nodes[k].op >= 0) { last[nodes[k].a] = k; last[nodes[k].b] = k; }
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
        for (int r = 0; r < P.nreg; r++) if (!busy[r]) { d = r; break; }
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
        if (x.op >= 0) { x.a = pos[x.a]; x.b = pos[x.b]; }
        out[i] = x;
    }
    return out;
}

static bool greedy_list_schedule(const Puzzle& P, const vector<Node>& nodes, vector<Inst>& prog) {
    int n = (int)nodes.size();
    vector<vector<int>> users(n);
    vector<int> indeg(n, 0), rem(n, 0);
    for (int k = 0; k < n; k++) if (nodes[k].op >= 0) {
        users[nodes[k].a].push_back(k);
        if (nodes[k].b != nodes[k].a) users[nodes[k].b].push_back(k);
        indeg[k] = (nodes[k].a == nodes[k].b) ? 1 : 2;
    }
    for (int k = 0; k < n; k++) rem[k] = (int)users[k].size();
    vector<int> order, ready;
    order.reserve(n);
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
                                     int trials, u64 seed, vector<Node>* best_ov = nullptr) {
    int n = (int)nodes.size();
    vector<vector<int>> users(n);
    vector<int> indeg0(n, 0);
    for (int k = 0; k < n; k++) if (nodes[k].op >= 0) {
        users[nodes[k].a].push_back(k);
        if (nodes[k].b != nodes[k].a) users[nodes[k].b].push_back(k);
        indeg0[k] = (nodes[k].a == nodes[k].b) ? 1 : 2;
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
        for (int k = 0; k < n; k++) if (nodes[k].op < 0) { order.push_back(k); if (rem[k] > 0) live++; }
        peak = live;
        for (int k = 0; k < n; k++) if (nodes[k].op < 0) {
            for (int u : users[k]) if (--indeg[u] == 0) ready.push_back(u);
        }
        double noise = 0.05 + 3.5 * t / max(1, trials - 1);
        while (!ready.empty()) {
            int bi = -1; double bs = -1e18;
            for (int idx = 0; idx < (int)ready.size(); idx++) {
                int u = ready[idx];
                const Node& x = nodes[u];
                int fr = (rem[x.a] == 1) + (x.b != x.a && rem[x.b] == 1);
                int post = live - fr + 1;
                double pen = (post > P.nreg) ? -1000.0 * (post - P.nreg) : 0.0;
                int stays = (rem[u] > 0) ? 1 : 0;
                double look = 0.0;
                for (int w : users[u]) if (indeg[w] == 1) {
                    const Node& y = nodes[w];
                    int o = (y.a == u) ? y.b : y.a;
                    look += 0.5 + ((rem[o] == 1 && o != u) ? 1.0 : 0.0) + (rem[u] == 1 ? 1.0 : 0.0);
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
            int peak_step = live - fr + 1;
            if (peak_step > peak) peak = peak_step;
            live = live - fr + (rem[u] > 0 ? 1 : 0);
            for (int w : users[u]) if (--indeg[w] == 0) ready.push_back(w);
        }
        if ((int)order.size() != n) continue;
        if (peak < best_peak) { best_peak = peak; best_order = order; }
        if (peak <= P.nreg && emit_nodes_in_order(P, reorder_nodes(nodes, order), prog)) return true;
    }
    if (best_ov && !best_order.empty()) *best_ov = reorder_nodes(nodes, best_order);
    return false;
}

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
        for (int s : starts_vec) if (startLast[s] >= 0) { live++; endC[startLast[s]]++; }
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

    int cur = eval_overflow(), minOv = cur;
    vector<int> best_seq = seq;
    if (cur == 0) {
        vector<int> ord = starts_vec; ord.insert(ord.end(), seq.begin(), seq.end());
        if (emit_nodes_in_order(P, reorder_nodes(base_nodes, ord), prog)) return true;
    }

    mt19937_64 R(seed);
    vector<int> hot;
    for (int it = 0; it < iters; it++) {
        double T = 1.5 * (1.0 - (double)it / iters) + 0.05;
        if ((it & 31) == 0) { hot.clear(); for (int k = 0; k < m; k++) if (liveAt[k] > P.nreg) hot.push_back(k); }
        int i = (int)(R() % m);
        if (!hot.empty() && (R() % 10) < 7) {
            int hk = hot[R() % hot.size()];
            i = (R() % 2 == 0) ? max(0, hk - (int)(R() % 20)) : hk;
        }
        int x = seq[i];
        int lo = max(idxOf[base_nodes[x].a], idxOf[base_nodes[x].b]) + 1, hi = m - 1;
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
                vector<int> ord = starts_vec; ord.insert(ord.end(), seq.begin(), seq.end());
                if (emit_nodes_in_order(P, reorder_nodes(base_nodes, ord), prog)) return true;
            }
        } else {
            if (i < j) rotate(seq.begin() + i, seq.begin() + j, seq.begin() + j + 1);
            else rotate(seq.begin() + j, seq.begin() + j + 1, seq.begin() + i + 1);
        }
    }
    if (out_best_nodes) {
        vector<int> ord = starts_vec; ord.insert(ord.end(), best_seq.begin(), best_seq.end());
        *out_best_nodes = reorder_nodes(base_nodes, ord);
    }
    return false;
}

// Belady farthest-next-use spill + on-demand rematerialization compiler with Sethi-Ullman order & cost-weighted eviction
static bool belady_remat_compile(const Puzzle& P, const vector<Node>& dced, vector<Inst>& out_prog) {
    int n = (int)dced.size();
    vector<int> seq;
    seq.reserve(n);
    for (int i = 0; i < n; i++) if (dced[i].op >= 0) seq.push_back(i);
    int m = (int)seq.size();
    if (m == 0) { out_prog.clear(); return verify_program(P, out_prog); }

    vector<int> height(n, 0), subcost(n, 0);
    for (int i = 0; i < n; i++) {
        if (dced[i].op >= 0) {
            int ha = height[dced[i].a], hb = height[dced[i].b];
            height[i] = 1 + max(ha, hb);
            subcost[i] = min(16, 1 + subcost[dced[i].a] + subcost[dced[i].b]);
        }
    }

    vector<vector<int>> uses(n); // node id -> list of step indices in [0..m-1], stored DESCENDING
    for (int step = m - 1; step >= 0; step--) {
        int u = seq[step];
        uses[dced[u].a].push_back(step);
        if (dced[u].b != dced[u].a) uses[dced[u].b].push_back(step);
    }

    vector<int> bank(P.nreg, -1);
    for (size_t i = 0; i < P.starts.size(); i++) {
        for (int k = 0; k < n; k++) {
            if (dced[k].op < 0 && dced[k].v == P.starts[i]) {
                bank[i] = k;
                break;
            }
        }
    }

    out_prog.clear();
    out_prog.reserve(m + 64);

    auto find_in_bank = [&](int nid) -> int {
        for (int r = 0; r < P.nreg; r++) if (bank[r] == nid) return r;
        return -1;
    };

    bool aborted = false;
    auto emit_node = [&](auto& self, int nid, uint64_t locked, int depth) -> int {
        if (aborted || depth > 512 || (int)out_prog.size() >= 4090) { aborted = true; return -1; }
        int r = find_in_bank(nid);
        if (r >= 0) return r;
        const Node& nd = dced[nid];
        if (nd.op < 0) { aborted = true; return -1; }

        int ra = find_in_bank(nd.a), rb = find_in_bank(nd.b);
        if (ra >= 0 && rb >= 0) {
            // both already in registers
        } else if (ra >= 0) {
            rb = self(self, nd.b, locked | (1ULL << ra), depth + 1);
            if (aborted) return -1;
            ra = find_in_bank(nd.a);
            if (ra < 0) { aborted = true; return -1; }
        } else if (rb >= 0) {
            ra = self(self, nd.a, locked | (1ULL << rb), depth + 1);
            if (aborted) return -1;
            rb = find_in_bank(nd.b);
            if (rb < 0) { aborted = true; return -1; }
        } else if (nd.a == nd.b) {
            ra = self(self, nd.a, locked, depth + 1);
            if (aborted) return -1;
            rb = ra;
        } else if (height[nd.a] >= height[nd.b]) {
            ra = self(self, nd.a, locked, depth + 1);
            if (aborted) return -1;
            rb = self(self, nd.b, locked | (1ULL << ra), depth + 1);
            if (aborted) return -1;
        } else {
            rb = self(self, nd.b, locked, depth + 1);
            if (aborted) return -1;
            ra = self(self, nd.a, locked | (1ULL << rb), depth + 1);
            if (aborted) return -1;
        }

        int rd = -1;
        for (int k = 0; k < P.nreg; k++) {
            if ((locked >> k) & 1ULL) continue;
            int old = bank[k];
            if (old < 0 || uses[old].empty()) { rd = k; break; }
        }
        if (rd < 0) {
            int best_score = numeric_limits<int>::min();
            for (int k = 0; k < P.nreg; k++) {
                if ((locked >> k) & 1ULL) continue;
                int old = bank[k];
                if (dced[old].op < 0) continue; // live start cannot be rematerialized
                int nu = uses[old].back();
                int sc = nu - 30 * min(subcost[old], 8);
                if (sc > best_score) { best_score = sc; rd = k; }
            }
        }
        if (rd < 0) { aborted = true; return -1; }
        bank[rd] = nid;
        out_prog.push_back({nd.op, ra, rb, rd});
        return rd;
    };

    for (int step = 0; step < m && !aborted; step++) {
        int u = seq[step];
        uses[dced[u].a].pop_back();
        if (dced[u].b != dced[u].a) uses[dced[u].b].pop_back();
        emit_node(emit_node, u, 0ULL, 0);
    }
    return !aborted && verify_program(P, out_prog);
}

static bool schedule_dag_with_remat(const Puzzle& P, const vector<Node>& raw_nodes, vector<Inst>& best_prog,
                                    int list_trials = 200, int sa_iters = 60000, u64 seed = 12345,
                                    bool* used_remat = nullptr, int* out_dag_nodes = nullptr) {
    vector<Node> dced = dce_nodes(P, raw_nodes);
    if (out_dag_nodes) *out_dag_nodes = count_nonstart(dced);
    if (used_remat) *used_remat = false;
    if (emit_nodes_in_order(P, dced, best_prog)) return true;
    if (greedy_list_schedule(P, dced, best_prog)) return true;
    vector<Node> best_ov;
    if (randomized_list_schedule(P, dced, best_prog, list_trials, seed, &best_ov)) return true;
    if (!best_ov.empty() && sa_iters > 0) {
        if (sa_order_schedule(P, best_ov, best_prog, sa_iters, seed ^ 0x9e3779b97f4a7c15ULL, &best_ov)) return true;
    }
    // Fallback to Belady farthest-next-use rematerialization on both dced and best_ov
    vector<Inst> p1, p2;
    bool ok1 = belady_remat_compile(P, dced, p1);
    bool ok2 = !best_ov.empty() && belady_remat_compile(P, best_ov, p2);
    if (ok1 || ok2) {
        if (used_remat) *used_remat = true;
        if (ok1 && (!ok2 || p1.size() <= p2.size())) best_prog = std::move(p1);
        else best_prog = std::move(p2);
        return true;
    }
    return false;
}

// -------------------- Wide Compact Dictionary (up to 4M-8M R2 + forb_mask) --------------------
struct WideExpr {
    u64 v;
    u64 forb; // bit i = 1 means depends on forbidden nodes for target i
    int32_t a, b;
    uint8_t op;   // 0..3 or 255 = NONE
    uint8_t cost; // 0, 1, 2
};

struct WideFlatIndex {
    vector<u64> keys;
    vector<int32_t> ids;
    vector<uint32_t> used;
    vector<uint64_t> bloom; // 4MB (1 << 25 bits = 2^19 u64s)
    size_t mask = 0;

    explicit WideFlatIndex(int bits = 23) {
        size_t cap = size_t(1) << bits;
        keys.assign(cap, 0);
        ids.assign(cap, -1);
        mask = cap - 1;
        bloom.assign(1u << 19, 0);
    }
    inline void bloom_set(u64 v) {
        u64 h = mix64(v);
        bloom[(h >> 6) & ((1u << 19) - 1)] |= (1ULL << (h & 63));
    }
    inline bool bloom_may_have(u64 v) const {
        u64 h = mix64(v);
        return (bloom[(h >> 6) & ((1u << 19) - 1)] >> (h & 63)) & 1ULL;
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
    // Overwrite or insert R0 leaf so existing R1/R2 values can promote to cost 0
    inline void upsert_r0(u64 v, int id) {
        size_t i = find_slot(v);
        if (!keys[i]) {
            if (used.size() * 8 > keys.size() * 6) return;
            keys[i] = v;
            used.push_back((uint32_t)i);
            bloom_set(v);
        }
        ids[i] = id;
    }
    void clear() {
        if (used.size() > keys.size() / 4) fill(keys.begin(), keys.end(), 0);
        else for (uint32_t i : used) keys[i] = 0;
        used.clear();
        fill(bloom.begin(), bloom.end(), 0);
    }
};

struct WideModTable {
    u64 modulus = 0;
    u64 mod_forb = 0;
    int mod_id = -1;
    struct Bucket {
        u64 rem = numeric_limits<u64>::max();
        int lo[3] = {-1, -1, -1};
        int hi[3] = {-1, -1, -1};
    };
    vector<Bucket> tbl;
    size_t mask = 0;

    void build(int id, u64 m, u64 m_forb, const vector<WideExpr>& exprs, int upto_n, int max_cost_incl, bool only_zero_forb) {
        modulus = m;
        mod_forb = m_forb;
        mod_id = id;
        size_t cap = 16;
        while (cap < (size_t)upto_n * 2 + 16 && cap < (size_t)65536) cap <<= 1;
        if (m < cap && (m * 2) <= 65536) { cap = 16; while (cap < m * 2) cap <<= 1; }
        tbl.assign(cap, Bucket{});
        mask = cap - 1;
        size_t fill_cnt = 0;
        for (int i = 0; i < upto_n; i++) {
            const auto& ex = exprs[i];
            if (ex.cost > max_cost_incl) continue;
            if (only_zero_forb && ex.forb != 0) continue;
            u64 v = ex.v;
            u64 r = v % m;
            size_t slot = mix64(r) & mask;
            while (tbl[slot].rem != numeric_limits<u64>::max() && tbl[slot].rem != r) slot = (slot + 1) & mask;
            if (tbl[slot].rem == numeric_limits<u64>::max()) {
                if (fill_cnt * 4 >= cap * 3) continue;
                tbl[slot].rem = r;
                fill_cnt++;
            }
            Bucket& b = tbl[slot];
            int c = ex.cost;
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

struct WideDict {
    u64 limit;
    int max_r2;
    int max_r0;
    WideFlatIndex index;
    vector<WideExpr> e;
    array<vector<pair<u64, int>>, 3> sorted;
    vector<int> r0_ids, r1_ids;
    unordered_set<u64> r0_set;
    vector<WideModTable> res_tables;
    int n0_end = 0, n1_end = 0, r2_cnt = 0;
    bool only_zero_forb_res = false;

    explicit WideDict(u64 limit, int idx_bits = 23, int max_r2 = 4000000, int max_r0 = 180)
        : limit(limit), max_r2(max_r2), max_r0(max_r0), index(idx_bits) {
        e.reserve(min(max_r2 + 50000, 4500000));
    }

    inline int add_expr(u64 v, u64 forb, int32_t a, int32_t b, uint8_t op, uint8_t cost) {
        if (v == 0 || v > limit) return -1;
        int id = (int)e.size();
        if (!index.insert(v, id)) return -1;
        e.push_back({v, forb, a, b, op, cost});
        return id;
    }

    inline void combine_pair(int ia, int ib, uint8_t cost, vector<pair<u64, int>>& out_new_sorted) {
        u64 a = e[ia].v, b = e[ib].v;
        u64 fb = e[ia].forb | e[ib].forb;
        int id;
        if (a <= limit - b) {
            id = add_expr(a + b, fb, ia, ib, OP_ADD, cost);
            if (id >= 0) out_new_sorted.emplace_back(a + b, id);
        }
        if (a != b) {
            bool agb = a > b;
            u64 dv = agb ? (a - b) : (b - a);
            id = add_expr(dv, fb, agb ? ia : ib, agb ? ib : ia, OP_SUB, cost);
            if (id >= 0) out_new_sorted.emplace_back(dv, id);
        }
        if ((u128)a * (u128)b <= (u128)limit) {
            u64 mv = a * b;
            id = add_expr(mv, fb, ia, ib, OP_MUL, cost);
            if (id >= 0) out_new_sorted.emplace_back(mv, id);
        }
        if (a > b && a % b == 0) {
            u64 qv = a / b;
            id = add_expr(qv, fb, ia, ib, OP_DIV, cost);
            if (id >= 0) out_new_sorted.emplace_back(qv, id);
        }
        if (b > a && b % a == 0) {
            u64 qv = b / a;
            id = add_expr(qv, fb, ib, ia, OP_DIV, cost);
            if (id >= 0) out_new_sorted.emplace_back(qv, id);
        }
    }

    void rebuild_res_tables() {
        vector<pair<u64, int>> mods;
        // Collect candidate moduli from r0_ids and r1_ids
        auto scan_ids = [&](const vector<int>& ids) {
            for (int id : ids) {
                if (only_zero_forb_res && e[id].forb != 0) continue;
                u64 v = e[id].v;
                if (v >= 16 && v <= 2000000000ULL && (v & (v - 1)) != 0) {
                    mods.emplace_back(v, id);
                }
            }
        };
        scan_ids(r0_ids);
        scan_ids(r1_ids);
        sort(mods.begin(), mods.end(), [&](const auto& A, const auto& B) {
            if (e[A.second].cost != e[B.second].cost) return e[A.second].cost < e[B.second].cost;
            return A.first < B.first;
        });
        vector<int> chosen;
        for (auto& pr : mods) {
            if ((int)chosen.size() >= 32) break;
            chosen.push_back(pr.second);
        }
        res_tables.resize(chosen.size());
        // Build residue table over sorted[0] and sorted[1] (R0 U R1) -> fast (~3ms)
        int max_id_r01 = (int)e.size();
        // Actually collect a contiguous list? WideModTable iterates 0..upto_n skipping cost==2 in incremental mode!
        // Wait: in incremental mode R2 entries are interleaved with R1 in e[]! So build directly over r0_ids + r1_ids!
        vector<int> r01_ids;
        r01_ids.reserve(r0_ids.size() + r1_ids.size());
        r01_ids.insert(r01_ids.end(), r0_ids.begin(), r0_ids.end());
        r01_ids.insert(r01_ids.end(), r1_ids.begin(), r1_ids.end());
        for (size_t k = 0; k < chosen.size(); k++) {
            int mid = chosen[k];
            u64 m = e[mid].v;
            auto& rt = res_tables[k];
            rt.modulus = m;
            rt.mod_forb = e[mid].forb;
            rt.mod_id = mid;
            size_t cap = 16;
            while (cap < r01_ids.size() * 2 + 16 && cap < (size_t)65536) cap <<= 1;
            if (m < cap && (m * 2) <= 65536) { cap = 16; while (cap < m * 2) cap <<= 1; }
            rt.tbl.assign(cap, WideModTable::Bucket{});
            rt.mask = cap - 1;
            size_t fill_cnt = 0;
            for (int id : r01_ids) {
                const auto& ex = e[id];
                if (only_zero_forb_res && ex.forb != 0) continue;
                u64 v = ex.v;
                u64 r = v % m;
                size_t slot = mix64(r) & rt.mask;
                while (rt.tbl[slot].rem != numeric_limits<u64>::max() && rt.tbl[slot].rem != r) slot = (slot + 1) & rt.mask;
                if (rt.tbl[slot].rem == numeric_limits<u64>::max()) {
                    if (fill_cnt * 4 >= cap * 3) continue;
                    rt.tbl[slot].rem = r;
                    fill_cnt++;
                }
                auto& b = rt.tbl[slot];
                int c = ex.cost;
                if (b.lo[c] < 0 || v < e[b.lo[c]].v) b.lo[c] = id;
                if (b.hi[c] < 0 || v > e[b.hi[c]].v) b.hi[c] = id;
            }
        }
        (void)max_id_r01;
    }

    // Mode 1: One-shot build with per-node forb_mask for LNS
    void build_full_masked(const vector<pair<u64, u64>>& leaves_with_forb) {
        index.clear();
        e.clear();
        for (auto& s : sorted) s.clear();
        r0_ids.clear();
        r1_ids.clear();
        r0_set.clear();
        res_tables.clear();
        r2_cnt = 0;
        only_zero_forb_res = true;

        // Leaves should already be sorted: forb==0 first!
        for (size_t i = 0; i < leaves_with_forb.size() && (int)r0_ids.size() < max_r0; i++) {
            auto [v, fb] = leaves_with_forb[i];
            if (!r0_set.insert(v).second) continue;
            int id = add_expr(v, fb, -1, -1, 255, 0);
            if (id >= 0) {
                r0_ids.push_back(id);
                sorted[0].emplace_back(v, id);
            }
        }
        n0_end = (int)e.size();

        // Build R1: (forb==0)x(forb==0) FIRST so any duplicate prefers forb==0!
        vector<pair<u64, int>> new_s1;
        vector<int> r0_zero, r0_nonzero;
        for (int id : r0_ids) {
            if (e[id].forb == 0) r0_zero.push_back(id);
            else r0_nonzero.push_back(id);
        }
        for (size_t i = 0; i < r0_zero.size(); i++) {
            for (size_t j = 0; j <= i; j++) combine_pair(r0_zero[i], r0_zero[j], 1, new_s1);
        }
        for (int ia : r0_nonzero) {
            for (int ib : r0_ids) {
                if (ib <= ia) combine_pair(ia, ib, 1, new_s1);
            }
        }
        for (auto& pr : new_s1) r1_ids.push_back(pr.second);
        sorted[1] = std::move(new_s1);
        n1_end = (int)e.size();

        // Build R2: prioritize forb==0 R1 entries first (strided by value so all bit scales hit before max_r2)
        vector<int> r1_z, r1_nz;
        for (int id : r1_ids) {
            if (e[id].forb == 0) r1_z.push_back(id);
            else r1_nz.push_back(id);
        }
        auto sort_by_val = [&](vector<int>& v) {
            sort(v.begin(), v.end(), [&](int a, int b) { return e[a].v < e[b].v; });
        };
        sort_by_val(r1_z);
        sort_by_val(r1_nz);

        vector<pair<u64, int>> new_s2;
        auto expand_r1_list = [&](const vector<int>& lst, const vector<int>& r0s) {
            int m = (int)lst.size();
            for (int step = 0; step < m && r2_cnt < max_r2; step++) {
                int id1 = (step & 1) ? lst[m - 1 - (step >> 1)] : lst[step >> 1];
                for (int id0 : r0s) {
                    if (r2_cnt >= max_r2) break;
                    size_t prev = new_s2.size();
                    combine_pair(id1, id0, 2, new_s2);
                    r2_cnt += (int)(new_s2.size() - prev);
                }
                if (r2_cnt < max_r2) {
                    u64 x = e[id1].v;
                    if ((u128)x * (u128)x <= (u128)limit) {
                        int sid = add_expr(x * x, e[id1].forb, id1, id1, OP_MUL, 2);
                        if (sid >= 0) { new_s2.emplace_back(x * x, sid); r2_cnt++; }
                    }
                }
            }
        };
        expand_r1_list(r1_z, r0_zero);
        expand_r1_list(r1_z, r0_nonzero);
        expand_r1_list(r1_nz, r0_ids);

        sorted[2] = std::move(new_s2);
        sort(sorted[0].begin(), sorted[0].end());
        sort(sorted[1].begin(), sorted[1].end());
        sort(sorted[2].begin(), sorted[2].end());
        rebuild_res_tables();
    }

    // Mode 2: Incremental Dictionary for Suffix Re-Solve and Fresh Search
    void init_incremental() {
        index.clear();
        e.clear();
        for (auto& s : sorted) s.clear();
        r0_ids.clear();
        r1_ids.clear();
        r0_set.clear();
        res_tables.clear();
        r2_cnt = 0;
        only_zero_forb_res = false;
    }

    void add_leaves_incremental(const vector<u64>& candidates, bool rebuild_res = true) {
        vector<int> newly_added_r0;
        for (u64 v : candidates) {
            if ((int)r0_ids.size() >= max_r0) break;
            if (v == 0 || v > limit || !r0_set.insert(v).second) continue;
            int id = (int)e.size();
            e.push_back({v, 0ULL, -1, -1, 255, 0});
            index.upsert_r0(v, id);
            r0_ids.push_back(id);
            newly_added_r0.push_back(id);
            sorted[0].emplace_back(v, id);
        }
        if (newly_added_r0.empty()) return;

        vector<pair<u64, int>> new_s1, new_s2;
        vector<int> newly_added_r1;
        // 1. new_r0 x all_r0 -> new_r1
        for (int i_idx = 0; i_idx < (int)newly_added_r0.size(); i_idx++) {
            int ia = newly_added_r0[i_idx];
            for (int ib : r0_ids) {
                size_t prev = new_s1.size();
                combine_pair(ia, ib, 1, new_s1);
                for (size_t q = prev; q < new_s1.size(); q++) {
                    newly_added_r1.push_back(new_s1[q].second);
                    r1_ids.push_back(new_s1[q].second);
                }
            }
        }
        // 2. new_r1 x all_r0 -> new_r2
        for (int ia : newly_added_r1) {
            if (r2_cnt >= max_r2) break;
            for (int ib : r0_ids) {
                if (r2_cnt >= max_r2) break;
                size_t prev = new_s2.size();
                combine_pair(ia, ib, 2, new_s2);
                r2_cnt += (int)(new_s2.size() - prev);
            }
            if (r2_cnt < max_r2) {
                u64 x = e[ia].v;
                if ((u128)x * (u128)x <= (u128)limit) {
                    int sid = add_expr(x * x, 0ULL, ia, ia, OP_MUL, 2);
                    if (sid >= 0) { new_s2.emplace_back(x * x, sid); r2_cnt++; }
                }
            }
        }
        // 3. existing_r1 x new_r0 -> new_r2
        size_t old_r1_end = r1_ids.size() - newly_added_r1.size();
        for (size_t k = 0; k < old_r1_end && r2_cnt < max_r2; k++) {
            int ia = r1_ids[k];
            for (int ib : newly_added_r0) {
                if (r2_cnt >= max_r2) break;
                size_t prev = new_s2.size();
                combine_pair(ia, ib, 2, new_s2);
                r2_cnt += (int)(new_s2.size() - prev);
            }
        }

        // Fast merge into sorted[0], sorted[1], sorted[2]
        auto merge_in = [](vector<pair<u64, int>>& dst, vector<pair<u64, int>>& add_v) {
            if (add_v.empty()) return;
            sort(add_v.begin(), add_v.end());
            size_t mid = dst.size();
            dst.insert(dst.end(), add_v.begin(), add_v.end());
            inplace_merge(dst.begin(), dst.begin() + mid, dst.end());
        };
        // sorted[0] already appended elements; just sort small R0 (<200)
        sort(sorted[0].begin(), sorted[0].end());
        merge_in(sorted[1], new_s1);
        merge_in(sorted[2], new_s2);

        if (rebuild_res) rebuild_res_tables();
    }
};

// -------------------- Fast best_est-Pruned Wide Bilinear Beam Search --------------------
enum MoveKind : uint8_t { MK_LIN = 0, MK_CONG = 1, MK_BILIN = 2, MK_TERM_PROD = 3 };

struct BLink {
    MoveKind kind = MK_LIN;
    char op = '+';
    int e1 = -1, e2 = -1;
    uint8_t src_tag = 0; // 0:lin/cong, 1:B1(R0xR2), 2:B2(R1xR1), 3:B3(R1xR2), 4:B4(R2xR2)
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
    BLink term_link;
    int est_cost = 0;
    uint8_t src_tag = 0;
};

struct WideBilinSearch {
    const WideDict& d;
    int width;
    int budget;
    u64 target_mask; // 0 in fresh/suffix; target bitmask in LNS
    bool deep_bilin;
    double alpha;
    vector<BState> hist, next_beam;
    unordered_map<u64, int> visited;
    vector<BCandidate> cands;
    int best_est = 1000000;

    WideBilinSearch(const WideDict& d, int width, int budget, u64 target_mask = 0, bool deep_bilin = true, double alpha = 0.18)
        : d(d), width(width), budget(budget), target_mask(target_mask), deep_bilin(deep_bilin), alpha(alpha) {}

    inline bool allowed(int id) const { return id >= 0 && (d.e[id].forb & target_mask) == 0; }
    inline int expr_cost(int id) const { return id < 0 ? 0 : (1 + (int)d.e[id].cost); }
    inline int cur_cap() const { return min(budget + 2, best_est + 1); }

    void add_cand(int p, int term_id, BLink tlink, int est_cost, uint8_t tag) {
        if (est_cost > budget + 2) return;
        if (est_cost < best_est) best_est = est_cost;
        cands.push_back({p, term_id, tlink, est_cost, tag});
    }

    void offer_state(int p, u64 nv, int extra_cost, BLink lnk) {
        if (nv == 0 || nv > d.limit) return;
        int ncost = hist[p].cost + extra_cost;
        int cap = cur_cap();
        if (ncost > cap) return;

        int tid = d.index.get(nv);
        if (tid >= 0 && allowed(tid)) {
            int total = ncost + (int)d.e[tid].cost;
            if (total <= budget + 2 && total <= best_est + 2) {
                int sid = (int)hist.size();
                hist.push_back({nv, ncost, p, lnk, 0.0});
                add_cand(sid, tid, {}, total, lnk.src_tag);
            }
            return;
        }
        if (ncost + 1 > cap || nv >= hist[p].v) return;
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
            if (fid >= 0 && allowed(fid)) {
                offer_state(p, diff >> k, expr_cost(fid) + expr_cost(atom_id), {MK_CONG, op, fid, atom_id, 0});
                break;
            }
        }
    }

    void scan_bilinear_bsearch(int p, u64 v, const vector<pair<u64, int>>& S_outer, int stride_outer,
                               const vector<pair<u64, int>>& S_inner, uint8_t tag, int keep_top) {
        struct Hit { u64 err; int e1, e2; char op; int cost; };
        vector<Hit> top;
        top.reserve(keep_top + 1);
        int base_c = hist[p].cost;

        for (size_t oi = 0; oi < S_outer.size(); oi += (size_t)stride_outer) {
            auto [a, aid] = S_outer[oi];
            if (a < 2 || a > d.limit || !allowed(aid)) continue;
            int ca = (int)d.e[aid].cost;
            if (base_c + ca + 2 > cur_cap()) continue;
            u64 q = v / a;
            auto it = lower_bound(S_inner.begin(), S_inner.end(), make_pair(q, -1));
            int pos0 = (int)(it - S_inner.begin());
            for (int dk = -1; dk <= 1; dk++) {
                int idx = pos0 + dk;
                if (idx < 0 || idx >= (int)S_inner.size()) continue;
                auto [b, bid] = S_inner[idx];
                if (b < 2 || !allowed(bid)) continue;
                if ((u128)a * (u128)b > (u128)d.limit) continue;
                u64 prod = a * b;
                int mul_c = ca + (int)d.e[bid].cost + 1;
                if (base_c + mul_c > cur_cap()) continue;
                if (prod == v) {
                    add_cand(p, -1, {MK_TERM_PROD, '*', aid, bid, tag}, base_c + mul_c, tag);
                    continue;
                }
                u64 err = (prod < v) ? (v - prod) : (prod - v);
                char op = (prod < v) ? '+' : '-';
                int eid = d.index.get(err);
                if (eid >= 0 && allowed(eid)) {
                    int tot = base_c + mul_c + 1 + (int)d.e[eid].cost;
                    if (tot <= budget + 2 && tot <= best_est + 2) {
                        int sid = (int)hist.size();
                        hist.push_back({err, base_c + mul_c + 1, p, {MK_BILIN, op, aid, bid, tag}, 0.0});
                        add_cand(sid, eid, {}, tot, tag);
                    }
                } else if (keep_top > 0 && base_c + mul_c + 2 <= cur_cap()) {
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
        for (const auto& h : top) offer_state(p, h.err, h.cost, {MK_BILIN, h.op, h.e1, h.e2, tag});
    }

    void scan_bilinear_twoptr(int p, u64 v, const vector<pair<u64, int>>& S, int stride, uint8_t tag, int keep_top) {
        if (S.empty()) return;
        struct Hit { u64 err; int e1, e2; char op; int cost; };
        vector<Hit> top;
        top.reserve(keep_top + 1);
        int base_c = hist[p].cost;

        int lo = 0;
        int hi = (int)((S.size() - 1) / (size_t)stride) * stride;
        while (lo <= hi) {
            int aid = S[lo].second, bid = S[hi].second;
            if (!allowed(aid) || S[lo].first < 2) { lo += stride; continue; }
            if (!allowed(bid) || S[hi].first < 2) { hi -= stride; continue; }
            u64 a = S[lo].first, b = S[hi].first;
            u128 prod128 = (u128)a * (u128)b;
            if (prod128 > (u128)d.limit) { hi -= stride; continue; }
            u64 prod = (u64)prod128;
            int mul_c = (int)d.e[aid].cost + (int)d.e[bid].cost + 1;

            if (base_c + mul_c <= cur_cap()) {
                if (prod == v) {
                    add_cand(p, -1, {MK_TERM_PROD, '*', aid, bid, tag}, base_c + mul_c, tag);
                } else {
                    u64 err = (prod < v) ? (v - prod) : (prod - v);
                    char op = (prod < v) ? '+' : '-';
                    int eid = d.index.get(err);
                    if (eid >= 0 && allowed(eid)) {
                        int tot = base_c + mul_c + 1 + (int)d.e[eid].cost;
                        if (tot <= budget + 2 && tot <= best_est + 2) {
                            int sid = (int)hist.size();
                            hist.push_back({err, base_c + mul_c + 1, p, {MK_BILIN, op, aid, bid, tag}, 0.0});
                            add_cand(sid, eid, {}, tot, tag);
                        }
                    } else if (keep_top > 0 && base_c + mul_c + 2 <= cur_cap()) {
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
            if (prod < v) lo += stride;
            else hi -= stride;
        }
        for (const auto& h : top) offer_state(p, h.err, h.cost, {MK_BILIN, h.op, h.e1, h.e2, tag});
    }

    void expand(int p, int depth) {
        u64 v = hist[p].v;
        int cap = cur_cap();
        int rem_budget = cap - hist[p].cost;
        if (rem_budget <= 0) return;

        // 1. Wide ResidueIndex congruence
        for (const auto& rt : d.res_tables) {
            if ((rt.mod_forb & target_mask) != 0) continue;
            u64 m = rt.modulus;
            if (m >= v) continue;
            u64 rem = v % m;
            auto from = [&](u64 r, char shape) {
                const auto* b = rt.find(r);
                if (!b) return;
                for (int c = 0; c < 3; c++) {
                    for (int aid : {b->lo[c], b->hi[c]}) {
                        if (aid < 0 || !allowed(aid)) continue;
                        u64 atom = d.e[aid].v, num = 0;
                        if (shape == '-') { if (atom > d.limit - v) continue; num = v + atom; }
                        else if (shape == '+') { if (atom >= v) continue; num = v - atom; }
                        else { if (atom <= v) continue; num = atom - v; }
                        offer_state(p, num / m, expr_cost(rt.mod_id) + expr_cost(aid), {MK_CONG, shape, rt.mod_id, aid, 0});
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
            if (arr.empty()) continue;
            auto it = lower_bound(arr.begin(), arr.end(), make_pair(v, -1));
            int checked = 0;
            for (int k = 0; k < 24 && checked < 10; k++) {
                int off = (k & 1) ? -((k + 1) >> 1) : (k >> 1);
                int pos = (int)(it - arr.begin()) + off;
                if (pos < 0 || pos >= (int)arr.size()) continue;
                auto [a, id] = arr[pos];
                if (a == v || !allowed(id)) continue;
                checked++;
                u64 diff = (v > a) ? (v - a) : (a - v);
                offer_state(p, diff, expr_cost(id), {MK_LIN, (v > a ? '+' : 'r'), id, -1, 0});
            }
        }

        // 3. Exact divisions, R0 U R1 congruence, shifts (scan r0_ids then strided r1_ids)
        auto scan_r01 = [&](const vector<int>& ids, bool is_r0, int stride) {
            for (size_t idx = 0; idx < ids.size(); idx += (size_t)stride) {
                int i = ids[idx];
                if (!allowed(i)) continue;
                u64 a = d.e[i].v;
                if (a <= 1) continue;
                if (a != v) {
                    u64 diff = (v > a) ? (v - a) : (a - v);
                    int did = d.index.get(diff);
                    if (allowed(did)) offer_state(p, diff, expr_cost(i), {MK_LIN, (v > a ? '+' : 'r'), i, -1, 0});
                    if ((diff & 7ULL) == 0) shifted(p, diff, i, (v > a ? '+' : 'r'));
                }
                if (a <= d.limit - v) {
                    u64 s = v + a;
                    int sid = d.index.get(s);
                    if (allowed(sid)) offer_state(p, s, expr_cost(i), {MK_LIN, '-', i, -1, 0});
                    if ((s & 7ULL) == 0) shifted(p, s, i, '-');
                }
                if (is_r0 && (u128)v * (u128)a <= (u128)d.limit) {
                    int mid = d.index.get(v * a);
                    if (allowed(mid)) offer_state(p, v * a, expr_cost(i), {MK_LIN, '/', i, -1, 0});
                }
                if (a < v) {
                    u64 q = v / a, r = v % a;
                    if (r == 0) offer_state(p, q, expr_cost(i), {MK_LIN, '*', i, -1, 0});
                    else {
                        int rid = d.index.get(r);
                        if (allowed(rid)) offer_state(p, q, expr_cost(i) + expr_cost(rid), {MK_CONG, '+', i, rid, 0});
                        u64 mr = a - r;
                        if (mr <= d.limit - v) {
                            int rid2 = d.index.get(mr);
                            if (allowed(rid2)) offer_state(p, q + 1, expr_cost(i) + expr_cost(rid2), {MK_CONG, '-', i, rid2, 0});
                        }
                    }
                }
                if (is_r0 && v / a > 64) {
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
                            if (allowed(mid) && mul != v) {
                                u64 diff = (v > mul) ? (v - mul) : (mul - v);
                                offer_state(p, diff, expr_cost(mid), {MK_LIN, (v > mul ? '+' : 'r'), mid, -1, 0});
                            }
                        }
                    }
                }
            }
        };
        scan_r01(d.r0_ids, true, 1);
        if (hist[p].cost + 2 <= cur_cap()) {
            int max_scan = !deep_bilin ? 3000 : (depth == 0 ? 12000 : 6000);
            int r1_stride = max(1, (int)d.r1_ids.size() / max_scan);
            scan_r01(d.r1_ids, false, r1_stride);
        }

        // 4. TRUE BILINEAR DECOMPOSITIONS (B1..B4)
        // B1: R0 x R2 (prod cost 3)
        if (rem_budget >= 3 && !d.sorted[2].empty()) {
            scan_bilinear_bsearch(p, v, d.sorted[0], 1, d.sorted[2], 1, 14);
        }
        // B2: R1 x R1 (prod cost 3)
        if (rem_budget >= 3 && !d.sorted[1].empty()) {
            int s1_stride = max(1, (int)d.sorted[1].size() / 25000);
            scan_bilinear_twoptr(p, v, d.sorted[1], s1_stride, 2, 14);
        }
        if (deep_bilin && depth == 0) {
            // B3: R1 x R2 (prod cost 4, depth 0 only, strided to <= 6000 R1 entries -> < 4ms)
            if (rem_budget >= 4 && !d.sorted[2].empty() && !d.sorted[1].empty()) {
                int s1_stride = max(1, (int)d.sorted[1].size() / 6000);
                scan_bilinear_bsearch(p, v, d.sorted[1], s1_stride, d.sorted[2], 3, 16);
            }
            // B4: R2 x R2 two-pointer (prod cost 5, depth 0 only, strided to <= 800k -> < 4ms)
            if (rem_budget >= 5 && !d.sorted[2].empty()) {
                int s2_stride = max(1, (int)d.sorted[2].size() / 800000);
                scan_bilinear_twoptr(p, v, d.sorted[2], s2_stride, 4, 12);
            }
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
        if (allowed(tid0)) {
            add_cand(0, tid0, {}, (int)d.e[tid0].cost, 0);
            return;
        }
        vector<int> front{0};
        for (int depth = 0; depth < 14 && !front.empty(); depth++) {
            next_beam.clear();
            for (int p : front) {
                if (hist[p].cost < cur_cap()) expand(p, depth);
            }
            front.clear();
            for (const auto& s : next_beam) {
                if (s.cost >= cur_cap()) continue;
                visited[s.v] = s.cost;
                front.push_back((int)hist.size());
                hist.push_back(s);
            }
            // Early stop if we already beat budget strictly by >= 2 and no smaller state can improve est
            if (!front.empty() && best_est <= hist[front.front()].cost) break;
        }
    }
};

// -------------------- Exact Materializer --------------------
struct NewOp { u64 v; int op; u64 a, b; };

static bool materialize_candidate(const WideDict& d, const WideBilinSearch& bs, const BCandidate& cand,
                                  const unordered_map<u64, int>& existing, u64 limit, vector<NewOp>& out_ops) {
    out_ops.clear();
    unordered_set<u64> have;
    have.reserve(existing.size() * 2 + 64);
    for (const auto& kv : existing) have.insert(kv.first);

    auto emit_op = [&](int op, u64 a, u64 b) -> u64 {
        u64 v = apply_op(op, a, b, limit);
        if (v == 0) return 0;
        if (have.insert(v).second) out_ops.push_back({v, op, a, b});
        return v;
    };
    auto mat_expr = [&](auto& self, int id) -> u64 {
        const WideExpr& ex = d.e[id];
        if (have.count(ex.v)) return ex.v;
        if (ex.op >= 4) return 0; // NONE leaf not present in existing!
        u64 va = self(self, ex.a), vb = self(self, ex.b);
        if (!va || !vb) return 0;
        return emit_op((int)ex.op, va, vb);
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
    } else return false;

    while (p >= 0 && bs.hist[p].parent >= 0) {
        const BLink& l = bs.hist[p].link;
        if (l.kind == MK_LIN) {
            u64 a = mat_expr(mat_expr, l.e1);
            if (!a) return false;
            cur_val = (l.op == 'r') ? emit_op(OP_SUB, a, cur_val) : emit_op(char_to_op(l.op), cur_val, a);
        } else if (l.kind == MK_CONG) {
            u64 f = mat_expr(mat_expr, l.e1), a = mat_expr(mat_expr, l.e2);
            if (!f || !a) return false;
            u64 pr = emit_op(OP_MUL, cur_val, f);
            if (!pr) return false;
            cur_val = (l.op == 'r') ? emit_op(OP_SUB, a, pr) : emit_op(char_to_op(l.op), pr, a);
        } else if (l.kind == MK_BILIN) {
            u64 v1 = mat_expr(mat_expr, l.e1), v2 = mat_expr(mat_expr, l.e2);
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

static bool solve_target_wide(const WideDict& d, u64 target, int width, int max_new_allowed,
                              u64 target_mask, bool deep_bilin, const unordered_map<u64, int>& existing,
                              u64 limit, vector<NewOp>& best_ops, uint8_t& best_tag, double alpha = 0.18) {
    WideBilinSearch bs(d, width, max_new_allowed, target_mask, deep_bilin, alpha);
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
        if (checked >= 32 && found) break;
        checked++;
        if (!materialize_candidate(d, bs, c, existing, limit, ops)) continue;
        if ((int)ops.size() < best_sz) {
            best_sz = (int)ops.size();
            best_ops = ops;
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

// -------------------- Mode 1: Single-Build Wide forb_mask LNS --------------------
struct LnsStats {
    int dag_wins = 0, reg_wins = 0, reg_rejects = 0;
    int hits[5] = {0, 0, 0, 0, 0};
    int hub23_wins = 0;
};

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
        auto ia = val_to_id.find(op.a), ib = val_to_id.find(op.b);
        if (ia == val_to_id.end() || ib == val_to_id.end()) return false;
        int id = (int)merged.size();
        val_to_id[op.v] = id;
        merged.push_back({op.v, op.op, ia->second, ib->second});
    }
    vector<Node> dced = dce_nodes(P, merged);
    int old_ns = count_nonstart(old_nodes), new_ns = count_nonstart(dced);
    if (new_ns >= old_ns && new_ns >= old_prog_len) return false;
    if (new_ns < old_ns) dag_wins++;

    if (schedule_dag_with_remat(P, dced, out_prog, 250, 60000, seed) && (int)out_prog.size() < old_prog_len) {
        reg_wins++;
        return true;
    } else {
        reg_rejects++;
        return false;
    }
}

static LnsStats run_lns_wide(Puzzle& P, double time_budget, int width, int max_r2, int max_r0, u64 seed) {
    LnsStats st;
    if (P.targets.size() > 64) return st;
    double deadline = now_sec() + time_budget;
    WideDict dict(P.limit, 23, max_r2, max_r0);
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
        for (int i = n - 1; i >= 0; i--) if (nodes[i].op >= 0) {
            reach[nodes[i].a] |= reach[i];
            reach[nodes[i].b] |= reach[i];
        }

        vector<vector<int>> children(n);
        vector<int> outdeg(n, 0);
        for (int i = 0; i < n; i++) if (nodes[i].op >= 0) {
            children[nodes[i].a].push_back(i);
            if (nodes[i].b != nodes[i].a) children[nodes[i].b].push_back(i);
            outdeg[nodes[i].a]++; outdeg[nodes[i].b]++;
        }

        // forb_mask[u]: bit ti set iff u is in exclusive_cone(ti) or strict_descendant(target ti)
        vector<uint64_t> forb_mask(n, 0);
        for (int i = 0; i < n; i++) {
            if (nodes[i].op >= 0 && reach[i] != 0 && (reach[i] & (reach[i] - 1)) == 0) {
                forb_mask[i] |= reach[i];
            }
        }
        for (size_t ti = 0; ti < P.targets.size(); ti++) {
            int t_nid = -1;
            for (int i = 0; i < n; i++) if (nodes[i].v == P.targets[ti]) { t_nid = i; break; }
            if (t_nid < 0 || nodes[t_nid].op < 0) continue;
            uint64_t bit = 1ULL << ti;
            vector<uint8_t> vis(n, 0);
            vector<int> q{t_nid};
            while (!q.empty()) {
                int u = q.back(); q.pop_back();
                for (int w : children[u]) if (!vis[w]) {
                    vis[w] = 1;
                    forb_mask[w] |= bit;
                    q.push_back(w);
                }
            }
        }

        // Build WideDict ONCE for this DAG: sort nodes so forb_mask==0 (shared!) + small/high-deg go first
        vector<int> ord(n);
        iota(ord.begin(), ord.end(), 0);
        unordered_set<u64> start_set(P.starts.begin(), P.starts.end());
        sort(ord.begin(), ord.end(), [&](int A, int B) {
            bool sa = start_set.count(nodes[A].v), sb = start_set.count(nodes[B].v);
            if (sa != sb) return sa > sb;
            int fa = (forb_mask[A] == 0), fb = (forb_mask[B] == 0);
            if (fa != fb) return fa > fb;
            int pa = __builtin_popcountll(forb_mask[A]), pb = __builtin_popcountll(forb_mask[B]);
            if (pa != pb) return pa < pb;
            return outdeg[A] > outdeg[B];
        });
        vector<pair<u64, u64>> leaves;
        leaves.reserve(n);
        for (int idx : ord) leaves.emplace_back(nodes[idx].v, forb_mask[idx]);
        dict.build_full_masked(leaves);
        if (now_sec() >= deadline) break;

        // Pass 1: Scan single-target exclusive cones >= 3
        struct ConeTask { int c_len, ti; uint64_t mask; };
        vector<ConeTask> single_tasks;
        for (size_t ti = 0; ti < P.targets.size(); ti++) {
            uint64_t m = 1ULL << ti;
            int cnt = 0, t_nid = -1;
            for (int i = 0; i < n; i++) {
                if (nodes[i].op >= 0 && reach[i] == m) cnt++;
                if (nodes[i].v == P.targets[ti]) t_nid = i;
            }
            if (t_nid >= 0 && nodes[t_nid].op >= 0 && cnt >= 3) single_tasks.push_back({cnt, (int)ti, m});
        }
        sort(single_tasks.begin(), single_tasks.end(), [](const ConeTask& A, const ConeTask& B) { return A.c_len > B.c_len; });

        for (const auto& task : single_tasks) {
            if (now_sec() >= deadline) break;
            vector<uint8_t> remove_mask(n, 0);
            unordered_map<u64, int> existing;
            for (int i = 0; i < n; i++) {
                if (nodes[i].op >= 0 && reach[i] == task.mask) remove_mask[i] = 1;
                if ((forb_mask[i] & task.mask) == 0) existing[nodes[i].v] = i;
            }
            vector<NewOp> ops;
            uint8_t tag = 0;
            if (solve_target_wide(dict, P.targets[task.ti], width, task.c_len - 1, task.mask, true,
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
        if (improved) continue;

        // Pass 2: Shared hubs reaching 2..3 targets (cone >= 7) using exact zero-cost forb_mask filtering!
        struct HubTask { double ratio; int c_len; uint64_t mask; vector<int> tis; };
        vector<HubTask> hub_tasks;
        unordered_set<uint64_t> seen_masks;
        for (int i = 0; i < n; i++) {
            if (nodes[i].op < 0) continue;
            uint64_t m = reach[i];
            int k = __builtin_popcountll(m);
            if (k < 2 || k > 3 || !seen_masks.insert(m).second) continue;
            int cnt = 0;
            vector<int> tis;
            for (int u = 0; u < n; u++) if (nodes[u].op >= 0 && reach[u] != 0 && (reach[u] & ~m) == 0) cnt++;
            for (size_t ti = 0; ti < P.targets.size(); ti++) if ((m >> ti) & 1ULL) {
                for (int u = 0; u < n; u++) {
                    if (nodes[u].v == P.targets[ti] && nodes[u].op >= 0 && (reach[u] & ~m) == 0) { tis.push_back((int)ti); break; }
                }
            }
            if ((int)tis.size() >= 2 && cnt >= 7) hub_tasks.push_back({(double)cnt / tis.size(), cnt, m, std::move(tis)});
        }
        sort(hub_tasks.begin(), hub_tasks.end(), [](const HubTask& A, const HubTask& B) { return A.ratio > B.ratio; });
        if ((int)hub_tasks.size() > 24) hub_tasks.resize(24);

        for (const auto& ht : hub_tasks) {
            if (now_sec() >= deadline) break;
            vector<uint8_t> remove_mask(n, 0);
            for (int u = 0; u < n; u++) {
                if (nodes[u].op >= 0 && reach[u] != 0 && (reach[u] & ~ht.mask) == 0) remove_mask[u] = 1;
            }
            for (int ord_type = 0; ord_type < 2; ord_type++) {
                if (now_sec() >= deadline) break;
                vector<int> order = ht.tis;
                sort(order.begin(), order.end(), [&](int a, int b) {
                    return ord_type == 0 ? (P.targets[a] < P.targets[b]) : (P.targets[a] > P.targets[b]);
                });
                unordered_map<u64, int> cur_existing;
                for (int u = 0; u < n; u++) {
                    if (!remove_mask[u] && (forb_mask[u] & ht.mask) == 0) cur_existing[nodes[u].v] = u;
                }
                vector<NewOp> total_ops;
                int rem_allowed = ht.c_len - 1;
                bool ok_all = true;
                uint8_t best_t_tag = 0;
                for (size_t idx = 0; idx < order.size(); idx++) {
                    int ti = order[idx];
                    u64 tval = P.targets[ti];
                    if (cur_existing.count(tval)) continue;
                    vector<NewOp> ops;
                    uint8_t tag = 0;
                    int t_budget = rem_allowed - (int)(order.size() - 1 - idx);
                    if (t_budget < 1) t_budget = rem_allowed;
                    if (!solve_target_wide(dict, tval, width, min(rem_allowed, t_budget + 1), ht.mask, true,
                                           cur_existing, P.limit, ops, tag)) {
                        ok_all = false;
                        break;
                    }
                    if (tag > best_t_tag) best_t_tag = tag;
                    for (const auto& op : ops) {
                        if (!cur_existing.count(op.v)) {
                            cur_existing[op.v] = 1;
                            total_ops.push_back(op);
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
        if (!improved) break;
    }
    return st;
}

// -------------------- Common Incremental Cheapest-Next Completer (Suffix & Fresh) --------------------
static bool complete_targets_cheapest_next(const Puzzle& P, vector<Node>& nodes, unordered_map<u64, int>& existing,
                                           const vector<u64>& priority_leaves, const vector<u64>& rem_targets,
                                           WideDict& dict, int width, double alpha, const string& order_mode, u64 seed,
                                           vector<Inst>& out_prog, bool& used_remat, int& out_dag_nodes, int* hits_arr = nullptr) {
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
        if (!existing.count(1)) {
            if (!P.starts.empty()) add_node(OP_DIV, P.starts[0], P.starts[0]);
            if (!existing.count(1)) return 0;
        }
        u64 h = self(self, v / 2);
        u64 tw = add_node(OP_ADD, h, h);
        return (v & 1ULL) ? add_node(OP_ADD, tw, 1) : tw;
    };

    dict.init_incremental();
    dict.add_leaves_incremental(priority_leaves, true);

    vector<u64> pending;
    for (u64 t : rem_targets) if (!existing.count(t)) pending.push_back(t);

    bool use_eff = (order_mode == "eff");
    while (!pending.empty()) {
        int best_idx = 0;
        double best_score = 1e18;
        if (pending.size() > 1) {
            for (size_t i = 0; i < pending.size(); i++) {
                WideBilinSearch probe(dict, 4, 14, 0ULL, false, alpha);
                probe.run(pending[i]);
                double sc = use_eff ? ((double)probe.best_est / max(1.0, log2((double)pending[i]))) : (double)probe.best_est;
                if (sc < best_score - 1e-12 || (fabs(sc - best_score) < 1e-12 && pending[i] < pending[best_idx])) {
                    best_score = sc;
                    best_idx = (int)i;
                }
            }
        }
        u64 t = pending[best_idx];
        pending[best_idx] = pending.back();
        pending.pop_back();
        if (existing.count(t)) continue;

        vector<NewOp> ops;
        uint8_t tag = 0;
        vector<u64> new_leaves;
        if (solve_target_wide(dict, t, width, 18, 0ULL, true, existing, P.limit, ops, tag, alpha)) {
            if (hits_arr && tag < 5) hits_arr[tag]++;
            for (const auto& op : ops) {
                add_node(op.op, op.a, op.b);
                new_leaves.push_back(op.v);
            }
        }
        if (!existing.count(t)) {
            size_t before = nodes.size();
            make_binary(make_binary, t);
            for (size_t i = before; i < nodes.size(); i++) new_leaves.push_back(nodes[i].v);
        }
        vector<u64> to_add;
        to_add.push_back(t);
        for (int i = (int)new_leaves.size() - 1; i >= 0; i--) to_add.push_back(new_leaves[i]);
        dict.add_leaves_incremental(to_add, true);
    }

    return schedule_dag_with_remat(P, nodes, out_prog, 250, 80000, seed, &used_remat, &out_dag_nodes);
}

static int run_suffix_wide(Puzzle& P, const vector<double>& cuts, int width, int max_r2, int max_r0,
                           double alpha, const string& order_mode, u64 seed,
                           int& best_cut_pct, bool& best_remat, int& best_dag_nodes, int* hits_arr) {
    vector<Node> base_nodes = prog_to_nodes(P, P.prog);
    int n_base = (int)base_nodes.size();
    WideDict dict(P.limit, 23, max_r2, max_r0);

    int best_len = numeric_limits<int>::max();
    vector<Inst> best_prog;
    best_cut_pct = 0;
    best_remat = false;
    best_dag_nodes = -1;

    for (double frac : cuts) {
        int ns_count = count_nonstart(base_nodes);
        int cut_ns = max(4, min(ns_count, (int)llround(frac * ns_count)));
        vector<Node> prefix_nodes;
        unordered_map<u64, int> existing;
        int seen_ns = 0;
        for (int i = 0; i < n_base; i++) {
            if (base_nodes[i].op >= 0) {
                if (seen_ns >= cut_ns) break;
                seen_ns++;
            }
            existing[base_nodes[i].v] = (int)prefix_nodes.size();
            prefix_nodes.push_back(base_nodes[i]);
        }
        vector<int> outdeg(prefix_nodes.size(), 0);
        for (const auto& nd : prefix_nodes) if (nd.op >= 0) { outdeg[nd.a]++; outdeg[nd.b]++; }
        vector<u64> p_leaves;
        unordered_set<u64> seen_l;
        auto push_l = [&](u64 v) { if (v > 0 && seen_l.insert(v).second) p_leaves.push_back(v); };
        for (u64 s : P.starts) push_l(s);
        for (const auto& nd : prefix_nodes) if (nd.v <= 65536ULL) push_l(nd.v);
        vector<int> ord(prefix_nodes.size());
        iota(ord.begin(), ord.end(), 0);
        sort(ord.begin(), ord.end(), [&](int a, int b) { return outdeg[a] > outdeg[b]; });
        for (int idx : ord) push_l(prefix_nodes[idx].v);

        vector<u64> rem_targets;
        for (u64 t : P.targets) if (!existing.count(t)) rem_targets.push_back(t);

        vector<Inst> cand_prog;
        bool u_remat = false;
        int c_dag = -1;
        int chits[5] = {0, 0, 0, 0, 0};
        if (complete_targets_cheapest_next(P, prefix_nodes, existing, p_leaves, rem_targets,
                                           dict, width, alpha, order_mode, seed++, cand_prog, u_remat, c_dag, chits)) {
            if ((int)cand_prog.size() < best_len) {
                best_len = (int)cand_prog.size();
                best_prog = std::move(cand_prog);
                best_cut_pct = (int)llround(frac * 100.0);
                best_remat = u_remat;
                best_dag_nodes = c_dag;
                for (int k = 0; k < 5; k++) hits_arr[k] = chits[k];
            }
        } else if (best_dag_nodes < 0 && c_dag > 0) {
            best_dag_nodes = c_dag;
        }
    }
    if (!best_prog.empty()) {
        P.prog = std::move(best_prog);
        return best_len;
    }
    return -1;
}

static bool run_fresh_wide(Puzzle& P, int width, int max_r2, int max_r0, double alpha, const string& order_mode,
                           u64 seed, bool& used_remat, int& out_dag_nodes, int* hits_arr) {
    vector<Node> nodes;
    unordered_map<u64, int> existing;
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
    for (u64 s : P.starts) if (!existing.count(s)) {
        existing[s] = (int)nodes.size();
        nodes.push_back({s, OP_NONE, -1, -1});
    }
    if (!existing.count(1) && !P.starts.empty()) add_node(OP_DIV, P.starts[0], P.starts[0]);
    for (int k : {1, 2, 3, 4, 6, 8, 12, 16}) {
        u64 p = 1ULL << k;
        if (p <= P.limit) {
            function<u64(int)> bp = [&](int e) -> u64 {
                u64 val = 1ULL << e;
                if (existing.count(val)) return val;
                if (e == 1) return add_node(OP_ADD, 1, 1);
                return add_node(OP_MUL, bp(e / 2), bp(e - e / 2));
            };
            bp(k);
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
    }
    vector<u64> p_leaves;
    for (const auto& nd : nodes) p_leaves.push_back(nd.v);
    WideDict dict(P.limit, 23, max_r2, max_r0);
    return complete_targets_cheapest_next(P, nodes, existing, p_leaves, P.targets,
                                          dict, width, alpha, order_mode, seed, P.prog, used_remat, out_dag_nodes, hits_arr);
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
    double secs = 30.0;
    int width = 10;
    int max_r2 = 4000000;
    int max_r0 = 180;
    double alpha = 0.18;
    string order_mode = "cheapest";
    vector<double> cuts = {0.45, 0.60, 0.75};
    u64 seed = 3401;
    bool verify_only = false;
    bool test_remat = false;
    bool emit_always = false;

    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--time" && i + 1 < argc) secs = stod(argv[++i]);
        else if (a == "--width" && i + 1 < argc) width = stoi(argv[++i]);
        else if (a == "--max-r2" && i + 1 < argc) max_r2 = stoi(argv[++i]);
        else if (a == "--max-r0" && i + 1 < argc) max_r0 = stoi(argv[++i]);
        else if (a == "--alpha" && i + 1 < argc) alpha = stod(argv[++i]);
        else if (a == "--order-mode" && i + 1 < argc) order_mode = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed = stoull(argv[++i]);
        else if (a == "--verify-only") verify_only = true;
        else if (a == "--test-remat") test_remat = true;
        else if (a == "--emit-always") emit_always = true;
        else if (a == "--cuts" && i + 1 < argc) {
            cuts.clear();
            stringstream ss(argv[++i]);
            string tok;
            while (getline(ss, tok, ',')) if (!tok.empty()) cuts.push_back(stod(tok));
        }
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
        cin >> tag >> ng;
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
            bool rok = true;
            vector<Inst> rp;
            if (test_remat) rok = belady_remat_compile(P, nd, rp);
            cout << "VERIFY " << P.id << " ok=" << (ok ? 1 : 0) << " len=" << P.prog.size()
                 << " nodes=" << count_nonstart(nd) << " remat_ok=" << (rok ? 1 : 0)
                 << " remat_len=" << (test_remat ? (int)rp.size() : (int)P.prog.size())
                 << " err=" << (ok ? "none" : err) << "\n" << flush;
            continue;
        }

        double t0 = now_sec();
        int old_len = (int)P.prog.size();
        if (mode == "lns") {
            LnsStats st = run_lns_wide(P, secs, width, max_r2, max_r0, seed++);
            double dt = now_sec() - t0;
            int new_len = (int)P.prog.size();
            cout << "RES " << P.id << " " << old_len << " " << new_len << " "
                 << st.dag_wins << " " << st.reg_wins << " " << st.reg_rejects << " "
                 << st.hits[0] << " " << st.hits[1] << " " << st.hits[2] << " "
                 << st.hits[3] << " " << st.hits[4] << " " << st.hub23_wins << " " << dt << "\n";
            if (new_len < old_len) cout << "PROG " << P.id << " " << new_len << " " << prog_to_json(P.prog) << "\n";
            cout << flush;
        } else if (mode == "suffix") {
            int cut_pct = 0, dag_n = -1;
            bool remat_u = false;
            int hits[5] = {0, 0, 0, 0, 0};
            int new_len = run_suffix_wide(P, cuts, width, max_r2, max_r0, alpha, order_mode, seed++, cut_pct, remat_u, dag_n, hits);
            double dt = now_sec() - t0;
            cout << "RES " << P.id << " " << old_len << " " << new_len << " " << dag_n << " "
                 << cut_pct << " " << (remat_u ? 1 : 0) << " "
                 << hits[0] << " " << hits[1] << " " << hits[2] << " " << hits[3] << " " << hits[4] << " " << dt << "\n";
            if (new_len > 0 && (emit_always || new_len <= old_len + 4)) {
                cout << "PROG " << P.id << " " << new_len << " " << prog_to_json(P.prog) << "\n";
            }
            cout << flush;
        } else if (mode == "fresh") {
            bool remat_u = false;
            int dag_n = -1;
            int hits[5] = {0, 0, 0, 0, 0};
            bool ok = run_fresh_wide(P, width, max_r2, max_r0, alpha, order_mode, seed++, remat_u, dag_n, hits);
            double dt = now_sec() - t0;
            int new_len = ok ? (int)P.prog.size() : -1;
            cout << "RES " << P.id << " " << old_len << " " << new_len << " " << dag_n << " "
                 << (remat_u ? 1 : 0) << " "
                 << hits[0] << " " << hits[1] << " " << hits[2] << " " << hits[3] << " " << hits[4] << " " << dt << "\n";
            if (ok) cout << "PROG " << P.id << " " << new_len << " " << prog_to_json(P.prog) << "\n";
            cout << flush;
        }
    }
    return 0;
}
