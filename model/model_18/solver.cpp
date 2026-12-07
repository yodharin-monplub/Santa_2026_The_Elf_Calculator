#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <queue>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace std;
using u64 = uint64_t;
using u128 = unsigned __int128;

struct Instr {
    char op;
    int s1, s2, dst;
};

struct Puzzle {
    string id;
    vector<u64> starts;
    vector<u64> targets;
    u64 vlim;
    int n_regs;
    vector<Instr> warm_prog;
};

static inline u64 gcd64(u64 a, u64 b) {
    while (b) { a %= b; swap(a, b); }
    return a;
}

static inline u64 mul_mod(u64 a, u64 b, u64 m) {
    return (u64)((u128)a * b % m);
}

static u64 pow_mod(u64 a, u64 d, u64 m) {
    u64 res = 1;
    a %= m;
    while (d) {
        if (d & 1) res = mul_mod(res, a, m);
        a = mul_mod(a, a, m);
        d >>= 1;
    }
    return res;
}

static bool is_prime(u64 n) {
    if (n < 2) return false;
    static const u64 small_p[] = {2,3,5,7,11,13,17,19,23,29,31,37};
    for (u64 p : small_p) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    u64 d = n - 1;
    int s = 0;
    while ((d & 1) == 0) { d >>= 1; s++; }
    static const u64 bases[] = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};
    for (u64 a : bases) {
        if (a % n == 0) continue;
        u64 x = pow_mod(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool ok = false;
        for (int r = 1; r < s; r++) {
            x = mul_mod(x, x, n);
            if (x == n - 1) { ok = true; break; }
        }
        if (!ok) return false;
    }
    return true;
}

static u64 pollard_rho(u64 n) {
    if ((n & 1) == 0) return 2;
    if (is_prime(n)) return n;
    for (u64 c : {1ULL, 2ULL, 3ULL, 5ULL, 7ULL, 11ULL}) {
        u64 x = 2, y = 2, d = 1;
        for (int i = 0; i < 500 && d == 1; i++) {
            x = (mul_mod(x, x, n) + c) % n;
            y = (mul_mod(y, y, n) + c) % n;
            y = (mul_mod(y, y, n) + c) % n;
            d = gcd64(x > y ? x - y : y - x, n);
        }
        if (d > 1 && d < n) return d;
    }
    return n;
}

static vector<u64> get_factors(u64 n) {
    static const u64 primes[] = {2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,
                                 101,103,107,109,113,127,131,137,139,149,151,157,163,167,173,179,181,191,193,197,199};
    vector<u64> facs;
    u64 x = n;
    for (u64 p : primes) {
        if (p >= n) break;
        if (x % p == 0) {
            facs.push_back(p);
            while (x % p == 0) x /= p;
        }
    }
    if (x > 1 && x < n) {
        if (is_prime(x)) {
            if (x <= 1000000ULL) facs.push_back(x);
        } else {
            u64 d = pollard_rho(x);
            if (d > 1 && d < n) {
                if (d <= 1000000ULL) facs.push_back(d);
                if (x / d <= 1000000ULL && x / d > 1) facs.push_back(x / d);
            }
        }
    }
    sort(facs.begin(), facs.end());
    facs.erase(unique(facs.begin(), facs.end()), facs.end());
    if (facs.size() > 8) facs.resize(8);
    return facs;
}

static bool validate_prog(const Puzzle& puz, const vector<Instr>& prog) {
    if ((int)prog.size() > 4096) return false;
    vector<u64> regs(puz.n_regs, 0);
    vector<bool> init(puz.n_regs, false);
    unordered_set<u64> seen;
    for (int i = 0; i < (int)puz.starts.size(); i++) {
        regs[i] = puz.starts[i];
        init[i] = true;
        seen.insert(puz.starts[i]);
    }
    for (const auto& ins : prog) {
        if (ins.s1 < 0 || ins.s1 >= puz.n_regs || ins.s2 < 0 || ins.s2 >= puz.n_regs || ins.dst < 0 || ins.dst >= puz.n_regs)
            return false;
        if (!init[ins.s1] || !init[ins.s2]) return false;
        u64 a = regs[ins.s1], b = regs[ins.s2];
        u128 res = 0;
        if (ins.op == '+') res = (u128)a + b;
        else if (ins.op == '-') { if (a <= b) return false; res = a - b; }
        else if (ins.op == '*') res = (u128)a * b;
        else if (ins.op == '/') { if (b == 0 || a % b != 0) return false; res = a / b; }
        else return false;
        if (res < 1 || res > puz.vlim) return false;
        regs[ins.dst] = (u64)res;
        init[ins.dst] = true;
        seen.insert((u64)res);
    }
    for (u64 t : puz.targets) {
        if (seen.find(t) == seen.end()) return false;
    }
    return true;
}

struct DAGNode {
    u64 val;
    char op;
    int l, r;
};

struct OneStepEntry {
    char op;
    int l, r;
};

struct DAG {
    u64 vlim;
    vector<DAGNode> nodes;
    unordered_map<u64, int> val_to_id;
    unordered_map<u64, OneStepEntry> one_step;

    DAG(const vector<u64>& starts, u64 vl) : vlim(vl) {
        for (u64 v : starts) {
            if (val_to_id.find(v) == val_to_id.end()) {
                int nid = (int)nodes.size();
                nodes.push_back({v, 0, -1, -1});
                val_to_id[v] = nid;
            }
        }
        for (int i = 0; i < (int)nodes.size(); i++) record_one_step(i);
    }

    void record_one_step(int nid) {
        if ((int)nodes.size() > 240) return;
        u64 a = nodes[nid].val;
        for (int j = 0; j <= nid; j++) {
            u64 b = nodes[j].val;
            if (a <= vlim - b) {
                u64 s = a + b;
                if (!val_to_id.count(s) && !one_step.count(s)) one_step[s] = {'+', nid, j};
            }
            if (a > b) {
                u64 d = a - b;
                if (!val_to_id.count(d) && !one_step.count(d)) one_step[d] = {'-', nid, j};
            } else if (b > a) {
                u64 d = b - a;
                if (!val_to_id.count(d) && !one_step.count(d)) one_step[d] = {'-', j, nid};
            }
            if (a >= 2 && b >= 2 && a <= vlim / b) {
                u64 p = a * b;
                if (!val_to_id.count(p) && !one_step.count(p)) one_step[p] = {'*', nid, j};
            }
            if (b >= 2 && a % b == 0) {
                u64 q = a / b;
                if (!val_to_id.count(q) && !one_step.count(q)) one_step[q] = {'/', nid, j};
            } else if (a >= 2 && b % a == 0) {
                u64 q = b / a;
                if (!val_to_id.count(q) && !one_step.count(q)) one_step[q] = {'/', j, nid};
            } else if (a == b && !val_to_id.count(1) && !one_step.count(1)) {
                one_step[1] = {'/', nid, j};
            }
        }
    }

    int add_op(char op, int l, int r) {
        u64 a = nodes[l].val, b = nodes[r].val;
        u64 res = 0;
        if (op == '+') res = a + b;
        else if (op == '-') res = a - b;
        else if (op == '*') res = a * b;
        else res = a / b;
        auto it = val_to_id.find(res);
        if (it != val_to_id.end()) return it->second;
        int nid = (int)nodes.size();
        nodes.push_back({res, op, l, r});
        val_to_id[res] = nid;
        one_step.erase(res);
        record_one_step(nid);
        return nid;
    }

    int ensure_one() {
        auto it = val_to_id.find(1);
        if (it != val_to_id.end()) return it->second;
        return add_op('/', 0, 0);
    }

    int ensure_binary(u64 target) {
        auto it = val_to_id.find(target);
        if (it != val_to_id.end()) return it->second;
        int one_id = ensure_one();
        if (target == 1) return one_id;
        int msb = 63 - __builtin_clzll(target);
        int cur = one_id;
        for (int b = msb - 1; b >= 0; b--) {
            cur = add_op('+', cur, cur);
            if ((target >> b) & 1ULL) cur = add_op('+', cur, one_id);
        }
        return cur;
    }

    bool find_one_step(u64 target, OneStepEntry& out) const {
        auto it = one_step.find(target);
        if (it != one_step.end()) { out = it->second; return true; }
        for (const auto& kv : val_to_id) {
            u64 v = kv.first;
            int vid = kv.second;
            if (target > v) {
                auto it2 = val_to_id.find(target - v);
                if (it2 != val_to_id.end()) { out = {'+', vid, it2->second}; return true; }
            }
            if (v > target) {
                auto it2 = val_to_id.find(v - target);
                if (it2 != val_to_id.end()) { out = {'-', vid, it2->second}; return true; }
            }
            if (target <= vlim - v) {
                auto it2 = val_to_id.find(target + v);
                if (it2 != val_to_id.end()) { out = {'-', it2->second, vid}; return true; }
            }
            if (v >= 2 && target % v == 0) {
                auto it2 = val_to_id.find(target / v);
                if (it2 != val_to_id.end()) { out = {'*', vid, it2->second}; return true; }
            }
            if (v >= 2 && target <= vlim / v) {
                auto it2 = val_to_id.find(target * v);
                if (it2 != val_to_id.end()) { out = {'/', it2->second, vid}; return true; }
            }
        }
        return false;
    }

    struct TwoStep {
        u64 u_val;
        char op;
        bool u_left;
        int vid;
    };

    bool find_two_step(u64 target, TwoStep& out) const {
        for (const auto& kv : val_to_id) {
            u64 v = kv.first;
            int vid = kv.second;
            if (target > v && one_step.count(target - v)) { out = {target - v, '+', true, vid}; return true; }
            if (target <= vlim - v && one_step.count(target + v)) { out = {target + v, '-', true, vid}; return true; }
            if (v > target && one_step.count(v - target)) { out = {v - target, '-', false, vid}; return true; }
            if (v >= 2 && target % v == 0 && one_step.count(target / v)) { out = {target / v, '*', true, vid}; return true; }
            if (v >= 2 && target <= vlim / v && one_step.count(target * v)) { out = {target * v, '/', true, vid}; return true; }
        }
        return false;
    }

    int realize_two_step(const TwoStep& ts) {
        int uid = val_to_id.count(ts.u_val) ? val_to_id[ts.u_val] : add_op(one_step[ts.u_val].op, one_step[ts.u_val].l, one_step[ts.u_val].r);
        return ts.u_left ? add_op(ts.op, uid, ts.vid) : add_op(ts.op, ts.vid, uid);
    }

    bool find_three_step(u64 target, u64& out_u, char& out_op, bool& out_u_left, int& out_vid, TwoStep& out_ts) const {
        for (const auto& kv : val_to_id) {
            u64 v = kv.first;
            int vid = kv.second;
            if (target > v && find_two_step(target - v, out_ts)) { out_u = target - v; out_op = '+'; out_u_left = true; out_vid = vid; return true; }
            if (target <= vlim - v && find_two_step(target + v, out_ts)) { out_u = target + v; out_op = '-'; out_u_left = true; out_vid = vid; return true; }
            if (v > target && find_two_step(v - target, out_ts)) { out_u = v - target; out_op = '-'; out_u_left = false; out_vid = vid; return true; }
            if (v >= 2 && target % v == 0 && find_two_step(target / v, out_ts)) { out_u = target / v; out_op = '*'; out_u_left = true; out_vid = vid; return true; }
            if (v >= 2 && target <= vlim / v && find_two_step(target * v, out_ts)) { out_u = target * v; out_op = '/'; out_u_left = true; out_vid = vid; return true; }
        }
        return false;
    }
};

struct SmallEntry {
    int cost;
    char op;
    u64 a, b;
};

static unordered_map<u64, SmallEntry> build_small_table(const vector<u64>& starts, u64 vlim, u64 limit = 65536, int max_steps = 6) {
    unordered_map<u64, SmallEntry> table;
    vector<u64> frontier;
    for (u64 v : starts) {
        if (v <= limit && !table.count(v)) {
            table[v] = {0, 0, 0, 0};
            frontier.push_back(v);
        }
    }
    if (!table.count(1)) {
        table[1] = {1, '/', starts[0], starts[0]};
        frontier.push_back(1);
    }
    for (int step = 1; step <= max_steps; step++) {
        vector<u64> all_known;
        all_known.reserve(table.size());
        for (const auto& kv : table) all_known.push_back(kv.first);
        sort(all_known.begin(), all_known.end());
        vector<u64> next_f;
        for (u64 a : frontier) {
            for (u64 b : all_known) {
                if (a + b <= limit && a + b <= vlim && !table.count(a + b)) { table[a + b] = {step, '+', a, b}; next_f.push_back(a + b); }
                if (a > b && !table.count(a - b)) { table[a - b] = {step, '-', a, b}; next_f.push_back(a - b); }
                else if (b > a && !table.count(b - a)) { table[b - a] = {step, '-', b, a}; next_f.push_back(b - a); }
                if (a >= 2 && b >= 2 && a <= limit / b && a * b <= vlim && !table.count(a * b)) { table[a * b] = {step, '*', a, b}; next_f.push_back(a * b); }
                if (b >= 2 && a % b == 0 && !table.count(a / b)) { table[a / b] = {step, '/', a, b}; next_f.push_back(a / b); }
                if (a >= 2 && b % a == 0 && !table.count(b / a)) { table[b / a] = {step, '/', b, a}; next_f.push_back(b / a); }
                if (table.size() >= limit) break;
            }
            if (table.size() >= limit) break;
        }
        if (next_f.empty() || table.size() >= limit) break;
        sort(next_f.begin(), next_f.end());
        if (next_f.size() > 800) next_f.resize(800);
        frontier.swap(next_f);
    }
    return table;
}

static vector<Instr> compile_dag_smart(const vector<u64>& starts, const DAG& dag, const vector<u64>& targets, int num_regs) {
    unordered_set<u64> target_set(targets.begin(), targets.end());
    vector<bool> needed(dag.nodes.size(), false);
    vector<int> st;
    for (u64 t : target_set) st.push_back(dag.val_to_id.at(t));
    while (!st.empty()) {
        int nid = st.back(); st.pop_back();
        if (needed[nid]) continue;
        needed[nid] = true;
        if (dag.nodes[nid].op != 0) { st.push_back(dag.nodes[nid].l); st.push_back(dag.nodes[nid].r); }
    }

    int N = (int)dag.nodes.size();
    vector<int> node_to_reg(N, -1), reg_to_node(num_regs, -1);
    for (int i = 0; i < (int)starts.size(); i++) {
        int nid = dag.val_to_id.at(starts[i]);
        if (node_to_reg[nid] == -1) { node_to_reg[nid] = i; reg_to_node[i] = nid; }
    }

    vector<vector<int>> children(N);
    vector<int> in_deg(N, 0), rem_uses(N, 0);
    int op_cnt = 0;
    for (int i = 0; i < N; i++) {
        if (!needed[i] || dag.nodes[i].op == 0) continue;
        op_cnt++;
        int l = dag.nodes[i].l, r = dag.nodes[i].r;
        children[l].push_back(i);
        if (r != l) children[r].push_back(i);
        in_deg[i] = (dag.nodes[l].op != 0 ? 1 : 0) + (r != l && dag.nodes[r].op != 0 ? 1 : 0);
        rem_uses[l]++; rem_uses[r]++;
    }
    if (op_cnt == 0) return {};

    vector<int> ready;
    for (int i = 0; i < N; i++) if (needed[i] && dag.nodes[i].op != 0 && in_deg[i] == 0) ready.push_back(i);

    vector<int> schedule;
    schedule.reserve(op_cnt);
    while (!ready.empty()) {
        int best_i = 0;
        long long best_sc = -1e18;
        for (int idx = 0; idx < (int)ready.size(); idx++) {
            int nid = ready[idx];
            int l = dag.nodes[nid].l, r = dag.nodes[nid].r;
            int freed = (rem_uses[l] == 1 ? 1 : 0) + ((r != l && rem_uses[r] == 1) || (r == l && rem_uses[l] == 2) ? 1 : 0);
            long long sc = (long long)freed * 100000LL - nid;
            if (sc > best_sc) { best_sc = sc; best_i = idx; }
        }
        int nid = ready[best_i];
        ready[best_i] = ready.back(); ready.pop_back();
        schedule.push_back(nid);
        int l = dag.nodes[nid].l, r = dag.nodes[nid].r;
        rem_uses[l]--; rem_uses[r]--;
        for (int ch : children[nid]) if (--in_deg[ch] == 0) ready.push_back(ch);
    }

    vector<vector<int>> use_pos(N);
    for (int pos = 0; pos < (int)schedule.size(); pos++) {
        int nid = schedule[pos];
        use_pos[dag.nodes[nid].l].push_back(pos);
        if (dag.nodes[nid].r != dag.nodes[nid].l) use_pos[dag.nodes[nid].r].push_back(pos);
    }
    vector<int> ptr(N, 0);
    auto next_use = [&](int nid, int after_pos) -> int {
        auto& lst = use_pos[nid];
        int& p = ptr[nid];
        while (p < (int)lst.size() && lst[p] <= after_pos) p++;
        return p < (int)lst.size() ? lst[p] : 1000000000;
    };

    vector<Instr> prog;
    auto alloc_reg = [&](int pos, int prot1, int prot2) -> int {
        for (int i = 0; i < num_regs; i++) if (reg_to_node[i] == -1) return i;
        int best_r = -1, best_nu = -1;
        for (int i = 0; i < num_regs; i++) {
            int rn = reg_to_node[i];
            if (rn == prot1 || rn == prot2) continue;
            int nu = (dag.nodes[rn].op == 0) ? -1 : next_use(rn, pos);
            if (nu > best_nu) { best_nu = nu; best_r = i; }
        }
        if (best_r == -1) {
            for (int i = 0; i < num_regs; i++) if (reg_to_node[i] != prot1 && reg_to_node[i] != prot2) return i;
            return 0;
        }
        return best_r;
    };

    auto ensure_in_reg = [&](auto& self, int nid, int pos, int prot) -> int {
        if (node_to_reg[nid] != -1) return node_to_reg[nid];
        int l = dag.nodes[nid].l, r = dag.nodes[nid].r;
        int rl = self(self, l, pos, r);
        int rr = self(self, r, pos, l);
        int dst = alloc_reg(pos, l, r);
        prog.push_back({dag.nodes[nid].op, rl, rr, dst});
        int old = reg_to_node[dst];
        if (old != -1) node_to_reg[old] = -1;
        reg_to_node[dst] = nid;
        node_to_reg[nid] = dst;
        return dst;
    };

    for (int pos = 0; pos < (int)schedule.size(); pos++) {
        int nid = schedule[pos];
        int l = dag.nodes[nid].l, r = dag.nodes[nid].r;
        int rl = ensure_in_reg(ensure_in_reg, l, pos, r);
        int rr = ensure_in_reg(ensure_in_reg, r, pos, l);
        bool l_dead = next_use(l, pos) >= 1000000000 && dag.nodes[l].op != 0;
        bool r_dead = next_use(r, pos) >= 1000000000 && dag.nodes[r].op != 0;
        int dst = l_dead ? rl : (r_dead ? rr : alloc_reg(pos, l, r));
        prog.push_back({dag.nodes[nid].op, rl, rr, dst});
        if (l_dead && l != nid && reg_to_node[rl] == l) { reg_to_node[rl] = -1; node_to_reg[l] = -1; }
        if (r_dead && r != nid && reg_to_node[rr] == r) { reg_to_node[rr] = -1; node_to_reg[r] = -1; }
        int old = reg_to_node[dst];
        if (old != -1) node_to_reg[old] = -1;
        reg_to_node[dst] = nid;
        node_to_reg[nid] = dst;
    }
    return prog;
}

static DAG program_to_dag(const vector<u64>& starts, u64 vlim, int n_regs, const vector<Instr>& prog) {
    DAG dag(starts, vlim);
    vector<u64> regs(n_regs, 0);
    for (int i = 0; i < (int)starts.size(); i++) regs[i] = starts[i];
    for (const auto& ins : prog) {
        u64 a = regs[ins.s1], b = regs[ins.s2], res = 0;
        if (ins.op == '+') res = a + b;
        else if (ins.op == '-') res = a - b;
        else if (ins.op == '*') res = a * b;
        else res = a / b;
        regs[ins.dst] = res;
        if (!dag.val_to_id.count(res)) dag.add_op(ins.op, dag.val_to_id[a], dag.val_to_id[b]);
    }
    return dag;
}

static int get_needed_op_count(const DAG& dag, const vector<u64>& targets) {
    vector<bool> need(dag.nodes.size(), false);
    vector<int> st;
    for (u64 t : targets) st.push_back(dag.val_to_id.at(t));
    int cnt = 0;
    while (!st.empty()) {
        int nid = st.back(); st.pop_back();
        if (need[nid]) continue;
        need[nid] = true;
        if (dag.nodes[nid].op != 0) {
            cnt++;
            st.push_back(dag.nodes[nid].l);
            st.push_back(dag.nodes[nid].r);
        }
    }
    return cnt;
}

static DAG optimize_dag_intermediate(const vector<u64>& starts, const DAG& dag, const vector<u64>& targets) {
    unordered_set<u64> target_set(targets.begin(), targets.end());
    vector<bool> needed(dag.nodes.size(), false);
    vector<int> st;
    for (u64 t : target_set) st.push_back(dag.val_to_id.at(t));
    while (!st.empty()) {
        int nid = st.back(); st.pop_back();
        if (needed[nid]) continue;
        needed[nid] = true;
        if (dag.nodes[nid].op != 0) { st.push_back(dag.nodes[nid].l); st.push_back(dag.nodes[nid].r); }
    }

    vector<int> old_to_new(dag.nodes.size(), -1);
    vector<DAGNode> nodes;
    for (int i = 0; i < (int)dag.nodes.size(); i++) {
        if (!needed[i]) continue;
        old_to_new[i] = (int)nodes.size();
        if (dag.nodes[i].op == 0) nodes.push_back({dag.nodes[i].val, 0, -1, -1});
        else nodes.push_back({dag.nodes[i].val, dag.nodes[i].op, old_to_new[dag.nodes[i].l], old_to_new[dag.nodes[i].r]});
    }
    int N = (int)nodes.size();
    if (N <= (int)starts.size() + 2) return dag;

    vector<vector<int>> children(N);
    unordered_map<u64, int> val_to_idx;
    for (int i = 0; i < N; i++) {
        val_to_idx[nodes[i].val] = i;
        if (nodes[i].op != 0) {
            children[nodes[i].l].push_back(i);
            if (nodes[i].r != nodes[i].l) children[nodes[i].r].push_back(i);
        }
    }

    for (int pass = 0; pass < 2; pass++) {
        bool changed = false;
        for (int i = 0; i < N; i++) {
            if (nodes[i].op == 0) continue;
            int l = nodes[i].l, r = nodes[i].r;
            bool l_excl = (nodes[l].op != 0 && children[l].size() == 1);
            bool r_excl = (nodes[r].op != 0 && children[r].size() == 1);
            if (!l_excl && !r_excl) continue;

            vector<bool> desc(N, false);
            vector<int> q = {i};
            desc[i] = true;
            while (!q.empty()) {
                int u = q.back(); q.pop_back();
                for (int ch : children[u]) if (!desc[ch]) { desc[ch] = true; q.push_back(ch); }
            }

            u64 val = nodes[i].val;
            char nop = 0; int nl = -1, nr = -1;
            for (int j = 0; j < N; j++) {
                if (desc[j]) continue;
                u64 a = nodes[j].val;
                if (val > a) {
                    auto it = val_to_idx.find(val - a);
                    if (it != val_to_idx.end() && !desc[it->second]) { nop = '+'; nl = j; nr = it->second; break; }
                }
                if (a > val) {
                    auto it = val_to_idx.find(a - val);
                    if (it != val_to_idx.end() && !desc[it->second]) { nop = '-'; nl = j; nr = it->second; break; }
                }
                if (val <= dag.vlim - a) {
                    auto it = val_to_idx.find(val + a);
                    if (it != val_to_idx.end() && !desc[it->second]) { nop = '-'; nl = it->second; nr = j; break; }
                }
                if (a >= 2 && val % a == 0) {
                    auto it = val_to_idx.find(val / a);
                    if (it != val_to_idx.end() && !desc[it->second]) { nop = '*'; nl = j; nr = it->second; break; }
                }
                if (a >= 2 && val <= dag.vlim / a) {
                    auto it = val_to_idx.find(val * a);
                    if (it != val_to_idx.end() && !desc[it->second]) { nop = '/'; nl = it->second; nr = j; break; }
                }
            }
            if (nop != 0 && !(nl == l && nr == r && nop == nodes[i].op)) {
                auto& cl = children[l]; cl.erase(remove(cl.begin(), cl.end(), i), cl.end());
                if (r != l) { auto& cr = children[r]; cr.erase(remove(cr.begin(), cr.end(), i), cr.end()); }
                nodes[i] = {val, nop, nl, nr};
                children[nl].push_back(i);
                if (nr != nl) children[nr].push_back(i);
                changed = true;
            }
        }
        if (!changed) break;
    }

    vector<int> in_deg(N, 0), ready;
    for (int i = 0; i < N; i++) {
        if (nodes[i].op != 0) in_deg[i] = (nodes[i].l == nodes[i].r) ? 1 : 2;
        else ready.push_back(i);
    }
    DAG new_dag(starts, dag.vlim);
    vector<bool> done(N, false);
    for (int i = 0; i < N; i++) {
        if (nodes[i].op == 0) {
            done[i] = true;
            for (int ch : children[i]) if (--in_deg[ch] == 0) ready.push_back(ch);
        }
    }
    size_t head = 0;
    while (head < ready.size()) {
        int i = ready[head++];
        if (done[i]) continue;
        done[i] = true;
        if (nodes[i].op != 0) {
            u64 av = nodes[nodes[i].l].val, bv = nodes[nodes[i].r].val;
            new_dag.add_op(nodes[i].op, new_dag.val_to_id.at(av), new_dag.val_to_id.at(bv));
        }
        for (int ch : children[i]) if (--in_deg[ch] == 0) ready.push_back(ch);
    }
    return new_dag;
}

struct PlanNode {
    int kind;
    u64 val;
    u64 aux;
    char op;
    OneStepEntry one;
    int c1, c2;
};

static int solve_target_cpp(DAG& dag, u64 target, const unordered_map<u64, SmallEntry>& small_table,
                            const vector<u64>& extra_divs, double log_weight, int budget_limit, int top_k) {
    if (dag.val_to_id.count(target)) return dag.val_to_id[target];
    OneStepEntry oe;
    if (dag.find_one_step(target, oe)) return dag.add_op(oe.op, oe.l, oe.r);
    DAG::TwoStep ts;
    if (dag.find_two_step(target, ts)) return dag.realize_two_step(ts);
    u64 u3; char op3; bool ul3; int vid3; DAG::TwoStep ts3;
    if (dag.find_three_step(target, u3, op3, ul3, vid3, ts3)) {
        int uid3 = dag.realize_two_step(ts3);
        return ul3 ? dag.add_op(op3, uid3, vid3) : dag.add_op(op3, vid3, uid3);
    }

    vector<u64> all_vals;
    all_vals.reserve(dag.val_to_id.size());
    for (const auto& kv : dag.val_to_id) all_vals.push_back(kv.first);
    sort(all_vals.begin(), all_vals.end());

    vector<u64> divs;
    for (u64 v : all_vals) if (v >= 2) divs.push_back(v);
    if (divs.size() > 90) {
        vector<u64> sub;
        for (int i = 0; i < 25; i++) sub.push_back(divs[i]);
        int step = max(1, (int)divs.size() / 40);
        for (int i = 25; i < (int)divs.size() - 25; i += step) sub.push_back(divs[i]);
        for (int i = (int)divs.size() - 25; i < (int)divs.size(); i++) sub.push_back(divs[i]);
        sort(sub.begin(), sub.end());
        sub.erase(unique(sub.begin(), sub.end()), sub.end());
        divs.swap(sub);
    }

    vector<u64> one_divs;
    for (const auto& kv : dag.one_step) if (kv.first >= 100) one_divs.push_back(kv.first);
    sort(one_divs.rbegin(), one_divs.rend());
    if (one_divs.size() > 200) one_divs.resize(200);

    auto est_cost = [&](u64 x) -> int {
        if (dag.val_to_id.count(x)) return 0;
        auto it = small_table.find(x);
        if (it != small_table.end()) return it->second.cost;
        int bl = 64 - __builtin_clzll(x);
        if (log_weight <= 0.0) return bl + __builtin_popcountll(x);
        return max(3, (int)(bl * log_weight));
    };

    vector<PlanNode> pool;
    unordered_map<u64, pair<int, int>> memo;
    int budget = budget_limit;

    struct Cand {
        int est, kind;
        u64 a, b;
        char op;
        int dc;
    };

    auto rec = [&](auto& self, u64 x, int depth) -> pair<int, int> {
        if (dag.val_to_id.count(x)) { int id = (int)pool.size(); pool.push_back({0, x, 0, 0, {}, -1, -1}); return {0, id}; }
        auto sit = small_table.find(x);
        if (sit != small_table.end() && sit->second.cost <= 6) { int id = (int)pool.size(); pool.push_back({1, x, 0, 0, {}, -1, -1}); return {sit->second.cost, id}; }
        auto mit = memo.find(x);
        if (mit != memo.end()) return mit->second;
        OneStepEntry ox;
        if (dag.find_one_step(x, ox)) { int id = (int)pool.size(); pool.push_back({2, x, 0, 0, ox, -1, -1}); return {1, id}; }
        int bin_c = (64 - __builtin_clzll(x)) + __builtin_popcountll(x);
        if (depth <= 0 || x <= 8 || budget <= 0) { int id = (int)pool.size(); pool.push_back({3, x, 0, 0, {}, -1, -1}); return {bin_c, id}; }
        budget--;

        int best_c = bin_c + 1;
        int best_id = (int)pool.size(); pool.push_back({3, x, 0, 0, {}, -1, -1});

        vector<Cand> cands;
        auto it_l = lower_bound(all_vals.begin(), all_vals.end(), x);
        int pos = (int)(it_l - all_vals.begin());
        for (int idx = max(0, pos - 3); idx < min((int)all_vals.size(), pos + 3); idx++) {
            u64 v = all_vals[idx];
            if (v == x) continue;
            u64 diff = x > v ? x - v : v - x;
            if (diff < x / 2) cands.push_back({1 + est_cost(diff), 0, v, diff, x > v ? '+' : '-', 0});
        }
        for (u64 f : get_factors(x)) {
            u64 q = x / f;
            int fc = dag.val_to_id.count(f) ? 0 : (small_table.count(f) ? small_table.at(f).cost : (64 - __builtin_clzll(f)) + __builtin_popcountll(f));
            cands.push_back({1 + fc + est_cost(q), 1, q, f, '*', 0});
        }
        if (x > 100000ULL && depth >= 15) {
            for (u64 k : {1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 6ULL, 8ULL, 10ULL, 12ULL, 16ULL}) {
                int kc = dag.val_to_id.count(k) ? 0 : (small_table.count(k) ? small_table.at(k).cost : 4);
                if (x > k + 10) {
                    for (u64 f : get_factors(x - k)) {
                        if (f >= 7) {
                            u64 q = (x - k) / f;
                            int fc = dag.val_to_id.count(f) ? 0 : (small_table.count(f) ? small_table.at(f).cost : (64 - __builtin_clzll(f)) + __builtin_popcountll(f));
                            cands.push_back({2 + fc + kc + est_cost(q), 4, q, f, '+', (int)k});
                        }
                    }
                }
                if (x <= dag.vlim - k) {
                    for (u64 f : get_factors(x + k)) {
                        if (f >= 7) {
                            u64 q = (x + k) / f;
                            int fc = dag.val_to_id.count(f) ? 0 : (small_table.count(f) ? small_table.at(f).cost : (64 - __builtin_clzll(f)) + __builtin_popcountll(f));
                            cands.push_back({2 + fc + kc + est_cost(q), 4, q, f, '-', (int)k});
                        }
                    }
                }
            }
        }
        for (u64 g : extra_divs) {
            if (g >= 2 && g < x && x % g == 0) {
                u64 q = x / g;
                int gc = dag.val_to_id.count(g) ? 0 : (small_table.count(g) ? small_table.at(g).cost : (64 - __builtin_clzll(g)));
                cands.push_back({1 + gc + est_cost(q), 1, q, g, '*', 0});
            }
        }
        for (u64 d : divs) {
            if (d > x && d - x > x) continue;
            u64 q = x / d, r = x % d;
            if (r == 0) { if (q >= 1) cands.push_back({1 + est_cost(q), 2, q, d, '*', 0}); }
            else {
                if (q >= 1) cands.push_back({2 + est_cost(q) + est_cost(r), 3, q, d, '+', 0});
                u64 r2 = d - r;
                if ((u128)(q + 1) * d <= dag.vlim) cands.push_back({2 + est_cost(q + 1) + est_cost(r2), 3, q + 1, d, '-', 0});
            }
        }
        for (u64 d : one_divs) {
            if (d > x && d - x > x) continue;
            u64 q = x / d, r = x % d;
            if (r == 0) { if (q >= 1) cands.push_back({2 + est_cost(q), 2, q, d, '*', 1}); }
            else {
                if (q >= 1) cands.push_back({3 + est_cost(q) + est_cost(r), 3, q, d, '+', 1});
            }
        }

        sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.est < b.est; });
        int lim = min((int)cands.size(), top_k);
        for (int i = 0; i < lim; i++) {
            const auto& c = cands[i];
            if (c.kind == 0) {
                auto sub = self(self, c.b, depth - 1);
                if (sub.first + 1 < best_c) { best_c = sub.first + 1; best_id = (int)pool.size(); pool.push_back({4, c.a, 0, c.op, {}, sub.second, -1}); }
            } else if (c.kind == 1) {
                auto sub = self(self, c.a, depth - 1);
                int fc = dag.val_to_id.count(c.b) ? 0 : (small_table.count(c.b) ? small_table.at(c.b).cost : (64 - __builtin_clzll(c.b)) + __builtin_popcountll(c.b));
                if (sub.first + fc + 1 < best_c) { best_c = sub.first + fc + 1; best_id = (int)pool.size(); pool.push_back({5, c.b, 0, '*', {}, sub.second, -1}); }
            } else if (c.kind == 2) {
                if (c.a == x) continue;
                auto sub = self(self, c.a, depth - 1);
                if (sub.first + 1 + c.dc < best_c) { best_c = sub.first + 1 + c.dc; best_id = (int)pool.size(); pool.push_back({6, c.b, 0, '*', {}, sub.second, -1}); }
            } else if (c.kind == 4) {
                if (c.a == x) continue;
                auto sub = self(self, c.a, depth - 1);
                int fc = dag.val_to_id.count(c.b) ? 0 : (small_table.count(c.b) ? small_table.at(c.b).cost : (64 - __builtin_clzll(c.b)) + __builtin_popcountll(c.b));
                int kc = dag.val_to_id.count((u64)c.dc) ? 0 : (small_table.count((u64)c.dc) ? small_table.at((u64)c.dc).cost : 4);
                if (sub.first + fc + kc + 2 < best_c) { best_c = sub.first + fc + kc + 2; best_id = (int)pool.size(); pool.push_back({8, c.b, (u64)c.dc, c.op, {}, sub.second, -1}); }
            } else {
                if (c.a == x) continue;
                u64 rem = (c.op == '+') ? (x % c.b) : (c.b - (x % c.b));
                auto sq = self(self, c.a, depth - 1);
                auto sr = self(self, rem, depth - 2);
                if (sq.first + sr.first + 2 + c.dc < best_c) { best_c = sq.first + sr.first + 2 + c.dc; best_id = (int)pool.size(); pool.push_back({7, c.b, 0, c.op, {}, sq.second, sr.second}); }
            }
        }
        memo[x] = {best_c, best_id};
        return {best_c, best_id};
    };

    auto res = rec(rec, target, 18);

    auto realize_small = [&](auto& self, u64 x) -> int {
        auto it = dag.val_to_id.find(x);
        if (it != dag.val_to_id.end()) return it->second;
        auto sit = small_table.find(x);
        if (sit != small_table.end() && sit->second.op != 0) {
            int ia = self(self, sit->second.a), ib = self(self, sit->second.b);
            return dag.add_op(sit->second.op, ia, ib);
        }
        return dag.ensure_binary(x);
    };

    auto realize = [&](auto& self, int pid) -> int {
        const PlanNode& pn = pool[pid];
        if (pn.kind == 0) return dag.val_to_id.at(pn.val);
        if (pn.kind == 1 || pn.kind == 3) return realize_small(realize_small, pn.val);
        if (pn.kind == 2) return dag.add_op(pn.one.op, pn.one.l, pn.one.r);
        if (pn.kind == 4) { int did = self(self, pn.c1); return dag.add_op(pn.op, dag.val_to_id.at(pn.val), did); }
        if (pn.kind == 5) { int qid = self(self, pn.c1); int fid = realize_small(realize_small, pn.val); return dag.add_op('*', qid, fid); }
        if (pn.kind == 6) {
            int qid = self(self, pn.c1);
            int did = dag.val_to_id.count(pn.val) ? dag.val_to_id[pn.val] : dag.add_op(dag.one_step[pn.val].op, dag.one_step[pn.val].l, dag.one_step[pn.val].r);
            return dag.add_op('*', qid, did);
        }
        if (pn.kind == 8) {
            int qid = self(self, pn.c1);
            int fid = realize_small(realize_small, pn.val);
            int prod = dag.add_op('*', qid, fid);
            int kid = realize_small(realize_small, pn.aux);
            return dag.add_op(pn.op, prod, kid);
        }
        int qid = self(self, pn.c1);
        int did = dag.val_to_id.count(pn.val) ? dag.val_to_id[pn.val] : dag.add_op(dag.one_step[pn.val].op, dag.one_step[pn.val].l, dag.one_step[pn.val].r);
        int prod = dag.add_op('*', qid, did);
        int rid = self(self, pn.c2);
        return dag.add_op(pn.op, prod, rid);
    };

    return realize(realize, res.second);
}

static DAG lns_multipass_cpp(const vector<u64>& starts, DAG cur_dag, const vector<u64>& targets,
                             const unordered_map<u64, SmallEntry>& small_table, const vector<u64>& extra_divs) {
    unordered_set<u64> target_set(targets.begin(), targets.end());
    cur_dag = optimize_dag_intermediate(starts, cur_dag, targets);
    int best_cnt = get_needed_op_count(cur_dag, targets);
    vector<u64> ut(target_set.begin(), target_set.end());

    // 1. Single-target LNS
    for (int pass = 0; pass < 3; pass++) {
        bool improved = false;
        if (pass == 0) sort(ut.begin(), ut.end());
        else if (pass == 1) sort(ut.rbegin(), ut.rend());
        else { mt19937 rng(pass * 1337); shuffle(ut.begin(), ut.end(), rng); }

        for (u64 t : ut) {
            int tid = cur_dag.val_to_id.at(t);
            if (cur_dag.nodes[tid].op == 0) continue;

            int CN = (int)cur_dag.nodes.size();
            vector<bool> needed_all(CN, false);
            {
                vector<int> st;
                for (u64 ot : target_set) st.push_back(cur_dag.val_to_id.at(ot));
                while (!st.empty()) {
                    int nid = st.back(); st.pop_back();
                    if (needed_all[nid]) continue;
                    needed_all[nid] = true;
                    if (cur_dag.nodes[nid].op != 0) { st.push_back(cur_dag.nodes[nid].l); st.push_back(cur_dag.nodes[nid].r); }
                }
            }

            vector<vector<int>> ch(CN);
            for (int i = 0; i < CN; i++) {
                if (needed_all[i] && cur_dag.nodes[i].op != 0) {
                    ch[cur_dag.nodes[i].l].push_back(i);
                    if (cur_dag.nodes[i].r != cur_dag.nodes[i].l) ch[cur_dag.nodes[i].r].push_back(i);
                }
            }

            // Descendants of tid within needed_all
            vector<bool> desc(CN, false);
            {
                vector<int> q = {tid};
                desc[tid] = true;
                while (!q.empty()) {
                    int u = q.back(); q.pop_back();
                    for (int c : ch[u]) if (!desc[c]) { desc[c] = true; q.push_back(c); }
                }
            }

            // Keep all ancestors of non-descendant targets AND non-descendant parents of (desc != tid)
            vector<bool> keep_base(CN, false);
            {
                vector<int> st;
                for (u64 ot : target_set) {
                    int oid = cur_dag.val_to_id.at(ot);
                    if (!desc[oid]) st.push_back(oid);
                }
                for (int i = 0; i < CN; i++) {
                    if (desc[i] && i != tid && cur_dag.nodes[i].op != 0) {
                        int l = cur_dag.nodes[i].l, r = cur_dag.nodes[i].r;
                        if (!desc[l]) st.push_back(l);
                        if (!desc[r]) st.push_back(r);
                    }
                }
                while (!st.empty()) {
                    int nid = st.back(); st.pop_back();
                    if (keep_base[nid]) continue;
                    keep_base[nid] = true;
                    if (cur_dag.nodes[nid].op != 0) { st.push_back(cur_dag.nodes[nid].l); st.push_back(cur_dag.nodes[nid].r); }
                }
            }

            DAG red_dag(starts, cur_dag.vlim);
            for (int nid = 0; nid < CN; nid++) {
                if (keep_base[nid] && cur_dag.nodes[nid].op != 0) {
                    u64 av = cur_dag.nodes[cur_dag.nodes[nid].l].val, bv = cur_dag.nodes[cur_dag.nodes[nid].r].val;
                    if (red_dag.val_to_id.count(av) && red_dag.val_to_id.count(bv))
                        red_dag.add_op(cur_dag.nodes[nid].op, red_dag.val_to_id[av], red_dag.val_to_id[bv]);
                }
            }
            solve_target_cpp(red_dag, t, small_table, extra_divs, (pass % 2 == 1) ? 0.5 : 0.0, 600, 5);
            // Re-attach descendants (d != tid) in topological order
            for (int nid = 0; nid < CN; nid++) {
                if (desc[nid] && nid != tid && cur_dag.nodes[nid].op != 0) {
                    u64 av = cur_dag.nodes[cur_dag.nodes[nid].l].val, bv = cur_dag.nodes[cur_dag.nodes[nid].r].val;
                    if (red_dag.val_to_id.count(av) && red_dag.val_to_id.count(bv))
                        red_dag.add_op(cur_dag.nodes[nid].op, red_dag.val_to_id[av], red_dag.val_to_id[bv]);
                }
            }
            bool all_ok = true;
            for (u64 ot : target_set) if (!red_dag.val_to_id.count(ot)) { all_ok = false; break; }
            if (!all_ok) continue;
            int nc = get_needed_op_count(red_dag, targets);
            if (nc < best_cnt) {
                cur_dag = optimize_dag_intermediate(starts, red_dag, targets);
                best_cnt = get_needed_op_count(cur_dag, targets);
                improved = true;
            }
        }
        if (!improved) break;
    }

    // 2. Pair-target Joint LNS (consecutive sorted targets + random pairs)
    sort(ut.begin(), ut.end());
    vector<pair<u64, u64>> pairs;
    for (size_t i = 0; i + 1 < ut.size(); i++) pairs.push_back({ut[i], ut[i + 1]});
    mt19937 rng_p(999);
    for (int k = 0; k < 15 && ut.size() >= 2; k++) {
        int a = rng_p() % ut.size(), b = rng_p() % ut.size();
        if (a != b) pairs.push_back({ut[a], ut[b]});
    }
    for (auto [t1, t2] : pairs) {
        int id1 = cur_dag.val_to_id.at(t1), id2 = cur_dag.val_to_id.at(t2);
        if (cur_dag.nodes[id1].op == 0 || cur_dag.nodes[id2].op == 0) continue;
        vector<bool> other_need(cur_dag.nodes.size(), false);
        vector<int> st;
        for (u64 ot : target_set) if (ot != t1 && ot != t2) st.push_back(cur_dag.val_to_id.at(ot));
        while (!st.empty()) {
            int nid = st.back(); st.pop_back();
            if (other_need[nid]) continue;
            other_need[nid] = true;
            if (cur_dag.nodes[nid].op != 0) { st.push_back(cur_dag.nodes[nid].l); st.push_back(cur_dag.nodes[nid].r); }
        }
        if (other_need[id1] || other_need[id2]) continue;

        for (int ord = 0; ord < 2; ord++) {
            DAG red_dag(starts, cur_dag.vlim);
            for (int nid = 0; nid < (int)cur_dag.nodes.size(); nid++) {
                if (other_need[nid] && cur_dag.nodes[nid].op != 0) {
                    u64 av = cur_dag.nodes[cur_dag.nodes[nid].l].val, bv = cur_dag.nodes[cur_dag.nodes[nid].r].val;
                    if (red_dag.val_to_id.count(av) && red_dag.val_to_id.count(bv))
                        red_dag.add_op(cur_dag.nodes[nid].op, red_dag.val_to_id[av], red_dag.val_to_id[bv]);
                }
            }
            if (ord == 0) {
                solve_target_cpp(red_dag, t1, small_table, extra_divs, 0.0, 500, 5);
                solve_target_cpp(red_dag, t2, small_table, extra_divs, 0.0, 500, 5);
            } else {
                solve_target_cpp(red_dag, t2, small_table, extra_divs, 0.5, 500, 5);
                solve_target_cpp(red_dag, t1, small_table, extra_divs, 0.5, 500, 5);
            }
            int nc = get_needed_op_count(red_dag, targets);
            if (nc < best_cnt) {
                cur_dag = optimize_dag_intermediate(starts, red_dag, targets);
                best_cnt = get_needed_op_count(cur_dag, targets);
                break;
            }
        }
    }
    return cur_dag;
}

static vector<Instr> solve_puzzle_cpp(const Puzzle& puz) {
    vector<Instr> best_prog = puz.warm_prog;
    unordered_set<u64> tset(puz.targets.begin(), puz.targets.end());
    if ((int)best_prog.size() <= (int)tset.size() + 2) return best_prog;

    auto small_table = build_small_table(puz.starts, puz.vlim, 65536, 6);

    vector<u64> ut(tset.begin(), tset.end());
    sort(ut.begin(), ut.end());
    set<u64> gcds;
    for (int i = 0; i < (int)ut.size(); i++) {
        for (int j = i + 1; j < (int)ut.size(); j++) {
            u64 g = gcd64(ut[i], ut[j]);
            if (g >= 100) gcds.insert(g);
        }
    }
    vector<u64> extra_divs(gcds.rbegin(), gcds.rend());
    if (extra_divs.size() > 15) extra_divs.resize(15);

    {
        DAG wdag = program_to_dag(puz.starts, puz.vlim, puz.n_regs, puz.warm_prog);
        DAG ldag = lns_multipass_cpp(puz.starts, wdag, puz.targets, small_table, extra_divs);
        auto prog = compile_dag_smart(puz.starts, ldag, puz.targets, puz.n_regs);
        if (prog.size() < best_prog.size() && validate_prog(puz, prog)) best_prog.swap(prog);
    }

    static const double weights[] = {0.0, 0.35, 0.45, 0.55, 0.65};
    mt19937 rng(202617);
    int n_restarts = (best_prog.size() > 140) ? 25 : 8;
    for (int r = 0; r < n_restarts; r++) {
        double lw = weights[r % 5];
        DAG dag(puz.starts, puz.vlim);
        dag.ensure_one();
        if (!dag.val_to_id.count(2) && 2 <= puz.vlim) dag.add_op('+', dag.val_to_id[1], dag.val_to_id[1]);

        vector<int> base_ids;
        for (u64 s : puz.starts) if (s >= 2 && dag.val_to_id.count(s)) base_ids.push_back(dag.val_to_id[s]);
        sort(base_ids.begin(), base_ids.end());
        base_ids.erase(unique(base_ids.begin(), base_ids.end()), base_ids.end());

        if (!base_ids.empty()) {
            if (r % 3 != 2 && base_ids.size() <= 5) {
                for (int i = 0; i < (int)base_ids.size(); i++) {
                    for (int j = i; j < (int)base_ids.size(); j++) {
                        u64 a = dag.nodes[base_ids[i]].val, b = dag.nodes[base_ids[j]].val;
                        if (a <= puz.vlim / b) dag.add_op('*', base_ids[i], base_ids[j]);
                    }
                }
            }
            int cur = *max_element(base_ids.begin(), base_ids.end(), [&](int a, int b) { return dag.nodes[a].val < dag.nodes[b].val; });
            for (int k = 0; k < 4; k++) {
                u64 v = dag.nodes[cur].val;
                if (v <= puz.vlim / v) cur = dag.add_op('*', cur, cur);
                else break;
            }
        }
        if (dag.val_to_id.count(2)) {
            for (u64 p : {4ULL, 16ULL, 256ULL, 65536ULL}) {
                if (p <= puz.vlim && !dag.val_to_id.count(p)) {
                    u64 prev = (u64)sqrt((double)p);
                    if (dag.val_to_id.count(prev)) dag.add_op('*', dag.val_to_id[prev], dag.val_to_id[prev]);
                }
            }
        }

        vector<u64> rem = ut;
        bool use_nearest = (r % 4 == 2);
        if (r == 0) {}
        else if (r == 1) reverse(rem.begin(), rem.end());
        else shuffle(rem.begin(), rem.end(), rng);

        while (!rem.empty()) {
            bool progressed = false;
            for (int i = 0; i < (int)rem.size(); i++) {
                OneStepEntry oe; DAG::TwoStep ts;
                if (dag.val_to_id.count(rem[i]) || dag.find_one_step(rem[i], oe) || dag.find_two_step(rem[i], ts)) {
                    solve_target_cpp(dag, rem[i], small_table, extra_divs, lw, 800, 6);
                    rem.erase(rem.begin() + i);
                    progressed = true;
                    break;
                }
            }
            if (!progressed) {
                int pick_i = 0;
                if (use_nearest && rem.size() > 1) {
                    u64 best_d = ~0ULL;
                    for (int i = 0; i < (int)rem.size(); i++) {
                        for (const auto& kv : dag.val_to_id) {
                            u64 d = rem[i] > kv.first ? rem[i] - kv.first : kv.first - rem[i];
                            if (d < best_d) { best_d = d; pick_i = i; }
                        }
                    }
                }
                u64 t = rem[pick_i]; rem.erase(rem.begin() + pick_i);
                solve_target_cpp(dag, t, small_table, extra_divs, lw, 800, 6);
            }
        }

        dag = lns_multipass_cpp(puz.starts, dag, puz.targets, small_table, extra_divs);
        auto prog = compile_dag_smart(puz.starts, dag, puz.targets, puz.n_regs);
        if (prog.size() < best_prog.size() && validate_prog(puz, prog)) best_prog.swap(prog);
    }

    return best_prog;
}

static vector<u64> parse_u64_list(const string& s) {
    vector<u64> out;
    u64 cur = 0; bool in_num = false;
    for (char c : s) {
        if (c >= '0' && c <= '9') { cur = cur * 10 + (c - '0'); in_num = true; }
        else if (in_num) { out.push_back(cur); cur = 0; in_num = false; }
    }
    if (in_num) out.push_back(cur);
    return out;
}

static vector<Instr> parse_prog(const string& s) {
    vector<Instr> out;
    int idx = 0, n = (int)s.size();
    while (idx < n) {
        if (s[idx] == '+' || s[idx] == '-' || s[idx] == '*' || s[idx] == '/') {
            char op = s[idx++];
            int nums[3] = {0, 0, 0}, k = 0;
            while (idx < n && k < 3) {
                if (s[idx] >= '0' && s[idx] <= '9') {
                    int v = 0;
                    while (idx < n && s[idx] >= '0' && s[idx] <= '9') { v = v * 10 + (s[idx] - '0'); idx++; }
                    nums[k++] = v;
                } else idx++;
            }
            if (k == 3) out.push_back({op, nums[0], nums[1], nums[2]});
        } else idx++;
    }
    return out;
}

static vector<string> parse_csv_line(const string& line) {
    vector<string> fields;
    string cur;
    bool in_q = false;
    for (size_t i = 0; i < line.size(); i++) {
        char c = line[i];
        if (c == '"') {
            if (in_q && i + 1 < line.size() && line[i + 1] == '"') { cur += '"'; i++; }
            else in_q = !in_q;
        } else if (c == ',' && !in_q) {
            fields.push_back(cur); cur.clear();
        } else if (c != '\r') {
            cur += c;
        }
    }
    fields.push_back(cur);
    return fields;
}

int main(int argc, char** argv) {
    string puz_path = argc > 1 ? argv[1] : "puzzles.csv";
    string warm_path = argc > 2 ? argv[2] : "warm.csv";
    string out_path = argc > 3 ? argv[3] : "submission.csv";
    int n_threads = argc > 4 ? stoi(argv[4]) : (int)thread::hardware_concurrency();
    if (n_threads < 1) n_threads = 8;

    ifstream fp(puz_path), fw(warm_path);
    string line;
    getline(fp, line);
    getline(fw, line);

    vector<Puzzle> puzzles;
    while (getline(fp, line)) {
        if (line.empty()) continue;
        auto f = parse_csv_line(line);
        string wline; getline(fw, wline);
        auto wf = parse_csv_line(wline);
        Puzzle p;
        p.id = f[0];
        p.starts = parse_u64_list(f[1]);
        p.targets = parse_u64_list(f[2]);
        p.vlim = stoull(f[3]);
        p.n_regs = stoi(f[4]);
        p.warm_prog = parse_prog(wf[1]);
        puzzles.push_back(move(p));
    }

    cout << "Loaded " << puzzles.size() << " puzzles, running on " << n_threads << " threads..." << endl;
    vector<vector<Instr>> results(puzzles.size());
    atomic<size_t> next_idx{0};
    auto t0 = chrono::steady_clock::now();

    vector<thread> workers;
    for (int t = 0; t < n_threads; t++) {
        workers.emplace_back([&]() {
            while (true) {
                size_t idx = next_idx.fetch_add(1);
                if (idx >= puzzles.size()) break;
                results[idx] = solve_puzzle_cpp(puzzles[idx]);
            }
        });
    }
    for (auto& w : workers) w.join();

    long long total_steps = 0;
    for (const auto& r : results) total_steps += (long long)r.size();
    double secs = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    cout << "Solved " << puzzles.size() << " puzzles in " << secs << "s | total_steps=" << total_steps << endl;

    ofstream fo(out_path);
    fo << "id,program\n";
    for (size_t i = 0; i < puzzles.size(); i++) {
        fo << puzzles[i].id << ",\"[";
        for (size_t j = 0; j < results[i].size(); j++) {
            const auto& ins = results[i][j];
            if (j > 0) fo << ",";
            fo << "[\"\"";
            fo << ins.op << "\"\"," << ins.s1 << "," << ins.s2 << "," << ins.dst << "]";
        }
        fo << "]\"\n";
    }
    return 0;
}
