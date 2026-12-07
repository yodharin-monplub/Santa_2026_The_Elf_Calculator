// Model 48 - sched_v2.cpp: Multi-stage 48-register DAG & ValueSet Scheduler
// Stage 1: Multi-Start Demand-Driven SA + Topological Block-Swap SA + Wide Zobrist-Dedup Beam
// Stage 2: Fixed-Size Lateral Min-Peak ValueSet Walk (adapted from gpjw_engine_ts.hpp)
// Stage 3: Selective 1-op Rematerialization Rescue (when |V| <= cur_best - 2 and peak_live == regs + 1)
//
// Compile:
// /home/ai3/.venv_santa/bin/python -m ziglang c++ -O3 -std=c++20 -march=native Model/model48/sched_v2.cpp -o Other/bin/sched_v2 -lpthread

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <queue>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace std;
using u64 = uint64_t;
using ll = long long;

static inline double now_sec() {
    using clk = chrono::steady_clock;
    static const auto t0 = clk::now();
    return chrono::duration<double>(clk::now() - t0).count();
}

static inline u64 splitmix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Rng {
    u64 s;
    explicit Rng(u64 seed = 88172645463325252ULL) : s(seed ? seed : 0x123456789abcdef0ULL) {}
    inline u64 next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    inline u64 operator()(u64 n) {
        return (u64)(((__uint128_t)next() * n) >> 64);
    }
    inline double u() {
        return (next() >> 11) * 0x1.0p-53;
    }
};

struct PuzzleInput {
    string id;
    u64 L = 0;
    int regs = 48;
    int cur_best = 999999;
    vector<u64> starts;
    vector<u64> targets;
    vector<u64> values;
};

static bool verifyProgram(const PuzzleInput& P, const vector<array<int, 4>>& prog) {
    if (prog.size() > 4096) return false;
    vector<u64> regs(P.regs, 0);
    vector<char> def(P.regs, 0);
    unordered_set<u64> seen;
    seen.reserve(prog.size() * 2 + P.starts.size() + 16);
    for (size_t i = 0; i < P.starts.size(); i++) {
        if ((int)i >= P.regs || P.starts[i] == 0 || P.starts[i] > P.L) return false;
        regs[i] = P.starts[i];
        def[i] = 1;
        seen.insert(P.starts[i]);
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
        if (v == 0 || v > P.L) return false;
        regs[d] = v;
        def[d] = 1;
        seen.insert(v);
    }
    for (u64 t : P.targets) {
        if (!seen.count(t)) return false;
    }
    return true;
}

// ---------- Input Parsers (Text V-format and JSONL) ----------
static bool extractJsonString(const string& s, const string& key, string& out) {
    string pat = "\"" + key + "\"";
    size_t p = s.find(pat);
    if (p == string::npos) return false;
    p = s.find(':', p + pat.size());
    if (p == string::npos) return false;
    p = s.find('"', p + 1);
    if (p == string::npos) return false;
    size_t q = s.find('"', p + 1);
    if (q == string::npos) return false;
    out = s.substr(p + 1, q - (p + 1));
    return true;
}

static bool extractJsonU64(const string& s, const string& key, u64& out) {
    string pat = "\"" + key + "\"";
    size_t p = s.find(pat);
    if (p == string::npos) return false;
    p = s.find(':', p + pat.size());
    if (p == string::npos) return false;
    p++;
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t')) p++;
    if (p >= s.size() || !isdigit((unsigned char)s[p])) return false;
    out = strtoull(s.c_str() + p, nullptr, 10);
    return true;
}

static bool extractJsonU64Array(const string& s, const string& key, vector<u64>& out) {
    out.clear();
    string pat = "\"" + key + "\"";
    size_t p = s.find(pat);
    if (p == string::npos) return false;
    p = s.find('[', p + pat.size());
    if (p == string::npos) return false;
    size_t q = s.find(']', p + 1);
    if (q == string::npos) return false;
    size_t cur = p + 1;
    while (cur < q) {
        while (cur < q && !isdigit((unsigned char)s[cur])) cur++;
        if (cur >= q) break;
        char* endp = nullptr;
        u64 val = strtoull(s.c_str() + cur, &endp, 10);
        out.push_back(val);
        cur = (size_t)(endp - s.c_str());
    }
    return true;
}

static bool parseLine(const string& line, PuzzleInput& p) {
    size_t i = 0;
    while (i < line.size() && isspace((unsigned char)line[i])) i++;
    if (i >= line.size()) return false;
    if (line[i] == '{') {
        if (!extractJsonString(line, "id", p.id)) return false;
        u64 tmp = 0;
        if (!extractJsonU64(line, "limit", tmp)) return false;
        p.L = tmp;
        p.regs = 48;
        if (extractJsonU64(line, "regs", tmp)) p.regs = (int)tmp;
        p.cur_best = 999999;
        if (extractJsonU64(line, "cur_best", tmp)) p.cur_best = (int)tmp;
        if (!extractJsonU64Array(line, "starts", p.starts)) return false;
        if (!extractJsonU64Array(line, "targets", p.targets)) return false;
        if (!extractJsonU64Array(line, "values", p.values)) return false;
        return true;
    }
    istringstream iss(line);
    string tag;
    if (!(iss >> tag)) return false;
    if (tag == "V") {
        if (!(iss >> p.id >> p.L >> p.regs >> p.cur_best)) return false;
    } else {
        p.id = tag;
        if (!(iss >> p.L >> p.regs >> p.cur_best)) return false;
    }
    int ns = 0, nt = 0, nv = 0;
    if (!(iss >> ns)) return false;
    p.starts.resize(ns);
    for (int k = 0; k < ns; k++) iss >> p.starts[k];
    if (!(iss >> nt)) return false;
    p.targets.resize(nt);
    for (int k = 0; k < nt; k++) iss >> p.targets[k];
    if (!(iss >> nv)) return false;
    p.values.resize(nv);
    for (int k = 0; k < nv; k++) iss >> p.values[k];
    return !iss.fail();
}

// ---------- Value Graph & Stage 1 (Demand-Driven SA + Block-Swap SA + Wide Beam) ----------
struct Recipe {
    int a, b;
    char op;
};

struct ScheduleSol {
    vector<int> seq;         // non-start node ids in execution order
    vector<Recipe> rec;      // size NV: chosen recipe for each node id
    int peak_live = 999999;
    ll overflow_sum = 999999;
    ll score = 1e18;
    vector<array<int, 4>> prog;
};

struct ValueGraph {
    const PuzzleInput& P;
    explicit ValueGraph(const PuzzleInput& p) : P(p) {}
    int NV = 0;       // total unique values (starts + non-starts)
    int NS = 0;       // number of unique start values (indices 0..NS-1)
    int NN = 0;       // NV - NS non-start values (indices NS..NV-1)
    int one_id = -1;
    vector<u64> vals;
    vector<char> is_start, is_target;
    vector<int> start_reg;          // size NS: initial reg index for unique start
    unordered_map<u64, int> val_to_id;
    vector<vector<Recipe>> recipes; // size NV: all valid (a, b, op) producing v inside V U starts

    bool init(const vector<u64>& value_set) {
        vals.clear();
        val_to_id.clear();
        is_start.clear();
        is_target.clear();
        start_reg.clear();

        for (size_t i = 0; i < P.starts.size(); i++) {
            u64 v = P.starts[i];
            if (v == 0 || v > P.L) return false;
            if (!val_to_id.count(v)) {
                int id = (int)vals.size();
                val_to_id[v] = id;
                vals.push_back(v);
                is_start.push_back(1);
                is_target.push_back(0);
                start_reg.push_back((int)i);
            }
        }
        NS = (int)vals.size();
        for (u64 v : value_set) {
            if (v == 0 || v > P.L) return false;
            if (!val_to_id.count(v)) {
                int id = (int)vals.size();
                val_to_id[v] = id;
                vals.push_back(v);
                is_start.push_back(0);
                is_target.push_back(0);
            }
        }
        NV = (int)vals.size();
        NN = NV - NS;
        for (u64 t : P.targets) {
            auto it = val_to_id.find(t);
            if (it == val_to_id.end()) return false;
            is_target[it->second] = 1;
        }
        one_id = val_to_id.count(1) ? val_to_id[1] : -1;

        recipes.assign(NV, {});
        for (int i = 0; i < NV; i++) {
            u64 a = vals[i];
            for (int j = i; j < NV; j++) {
                u64 b = vals[j];
                if (a <= P.L - b) {
                    auto it = val_to_id.find(a + b);
                    if (it != val_to_id.end()) {
                        int c = it->second;
                        if (!is_start[c]) recipes[c].push_back({i, j, '+'});
                        if (!is_start[i] && i != c) recipes[i].push_back({c, j, '-'});
                        if (!is_start[j] && j != i && j != c) recipes[j].push_back({c, i, '-'});
                    }
                }
                if (a > 1 && b > 1 && a <= P.L / b) {
                    auto it = val_to_id.find(a * b);
                    if (it != val_to_id.end()) {
                        int c = it->second;
                        if (!is_start[c]) recipes[c].push_back({i, j, '*'});
                        if (!is_start[i] && i != c) recipes[i].push_back({c, j, '/'});
                        if (!is_start[j] && j != i && j != c) recipes[j].push_back({c, i, '/'});
                    }
                }
            }
        }
        if (one_id >= NS) {
            // 1 = s / s for start[0] (and during emit we can substitute any currently live reg)
            recipes[one_id].push_back({0, 0, '/'});
        }
        for (int v = NS; v < NV; v++) {
            if (recipes[v].empty()) return false;
        }
        return true;
    }

    // Order-seeded acyclic init using P.values order (if P.values is topological or near-topological)
    bool buildOrderSeeded(const vector<u64>& hint_vals, Rng& rng, vector<Recipe>& out_rec, vector<int>& out_seq) const {
        out_rec.assign(NV, {-1, -1, 0});
        out_seq.clear();
        vector<int> rank(NV, 1000000);
        for (int s = 0; s < NS; s++) rank[s] = -1;
        for (size_t i = 0; i < hint_vals.size(); i++) {
            auto it = val_to_id.find(hint_vals[i]);
            if (it != val_to_id.end() && !is_start[it->second]) {
                rank[it->second] = min(rank[it->second], (int)i);
            }
        }
        vector<char> done(NV, 0), inq(NV, 0);
        for (int s = 0; s < NS; s++) { done[s] = 1; inq[s] = 1; }

        vector<vector<int>> may_unlock(NV);
        for (int v = NS; v < NV; v++) {
            for (const auto& r : recipes[v]) {
                may_unlock[r.a].push_back(v);
                if (r.b != r.a) may_unlock[r.b].push_back(v);
            }
        }
        for (int v = 0; v < NV; v++) {
            sort(may_unlock[v].begin(), may_unlock[v].end());
            may_unlock[v].erase(unique(may_unlock[v].begin(), may_unlock[v].end()), may_unlock[v].end());
        }

        typedef pair<int, int> PII;
        priority_queue<PII, vector<PII>, greater<PII>> pq;
        for (int v = NS; v < NV; v++) {
            for (const auto& r : recipes[v]) {
                if (done[r.a] && done[r.b]) { inq[v] = 1; pq.push({rank[v], v}); break; }
            }
        }

        while (!pq.empty()) {
            int v = pq.top().second; pq.pop();
            if (done[v]) continue;
            // Prefer recipe whose operands appeared latest (smaller live range) among valid recipes
            Recipe chosen{-1, -1, 0};
            int best_score = -1;
            int ties = 0;
            for (const auto& r : recipes[v]) {
                if (done[r.a] && done[r.b]) {
                    int sc = min(rank[r.a], rank[r.b]) * 2 + max(rank[r.a], rank[r.b]);
                    if (sc > best_score) {
                        best_score = sc; chosen = r; ties = 1;
                    } else if (sc == best_score && rng(++ties) == 0) {
                        chosen = r;
                    }
                }
            }
            if (chosen.a < 0) return false;
            out_rec[v] = chosen;
            done[v] = 1;
            out_seq.push_back(v);
            for (int u : may_unlock[v]) {
                if (!done[u] && !inq[u]) {
                    for (const auto& r : recipes[u]) {
                        if (done[r.a] && done[r.b]) { inq[u] = 1; pq.push({rank[u], u}); break; }
                    }
                }
            }
        }
        return (int)out_seq.size() == NN;
    }

    // Check closure and build random acyclic recipe set
    bool buildRandomAcyclic(Rng& rng, vector<Recipe>& out_rec, vector<int>& out_seq) const {
        out_rec.assign(NV, {-1, -1, 0});
        out_seq.clear();
        vector<char> done(NV, 0);
        for (int s = 0; s < NS; s++) done[s] = 1;

        // Maintain ready list
        vector<int> ready;
        vector<char> inq(NV, 0);
        auto checkReady = [&](int v) {
            if (done[v] || inq[v]) return false;
            for (const auto& r : recipes[v]) {
                if (done[r.a] && done[r.b]) return true;
            }
            return false;
        };
        for (int v = NS; v < NV; v++) {
            if (checkReady(v)) {
                inq[v] = 1;
                ready.push_back(v);
            }
        }
        // Adjacency list for incremental readiness: node -> nodes appearing as operands in recipes
        vector<vector<int>> may_unlock(NV);
        for (int v = NS; v < NV; v++) {
            for (const auto& r : recipes[v]) {
                may_unlock[r.a].push_back(v);
                if (r.b != r.a) may_unlock[r.b].push_back(v);
            }
        }
        for (int v = 0; v < NV; v++) {
            sort(may_unlock[v].begin(), may_unlock[v].end());
            may_unlock[v].erase(unique(may_unlock[v].begin(), may_unlock[v].end()), may_unlock[v].end());
        }

        while (!ready.empty()) {
            size_t idx = (size_t)rng(ready.size());
            int v = ready[idx];
            ready[idx] = ready.back();
            ready.pop_back();

            // Pick a valid recipe uniformly at random
            int cnt = 0;
            Recipe chosen{-1, -1, 0};
            for (const auto& r : recipes[v]) {
                if (done[r.a] && done[r.b]) {
                    if (rng(++cnt) == 0) chosen = r;
                }
            }
            if (cnt == 0) return false;
            out_rec[v] = chosen;
            done[v] = 1;
            out_seq.push_back(v);

            for (int u : may_unlock[v]) {
                if (!done[u] && !inq[u]) {
                    for (const auto& r : recipes[u]) {
                        if (done[r.a] && done[r.b]) {
                            inq[u] = 1;
                            ready.push_back(u);
                            break;
                        }
                    }
                }
            }
        }
        return (int)out_seq.size() == NN;
    }

    // Evaluate peak_live and smooth score for an exact (seq, rec)
    // Note: for one_id with self-div (a == b && op == '/'), if there are >= 1 live values at step i,
    // we can use an already-live value so one_id doesn't extend start[0]'s live range!
    void evaluate(const vector<int>& seq, const vector<Recipe>& rec, int regs_limit,
                  int& out_peak, ll& out_ov, ll& out_score, vector<int>* step_need = nullptr) const {
        int n = (int)seq.size();
        static thread_local vector<int> lastU, die, need;
        lastU.assign(NV, -1);
        die.assign(n + 1, 0);
        if ((int)need.size() < n) need.resize(n);

        for (int i = 0; i < n; i++) {
            int x = seq[i];
            const auto& r = rec[x];
            if (!(x == one_id && r.op == '/' && r.a == r.b)) {
                lastU[r.a] = i;
                lastU[r.b] = i;
            }
        }
        // Special handling for self-division 1 = y / y: if no other value is live at step i,
        // fallback to start[0] (whose lastU becomes at least i).
        int one_step = -1;
        if (one_id >= NS && rec[one_id].op == '/' && rec[one_id].a == rec[one_id].b) {
            for (int i = 0; i < n; i++) {
                if (seq[i] == one_id) { one_step = i; break; }
            }
        }
        if (one_step >= 0 && NS > 0) {
            bool any_live_at_one = false;
            for (int v = 0; v < NV; v++) {
                if (v == one_id) continue;
                if (lastU[v] >= one_step) {
                    // Check if v is already born before one_step
                    if (is_start[v]) { any_live_at_one = true; break; }
                }
            }
            if (!any_live_at_one) {
                for (int i = 0; i < one_step; i++) {
                    if (lastU[seq[i]] >= one_step) { any_live_at_one = true; break; }
                }
            }
            if (!any_live_at_one && lastU[0] < one_step) {
                lastU[0] = one_step;
            }
        }

        int cur = 0;
        for (int s = 0; s < NS; s++) {
            if (lastU[s] >= 0) {
                cur++;
                die[lastU[s]]++;
            }
        }
        out_peak = 0;
        out_ov = 0;
        ll sq_ov = 0;
        ll sum_all = 0;
        for (int i = 0; i < n; i++) {
            int x = seq[i];
            int nd = cur - die[i] + 1;
            if (nd > out_peak) out_peak = nd;
            if (nd > regs_limit) {
                ll d = nd - regs_limit;
                out_ov += d;
                sq_ov += d * d;
            }
            sum_all += nd;
            need[i] = nd;
            cur -= die[i];
            if (lastU[x] > i) {
                cur++;
                die[lastU[x]]++;
            }
        }
        ll near_peak = 0;
        int cnt_at_peak = 0;
        for (int i = 0; i < n; i++) {
            if (need[i] == out_peak) cnt_at_peak++;
            if (need[i] >= out_peak - 1) near_peak += (need[i] - (out_peak - 2));
        }
        out_score = (ll)out_peak * 100000000LL + sq_ov * 1000000LL + out_ov * 10000LL + (ll)cnt_at_peak * 50000LL + near_peak * 100LL + sum_all;
        if (step_need) {
            step_need->assign(need.begin(), need.begin() + n);
        }
    }

    bool emitProgram(const vector<int>& seq, const vector<Recipe>& rec, vector<array<int, 4>>& out) const {
        int n = (int)seq.size();
        vector<int> lastU(NV, -1);
        for (int i = 0; i < n; i++) {
            int x = seq[i];
            const auto& r = rec[x];
            if (!(x == one_id && r.op == '/' && r.a == r.b)) {
                lastU[r.a] = i;
                lastU[r.b] = i;
            }
        }
        int one_step = -1;
        if (one_id >= NS && rec[one_id].op == '/' && rec[one_id].a == rec[one_id].b) {
            for (int i = 0; i < n; i++) if (seq[i] == one_id) { one_step = i; break; }
        }

        vector<int> reg(NV, -1), occ(P.regs, -1);
        for (int s = 0; s < NS; s++) {
            if (lastU[s] >= 0 || (s == 0 && one_step >= 0)) {
                int r = start_reg[s];
                if (r >= P.regs) return false;
                reg[s] = r;
                if (lastU[s] >= 0) occ[r] = s;
            }
        }

        out.clear();
        out.reserve(n);
        for (int i = 0; i < n; i++) {
            int x = seq[i];
            const auto& r = rec[x];
            int r1 = -1, r2 = -1;
            if (x == one_id && r.op == '/' && r.a == r.b) {
                // Pick any currently occupied register, or start_reg[0] if none occupied (only possible if starts[0] wasn't overwritten!)
                for (int rg = 0; rg < P.regs; rg++) {
                    if (occ[rg] >= 0) { r1 = r2 = rg; break; }
                }
                if (r1 < 0) {
                    // Nothing occupied -> if i == 0, start[0] is still in start_reg[0]
                    if (i == 0 && NS > 0) {
                        r1 = r2 = start_reg[0];
                    } else {
                        return false;
                    }
                }
            } else {
                r1 = reg[r.a];
                r2 = reg[r.b];
                if (r1 < 0 || r2 < 0) return false;
                if (lastU[r.a] == i) occ[r1] = -1;
                if (lastU[r.b] == i) occ[r2] = -1;
            }
            int d = -1;
            for (int rg = 0; rg < P.regs; rg++) {
                if (occ[rg] < 0) { d = rg; break; }
            }
            if (d < 0) return false;
            out.push_back({(int)r.op, r1, r2, d});
            reg[x] = d;
            if (lastU[x] > i) occ[d] = x;
        }
        return verifyProgram(P, out);
    }

    // Demand-Driven Pull-Order decoder with optional zero-cost eager firing
    void pullSchedule(const vector<Recipe>& rec, const vector<int>& target_ord,
                      const vector<uint8_t>& swap_lr, const vector<int>& sethi,
                      bool eager_free, vector<int>& out_seq) const {
        out_seq.clear();
        out_seq.reserve(NN);
        vector<char> vis(NV, 0);
        for (int s = 0; s < NS; s++) vis[s] = 1;

        vector<vector<int>> users(NV);
        vector<int> rem_u(NV, 0);
        for (int v = NS; v < NV; v++) {
            const auto& r = rec[v];
            if (!(v == one_id && r.op == '/' && r.a == r.b)) {
                users[r.a].push_back(v);
                rem_u[r.a]++;
                if (r.b != r.a) {
                    users[r.b].push_back(v);
                    rem_u[r.b]++;
                }
            }
        }
        vector<int> ready_free;
        auto pushNode = [&](int v) {
            vis[v] = 1;
            out_seq.push_back(v);
            const auto& r = rec[v];
            if (!(v == one_id && r.op == '/' && r.a == r.b)) {
                rem_u[r.a]--;
                if (r.b != r.a) rem_u[r.b]--;
            }
            if (eager_free) {
                for (int u : users[v]) {
                    if (!vis[u]) {
                        const auto& ru = rec[u];
                        if (vis[ru.a] && vis[ru.b]) {
                            int d = (rem_u[ru.a] == 1) + (ru.b != ru.a && rem_u[ru.b] == 1);
                            if (d >= 2 || (d == 1 && rem_u[u] == 0)) {
                                ready_free.push_back(u);
                            }
                        }
                    }
                }
            }
        };

        auto flushFree = [&]() {
            while (!ready_free.empty()) {
                int u = ready_free.back();
                ready_free.pop_back();
                if (vis[u]) continue;
                const auto& ru = rec[u];
                if (vis[ru.a] && vis[ru.b]) {
                    int d = (rem_u[ru.a] == 1) + (ru.b != ru.a && rem_u[ru.b] == 1);
                    if (d >= 2 || (d == 1 && rem_u[u] == 0)) pushNode(u);
                }
            }
        };

        // Iterative explicit stack DFS
        struct Frame { int v; int state; };
        vector<Frame> st;
        st.reserve(NV);

        auto pull = [&](int root) {
            if (vis[root]) return;
            st.push_back({root, 0});
            while (!st.empty()) {
                Frame& f = st.back();
                int v = f.v;
                if (vis[v]) { st.pop_back(); continue; }
                const auto& r = rec[v];
                if (v == one_id && r.op == '/' && r.a == r.b) {
                    pushNode(v);
                    flushFree();
                    st.pop_back();
                    continue;
                }
                int c1 = r.a, c2 = r.b;
                bool flip = swap_lr[v] ^ (sethi[c2] > sethi[c1]);
                if (flip) swap(c1, c2);
                if (f.state == 0) {
                    f.state = 1;
                    if (!vis[c1]) { st.push_back({c1, 0}); continue; }
                }
                if (f.state == 1) {
                    f.state = 2;
                    if (!vis[c2]) { st.push_back({c2, 0}); continue; }
                }
                if (!vis[v]) {
                    pushNode(v);
                    flushFree();
                }
                st.pop_back();
            }
        };

        for (int t : target_ord) pull(t);
        for (int v = NS; v < NV; v++) pull(v);
    }

    // Demand-Driven SA (Alg 1A)
    ScheduleSol runDemandSA(Rng& rng, double secs, atomic<bool>& stop_flag) const {
        ScheduleSol best;
        double t_end = now_sec() + secs;

        vector<int> tnodes;
        for (int v = NS; v < NV; v++) if (is_target[v]) tnodes.push_back(v);

        while (now_sec() < t_end && !stop_flag.load(memory_order_relaxed)) {
            vector<Recipe> rec;
            vector<int> dummy_seq;
            if (!buildRandomAcyclic(rng, rec, dummy_seq)) continue;

            vector<int> target_ord = tnodes;
            for (size_t i = target_ord.size(); i > 1; i--) swap(target_ord[i - 1], target_ord[rng(i)]);
            vector<uint8_t> swap_lr(NV, 0);
            for (int v = NS; v < NV; v++) swap_lr[v] = (uint8_t)rng(2);
            bool eager = rng(2) == 0;

            vector<int> sethi(NV, 1);
            auto computeSethi = [&]() {
                // topological rank over current rec
                vector<int> indeg(NV, 0);
                vector<vector<int>> usr(NV);
                for (int v = NS; v < NV; v++) {
                    const auto& r = rec[v];
                    if (v == one_id && r.op == '/' && r.a == r.b) continue;
                    usr[r.a].push_back(v);
                    indeg[v]++;
                    if (r.b != r.a) { usr[r.b].push_back(v); indeg[v]++; }
                }
                vector<int> q;
                for (int s = 0; s < NS; s++) q.push_back(s);
                if (one_id >= NS && rec[one_id].op == '/' && rec[one_id].a == rec[one_id].b) q.push_back(one_id);
                for (size_t h = 0; h < q.size(); h++) {
                    int x = q[h];
                    if (x < NS) sethi[x] = 0;
                    else if (x == one_id && rec[x].op == '/' && rec[x].a == rec[x].b) sethi[x] = 1;
                    else {
                        int sa = sethi[rec[x].a], sb = sethi[rec[x].b];
                        sethi[x] = (sa == sb) ? sa + 1 : max(sa, sb);
                    }
                    for (int u : usr[x]) if (--indeg[u] == 0) q.push_back(u);
                }
            };
            computeSethi();

            vector<int> seq;
            pullSchedule(rec, target_ord, swap_lr, sethi, eager, seq);
            int pk; ll ov, sc;
            evaluate(seq, rec, P.regs, pk, ov, sc);
            if (sc < best.score) {
                best.seq = seq; best.rec = rec; best.peak_live = pk; best.overflow_sum = ov; best.score = sc;
                if (pk <= P.regs) {
                    if (emitProgram(seq, rec, best.prog)) {
                        stop_flag.store(true, memory_order_relaxed);
                        return best;
                    }
                }
            }

            double local_end = min(t_end, now_sec() + 0.15);
            int cur_pk = pk; ll cur_ov = ov; ll cur_sc = sc;
            int no_imp = 0;
            for (int it = 0; it < 2000 && now_sec() < local_end && !stop_flag.load(memory_order_relaxed); it++) {
                double T = 1e6 * (1.0 - (double)it / 2000.0) + 1e4;
                int mv = (int)rng(10);
                if (mv < 4 && target_ord.size() >= 2) {
                    int a = (int)rng(target_ord.size()), b = (int)rng(target_ord.size());
                    if (a == b) continue;
                    swap(target_ord[a], target_ord[b]);
                    pullSchedule(rec, target_ord, swap_lr, sethi, eager, seq);
                    evaluate(seq, rec, P.regs, pk, ov, sc);
                    if (sc <= cur_sc || rng.u() < exp((double)(cur_sc - sc) / T)) {
                        cur_pk = pk; cur_ov = ov; cur_sc = sc;
                        if (sc < best.score) {
                            best.seq = seq; best.rec = rec; best.peak_live = pk; best.overflow_sum = ov; best.score = sc;
                            no_imp = 0;
                            if (pk <= P.regs && emitProgram(seq, rec, best.prog)) {
                                stop_flag.store(true, memory_order_relaxed);
                                return best;
                            }
                        }
                    } else {
                        swap(target_ord[a], target_ord[b]);
                    }
                } else if (mv < 8) {
                    int v = NS + (int)rng(NN);
                    swap_lr[v] ^= 1;
                    pullSchedule(rec, target_ord, swap_lr, sethi, eager, seq);
                    evaluate(seq, rec, P.regs, pk, ov, sc);
                    if (sc <= cur_sc || rng.u() < exp((double)(cur_sc - sc) / T)) {
                        cur_pk = pk; cur_ov = ov; cur_sc = sc;
                        if (sc < best.score) {
                            best.seq = seq; best.rec = rec; best.peak_live = pk; best.overflow_sum = ov; best.score = sc;
                            no_imp = 0;
                            if (pk <= P.regs && emitProgram(seq, rec, best.prog)) {
                                stop_flag.store(true, memory_order_relaxed);
                                return best;
                            }
                        }
                    } else {
                        swap_lr[v] ^= 1;
                    }
                } else {
                    // Switch recipe of a node keeping acyclicity
                    int v = NS + (int)rng(NN);
                    if (recipes[v].size() < 2) continue;
                    Recipe old_r = rec[v];
                    Recipe new_r = recipes[v][rng(recipes[v].size())];
                    if (new_r.a == old_r.a && new_r.b == old_r.b && new_r.op == old_r.op) continue;
                    // Check acyclicity via reachability from new_r.a / new_r.b to v? Simpler: check topo pos in seq
                    vector<int> pos(NV, -1);
                    for (int i = 0; i < (int)seq.size(); i++) pos[seq[i]] = i;
                    if (pos[new_r.a] >= pos[v] || pos[new_r.b] >= pos[v]) continue;
                    rec[v] = new_r;
                    pullSchedule(rec, target_ord, swap_lr, sethi, eager, seq);
                    evaluate(seq, rec, P.regs, pk, ov, sc);
                    if (sc <= cur_sc || rng.u() < exp((double)(cur_sc - sc) / T)) {
                        cur_pk = pk; cur_ov = ov; cur_sc = sc;
                        computeSethi();
                        if (sc < best.score) {
                            best.seq = seq; best.rec = rec; best.peak_live = pk; best.overflow_sum = ov; best.score = sc;
                            no_imp = 0;
                            if (pk <= P.regs && emitProgram(seq, rec, best.prog)) {
                                stop_flag.store(true, memory_order_relaxed);
                                return best;
                            }
                        }
                    } else {
                        rec[v] = old_r;
                    }
                }
                if (++no_imp > 400) break;
            }
        }
        return best;
    }

    // Topological Block-Swap + Relocate + Recipe-Switch SA (Alg 1B)
    void runTopoSA(Rng& rng, ScheduleSol& sol, double secs, atomic<bool>& stop_flag) const {
        if (sol.seq.empty()) return;
        double t_end = now_sec() + secs;
        int n = (int)sol.seq.size();

        vector<int> seq = sol.seq;
        vector<Recipe> rec = sol.rec;
        vector<int> idxOf(NV, -1);
        for (int i = 0; i < n; i++) idxOf[seq[i]] = i;

        vector<vector<int>> users(NV);
        for (int x : seq) {
            const auto& r = rec[x];
            if (x == one_id && r.op == '/' && r.a == r.b) continue;
            users[r.a].push_back(x);
            if (r.b != r.a) users[r.b].push_back(x);
        }
        auto rmUser = [&](int p, int x) {
            auto& v = users[p];
            for (size_t i = 0; i < v.size(); i++) {
                if (v[i] == x) { v[i] = v.back(); v.pop_back(); return; }
            }
        };

        int cur_pk; ll cur_ov, cur_sc;
        vector<int> step_need;
        evaluate(seq, rec, P.regs, cur_pk, cur_ov, cur_sc, &step_need);
        if (cur_sc < sol.score) {
            sol.peak_live = cur_pk; sol.overflow_sum = cur_ov; sol.score = cur_sc;
        }
        if (cur_pk <= P.regs && emitProgram(seq, rec, sol.prog)) {
            stop_flag.store(true, memory_order_relaxed);
            return;
        }

        double Ts = 3e6, Te = 5e3;
        for (ll it = 0; !stop_flag.load(memory_order_relaxed); it++) {
            if ((it & 255) == 0 && now_sec() >= t_end) break;
            double frac = min(1.0, max(0.0, 1.0 - (t_end - now_sec()) / max(1e-6, secs)));
            double T = Ts * pow(Te / Ts, frac);

            int mv = (int)rng(100);
            if (mv < 16) {
                // Recipe switch (plus optional relocate)
                int i = (int)rng(n), x = seq[i];
                if (recipes[x].size() < 2) continue;
                Recipe old_r = rec[x];
                Recipe new_r = recipes[x][rng(recipes[x].size())];
                if (new_r.a == old_r.a && new_r.b == old_r.b && new_r.op == old_r.op) continue;
                int lo = 0;
                if (!(x == one_id && new_r.op == '/' && new_r.a == new_r.b)) {
                    lo = max(idxOf[new_r.a], idxOf[new_r.b]) + 1;
                }
                int hi = n - 1;
                for (int u : users[x]) hi = min(hi, idxOf[u] - 1);
                if (lo > hi) continue;
                int j = (i >= lo && i <= hi && rng(2) == 0) ? i : (lo + (int)rng(hi - lo + 1));

                auto mv_seq = [&](int f, int t) {
                    if (f < t) rotate(seq.begin() + f, seq.begin() + f + 1, seq.begin() + t + 1);
                    else if (f > t) rotate(seq.begin() + t, seq.begin() + f, seq.begin() + f + 1);
                };
                rec[x] = new_r;
                mv_seq(i, j);
                int pk; ll ov, sc;
                evaluate(seq, rec, P.regs, pk, ov, sc);
                if (sc <= cur_sc || rng.u() < exp((double)(cur_sc - sc) / T)) {
                    if (!(x == one_id && old_r.op == '/' && old_r.a == old_r.b)) {
                        rmUser(old_r.a, x);
                        if (old_r.b != old_r.a) rmUser(old_r.b, x);
                    }
                    if (!(x == one_id && new_r.op == '/' && new_r.a == new_r.b)) {
                        users[new_r.a].push_back(x);
                        if (new_r.b != new_r.a) users[new_r.b].push_back(x);
                    }
                    for (int k = min(i, j); k <= max(i, j); k++) idxOf[seq[k]] = k;
                    cur_pk = pk; cur_ov = ov; cur_sc = sc;
                    if (sc < sol.score) {
                        sol.seq = seq; sol.rec = rec; sol.peak_live = pk; sol.overflow_sum = ov; sol.score = sc;
                        if (pk <= P.regs && emitProgram(seq, rec, sol.prog)) {
                            stop_flag.store(true, memory_order_relaxed);
                            return;
                        }
                    }
                } else {
                    mv_seq(j, i);
                    rec[x] = old_r;
                }
            } else if (mv < 36 && n >= 8) {
                // Independent interval block swap: [a..b] and [b+1..c]
                int b = (int)rng(n - 2);
                int len1 = 1 + (int)rng(min(18, b + 1));
                int len2 = 1 + (int)rng(min(18, n - 1 - b));
                int a = b - len1 + 1;
                int c = b + len2;
                bool ok = true;
                for (int k = b + 1; k <= c; k++) {
                    int x = seq[k];
                    const auto& r = rec[x];
                    if (x == one_id && r.op == '/' && r.a == r.b) continue;
                    if ((idxOf[r.a] >= a && idxOf[r.a] <= b) || (idxOf[r.b] >= a && idxOf[r.b] <= b)) {
                        ok = false; break;
                    }
                }
                if (!ok) continue;
                rotate(seq.begin() + a, seq.begin() + b + 1, seq.begin() + c + 1);
                int pk; ll ov, sc;
                evaluate(seq, rec, P.regs, pk, ov, sc);
                if (sc <= cur_sc || rng.u() < exp((double)(cur_sc - sc) / T)) {
                    for (int k = a; k <= c; k++) idxOf[seq[k]] = k;
                    cur_pk = pk; cur_ov = ov; cur_sc = sc;
                    if (sc < sol.score) {
                        sol.seq = seq; sol.rec = rec; sol.peak_live = pk; sol.overflow_sum = ov; sol.score = sc;
                        if (pk <= P.regs && emitProgram(seq, rec, sol.prog)) {
                            stop_flag.store(true, memory_order_relaxed);
                            return;
                        }
                    }
                } else {
                    rotate(seq.begin() + a, seq.begin() + a + len2, seq.begin() + c + 1);
                }
            } else if (mv < 50 && n >= 6) {
                // Coupled pair relocate: move {x, u} together where u uses x
                int i = (int)rng(n), x = seq[i];
                if (users[x].empty()) continue;
                int u = users[x][rng(users[x].size())];
                int iu = idxOf[u];
                // Move x right before u, OR move u right after x
                if (rng(2) == 0) {
                    // move x as late as possible before its other users and u
                    int hi = n - 1;
                    for (int w : users[x]) hi = min(hi, idxOf[w] - 1);
                    if (hi <= i) continue;
                    int j = hi;
                    rotate(seq.begin() + i, seq.begin() + i + 1, seq.begin() + j + 1);
                    int pk; ll ov, sc;
                    evaluate(seq, rec, P.regs, pk, ov, sc);
                    if (sc <= cur_sc || rng.u() < exp((double)(cur_sc - sc) / T)) {
                        for (int k = i; k <= j; k++) idxOf[seq[k]] = k;
                        cur_pk = pk; cur_ov = ov; cur_sc = sc;
                        if (sc < sol.score) {
                            sol.seq = seq; sol.rec = rec; sol.peak_live = pk; sol.overflow_sum = ov; sol.score = sc;
                            if (pk <= P.regs && emitProgram(seq, rec, sol.prog)) {
                                stop_flag.store(true, memory_order_relaxed);
                                return;
                            }
                        }
                    } else {
                        rotate(seq.begin() + i, seq.begin() + j, seq.begin() + j + 1);
                    }
                } else {
                    // move u earlier right after its operands
                    const auto& ru = rec[u];
                    int lo = 0;
                    if (!(u == one_id && ru.op == '/' && ru.a == ru.b)) lo = max(idxOf[ru.a], idxOf[ru.b]) + 1;
                    if (lo >= iu) continue;
                    int j = lo;
                    rotate(seq.begin() + j, seq.begin() + iu, seq.begin() + iu + 1);
                    int pk; ll ov, sc;
                    evaluate(seq, rec, P.regs, pk, ov, sc);
                    if (sc <= cur_sc || rng.u() < exp((double)(cur_sc - sc) / T)) {
                        for (int k = j; k <= iu; k++) idxOf[seq[k]] = k;
                        cur_pk = pk; cur_ov = ov; cur_sc = sc;
                        if (sc < sol.score) {
                            sol.seq = seq; sol.rec = rec; sol.peak_live = pk; sol.overflow_sum = ov; sol.score = sc;
                            if (pk <= P.regs && emitProgram(seq, rec, sol.prog)) {
                                stop_flag.store(true, memory_order_relaxed);
                                return;
                            }
                        }
                    } else {
                        rotate(seq.begin() + j, seq.begin() + j + 1, seq.begin() + iu + 1);
                    }
                }
            } else {
                // Single-node relocate within [lo, hi]
                int i = (int)rng(n), x = seq[i];
                const auto& r = rec[x];
                int lo = 0;
                if (!(x == one_id && r.op == '/' && r.a == r.b)) {
                    lo = max(idxOf[r.a], idxOf[r.b]) + 1;
                }
                int hi = n - 1;
                for (int u : users[x]) hi = min(hi, idxOf[u] - 1);
                if (hi <= lo) continue;
                int j = lo + (int)rng(hi - lo + 1);
                if (j == i) continue;
                auto mv_seq = [&](int f, int t) {
                    if (f < t) rotate(seq.begin() + f, seq.begin() + f + 1, seq.begin() + t + 1);
                    else rotate(seq.begin() + t, seq.begin() + f, seq.begin() + f + 1);
                };
                mv_seq(i, j);
                int pk; ll ov, sc;
                evaluate(seq, rec, P.regs, pk, ov, sc);
                if (sc <= cur_sc || rng.u() < exp((double)(cur_sc - sc) / T)) {
                    for (int k = min(i, j); k <= max(i, j); k++) idxOf[seq[k]] = k;
                    cur_pk = pk; cur_ov = ov; cur_sc = sc;
                    if (sc < sol.score) {
                        sol.seq = seq; sol.rec = rec; sol.peak_live = pk; sol.overflow_sum = ov; sol.score = sc;
                        if (pk <= P.regs && emitProgram(seq, rec, sol.prog)) {
                            stop_flag.store(true, memory_order_relaxed);
                            return;
                        }
                    }
                } else {
                    mv_seq(j, i);
                }
            }
        }
    }

    // Wide Zobrist-Dedup Beam Scheduler (Alg 1C) on a fixed acyclic recipe set
    ScheduleSol runWideBeam(const vector<Recipe>& rec, int W, u64 seed, atomic<bool>& stop_flag) const {
        ScheduleSol best;
        if (NN > 380) return best;

        static constexpr int WORDS = 6; // 384 bits
        struct Mask {
            u64 w[WORDS]{};
            bool operator==(const Mask& o) const {
                for (int i = 0; i < WORDS; i++) if (w[i] != o.w[i]) return false;
                return true;
            }
            inline bool get(int b) const { return (w[b >> 6] >> (b & 63)) & 1ULL; }
            inline void set(int b) { w[b >> 6] |= (1ULL << (b & 63)); }
            inline bool has_any_not(const Mask& o) const {
                for (int i = 0; i < WORDS; i++) if (w[i] & ~o.w[i]) return true;
                return false;
            }
        };

        vector<Mask> users_mask(NV);
        for (int v = NS; v < NV; v++) {
            const auto& r = rec[v];
            if (v == one_id && r.op == '/' && r.a == r.b) continue;
            users_mask[r.a].set(v);
            users_mask[r.b].set(v);
        }

        vector<u64> zob(NV);
        for (int v = 0; v < NV; v++) zob[v] = splitmix64((u64)v + 1 + seed * 1315423911ULL);

        struct Node {
            Mask comp;
            u64 hash = 0;
            uint16_t peak = 0;
            uint16_t cur_live = 0;
            uint32_t sum_live = 0;
            u64 tie = 0;
            int parent = -1;
            int16_t chosen = -1;
        };

        // Compute initial live count from starts
        Mask init_comp;
        u64 init_h = 0;
        int init_live = 0;
        for (int s = 0; s < NS; s++) {
            init_comp.set(s);
            init_h ^= zob[s];
            if (users_mask[s].has_any_not(init_comp)) init_live++;
        }

        // Store trace per level for reconstruction
        vector<vector<pair<int, int16_t>>> trace(NN);
        vector<Node> cur_beam;
        cur_beam.push_back({init_comp, init_h, (uint16_t)init_live, (uint16_t)init_live, 0, 0, -1, -1});

        Rng rng(seed);
        vector<Node> next_beam;
        next_beam.reserve(W * 8);

        for (int step = 0; step < NN; step++) {
            if (stop_flag.load(memory_order_relaxed)) return best;
            next_beam.clear();

            for (int bi = 0; bi < (int)cur_beam.size(); bi++) {
                const Node& st = cur_beam[bi];
                // Find ready nodes and check if any node gives net <= -1 (die >= 2 or die == 1 & sink)
                int forced = -1;
                struct Cand { int v; uint16_t need; uint16_t nlive; };
                static thread_local vector<Cand> cands;
                cands.clear();

                for (int v = NS; v < NV; v++) {
                    if (st.comp.get(v)) continue;
                    const auto& r = rec[v];
                    bool is_self_one = (v == one_id && r.op == '/' && r.a == r.b);
                    if (!is_self_one && (!st.comp.get(r.a) || !st.comp.get(r.b))) continue;

                    Mask nxt = st.comp;
                    nxt.set(v);
                    int die = 0;
                    if (!is_self_one) {
                        if (!users_mask[r.a].has_any_not(nxt)) die++;
                        if (r.b != r.a && !users_mask[r.b].has_any_not(nxt)) die++;
                    }
                    int need = (int)st.cur_live - die + 1;
                    if (is_self_one && st.cur_live == 0 && step > 0) need = 999; // cannot form 1 if no start[0] or live reg
                    int v_stays = users_mask[v].has_any_not(nxt) ? 1 : 0;
                    int nlive = (int)st.cur_live - die + v_stays;

                    if (die >= 2 || (die == 1 && v_stays == 0)) {
                        forced = (int)cands.size();
                        cands.push_back({v, (uint16_t)need, (uint16_t)nlive});
                        break;
                    }
                    cands.push_back({v, (uint16_t)need, (uint16_t)nlive});
                }

                if (forced >= 0) {
                    const auto& c = cands[forced];
                    Node nd;
                    nd.comp = st.comp;
                    nd.comp.set(c.v);
                    nd.hash = st.hash ^ zob[c.v];
                    nd.peak = max(st.peak, c.need);
                    nd.cur_live = c.nlive;
                    nd.sum_live = st.sum_live + c.need;
                    nd.tie = rng.next();
                    nd.parent = bi;
                    nd.chosen = (int16_t)c.v;
                    next_beam.push_back(nd);
                } else {
                    if (cands.size() > 16) {
                        sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
                            if (a.need != b.need) return a.need < b.need;
                            return a.nlive < b.nlive;
                        });
                        cands.resize(16);
                    }
                    for (const auto& c : cands) {
                        Node nd;
                        nd.comp = st.comp;
                        nd.comp.set(c.v);
                        nd.hash = st.hash ^ zob[c.v];
                        nd.peak = max(st.peak, c.need);
                        nd.cur_live = c.nlive;
                        nd.sum_live = st.sum_live + c.need;
                        nd.tie = rng.next();
                        nd.parent = bi;
                        nd.chosen = (int16_t)c.v;
                        next_beam.push_back(nd);
                    }
                }
            }

            if (next_beam.empty()) return best;

            // Sort by (peak, sum_live, cur_live, tie) and Zobrist-deduplicate into top W
            sort(next_beam.begin(), next_beam.end(), [](const Node& a, const Node& b) {
                if (a.peak != b.peak) return a.peak < b.peak;
                if (a.sum_live != b.sum_live) return a.sum_live < b.sum_live;
                if (a.cur_live != b.cur_live) return a.cur_live < b.cur_live;
                return a.tie < b.tie;
            });

            // Flat hash table for Zobrist dedup
            int hbits = 12;
            while ((1 << hbits) < W * 4) hbits++;
            int hmask = (1 << hbits) - 1;
            static thread_local vector<int> htab;
            htab.assign(hmask + 1, -1);

            cur_beam.clear();
            trace[step].clear();
            for (const auto& nd : next_beam) {
                size_t slot = (size_t)nd.hash & (size_t)hmask;
                bool dup = false;
                while (htab[slot] >= 0) {
                    int idx = htab[slot];
                    if (cur_beam[idx].hash == nd.hash && cur_beam[idx].comp == nd.comp) {
                        dup = true;
                        break;
                    }
                    slot = (slot + 1) & (size_t)hmask;
                }
                if (dup) continue;
                int idx = (int)cur_beam.size();
                htab[slot] = idx;
                cur_beam.push_back(nd);
                trace[step].push_back({nd.parent, nd.chosen});
                if ((int)cur_beam.size() >= W) break;
            }
        }

        // Reconstruct best
        vector<int> seq(NN);
        int cur = 0;
        for (int step = NN - 1; step >= 0; step--) {
            seq[step] = trace[step][cur].second;
            cur = trace[step][cur].first;
        }
        int pk; ll ov, sc;
        evaluate(seq, rec, P.regs, pk, ov, sc);
        best.seq = std::move(seq);
        best.rec = rec;
        best.peak_live = pk;
        best.overflow_sum = ov;
        best.score = sc;
        if (pk <= P.regs && emitProgram(best.seq, best.rec, best.prog)) {
            stop_flag.store(true, memory_order_relaxed);
        }
        return best;
    }
};

// ---------- Stage 2: Fixed-Size Lateral Min-Peak ValueSet Walk ----------
static inline u64 hsh64(u64 v) { return v * 0x9E3779B97F4A7C15ULL; }

struct PairTable {
    int bits = 0;
    u64 mask = 0;
    vector<u64> key;
    vector<int> cnt, pos;
    size_t used = 0;
    vector<u64> cand;
    void init(int b) {
        bits = b;
        mask = (1ULL << b) - 1;
        key.assign(mask + 1, 0);
        cnt.assign(mask + 1, 0);
        pos.assign(mask + 1, -1);
        used = 0;
        cand.clear();
    }
    inline size_t find(u64 v) const {
        size_t i = hsh64(v) >> (64 - bits);
        while (key[i] && key[i] != v) i = (i + 1) & mask;
        return i;
    }
    inline void inc(u64 v) {
        size_t i = find(v);
        if (!key[i]) { key[i] = v; used++; }
        if (++cnt[i] == 2) { pos[i] = (int)cand.size(); cand.push_back(v); }
    }
    inline void dec(u64 v) {
        size_t i = find(v);
        if (--cnt[i] == 1) {
            int p = pos[i];
            u64 last = cand.back();
            cand.pop_back();
            if (last != v) { cand[p] = last; pos[find(last)] = p; }
            pos[i] = -1;
        }
    }
};

struct LateralWalker {
    static constexpr int MV = 600;
    static constexpr int MT = 1 << 14;
    static constexpr int HC = 4096;

    const PuzzleInput& P;
    u64 L;
    Rng rng;

    u64 val[MV]{};
    bool alive[MV]{}, isS[MV]{}, isT[MV]{};
    int apos[MV]{}, al[MV]{};
    u64 av[MV]{};
    int nal = 0;
    vector<int> freeS;
    int nStart = 0, one = -1;
    vector<int> startSlots;

    u64 hk[HC]{};
    int16_t hv[HC]{};
    int16_t ta[MT]{}, tb[MT]{}, tc[MT]{}, tx[MT]{};
    uint8_t tt[MT]{};
    int16_t tpa[MT]{}, tpb[MT]{}, tpc[MT]{};
    vector<int> freeT;
    int tHigh = 0, nTri = 0;

    vector<int> inc[MV];
    int deg[MV]{}, crit[MV]{};
    PairTable pt;
    vector<int> zeroed;
    int sup[MV]{};
    double pressure[MV]{};

    int16_t rem_[MT]{};
    uint8_t tk[MT]{};
    bool vis[MV]{};
    int que[MV]{};
    bool lost[MV]{}, gone[MV]{};
    vector<int> L1, Q1;
    vector<pair<int, int>> ns;
    int freeX = -1;

    int mark[MV]{}, mark2[MV]{}, mark3[MV]{}, ep = 0;
    vector<int> lst, U;

    LateralWalker(const PuzzleInput& p, u64 seed) : P(p), L(p.L), rng(seed) {
        for (int i = MV - 1; i >= 0; i--) freeS.push_back(i);
        for (int i = MT - 1; i >= 0; i--) freeT.push_back(i);
    }

    inline int look(u64 v) const {
        size_t i = hsh64(v) >> 52;
        while (hk[i]) { if (hk[i] == v) return hv[i]; i = (i + 1) & (HC - 1); }
        return -1;
    }
    void hput(u64 v, int s) {
        size_t i = hsh64(v) >> 52;
        while (hk[i]) i = (i + 1) & (HC - 1);
        hk[i] = v; hv[i] = (int16_t)s;
    }
    void hdel(u64 v) {
        size_t i = hsh64(v) >> 52;
        while (hk[i] != v) i = (i + 1) & (HC - 1);
        size_t j = i;
        for (;;) {
            j = (j + 1) & (HC - 1);
            if (!hk[j]) break;
            size_t k = hsh64(hk[j]) >> 52;
            if (((j - k) & (HC - 1)) >= ((j - i) & (HC - 1))) {
                hk[i] = hk[j]; hv[i] = hv[j]; i = j;
            }
        }
        hk[i] = 0;
    }
    inline bool fre(int x) const { return isS[x] || x == one; }
    inline bool derives(int t, int x) const { return ta[t] != tb[t] || tc[t] == x; }
    int sole(int x) const { for (int t : inc[x]) if (derives(t, x)) return t; return -1; }
    inline void critAdd(int t, int x, int d) {
        int a = ta[t], b = tb[t], c = tc[t];
        if (a != x) crit[a] += d;
        if (b != x && b != a) crit[b] += d;
        if (c != x) crit[c] += d;
    }
    void addTri(int a, int b, int c, int type) {
        if (freeT.empty()) return;
        int t = freeT.back(); freeT.pop_back(); tHigh = max(tHigh, t + 1); nTri++;
        int D[3], nd = 0; if (a == b) D[nd++] = c; else { D[0] = a; D[1] = b; D[2] = c; nd = 3; }
        for (int i = 0; i < nd; i++) if (!fre(D[i]) && deg[D[i]] == 1) critAdd(sole(D[i]), D[i], -1);
        ta[t] = (int16_t)a; tb[t] = (int16_t)b; tc[t] = (int16_t)c; tt[t] = (uint8_t)type; tx[t] = (int16_t)(a ^ b ^ c);
        tpa[t] = (int16_t)inc[a].size(); inc[a].push_back(t);
        if (b != a) { tpb[t] = (int16_t)inc[b].size(); inc[b].push_back(t); }
        tpc[t] = (int16_t)inc[c].size(); inc[c].push_back(t);
        for (int i = 0; i < nd; i++) { deg[D[i]]++; if (!fre(D[i]) && deg[D[i]] == 1) critAdd(t, D[i], +1); }
    }
    inline void unlinkAt(int x, int p) {
        int l = inc[x].back(); inc[x].pop_back();
        if (p == (int)inc[x].size()) return;
        inc[x][p] = l;
        if (ta[l] == x) tpa[l] = (int16_t)p;
        else if (tb[l] == x) tpb[l] = (int16_t)p;
        else tpc[l] = (int16_t)p;
    }
    void delTri(int t) {
        int a = ta[t], b = tb[t], c = tc[t];
        int D[3], nd = 0; if (a == b) D[nd++] = c; else { D[0] = a; D[1] = b; D[2] = c; nd = 3; }
        for (int i = 0; i < nd; i++) if (!fre(D[i]) && deg[D[i]] == 1) critAdd(t, D[i], -1);
        unlinkAt(a, tpa[t]); if (b != a) unlinkAt(b, tpb[t]); unlinkAt(c, tpc[t]);
        for (int i = 0; i < nd; i++) { deg[D[i]]--; if (!fre(D[i]) && deg[D[i]] == 1) critAdd(sole(D[i]), D[i], +1); }
        freeT.push_back(t); nTri--;
    }

    struct Rel { int y, z, k; };
    Rel rel[4 * MV]; int nrel = 0;
    void enumerate(u64 w) {
        nrel = 0; u64 Lw = L / w; int z;
        for (int i = 0; i < nal; i++) {
            u64 y = av[i]; int s = al[i];
            if (y <= L - w && (z = look(w + y)) >= 0) rel[nrel++] = {s, z, 0};
            if (w > y) {
                u64 d = w - y;
                if (d >= y && (z = look(d)) >= 0) rel[nrel++] = {s, z, 1};
                if (y > 1) { u64 q = w / y; if (q >= y && q * y == w && (z = look(q)) >= 0) rel[nrel++] = {s, z, 3}; }
            }
            if (w > 1 && y > 1 && y <= Lw && (z = look(w * y)) >= 0) rel[nrel++] = {s, z, 2};
        }
        if (w <= L - w && (z = look(w + w)) >= 0) rel[nrel++] = {-1, z, 4};
        if (w <= Lw && w > 1 && (z = look(w * w)) >= 0) rel[nrel++] = {-1, z, 5};
    }

    int addLight(u64 w) {
        int s = freeS.back(); freeS.pop_back();
        val[s] = w; alive[s] = true; apos[s] = nal; al[nal] = s; av[nal] = w; nal++;
        hput(w, s); deg[s] = 0; crit[s] = 0; inc[s].clear(); pressure[s] = 0.0;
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
        int p = apos[s]; nal--;
        if (p != nal) { al[p] = al[nal]; av[p] = av[nal]; apos[al[p]] = p; }
        alive[s] = false; freeS.push_back(s);
        if (s == one) one = -1;
    }
    template <bool ADD> inline void pairs(u64 w) {
        u64 Lw = L / w;
        auto f = [&](u64 r) { if (r >= 1 && r <= L) { if (ADD) pt.inc(r); else pt.dec(r); } };
        for (int i = 0; i < nal; i++) {
            u64 y = av[i];
            if (y <= L - w) f(w + y);
            if (y > 1 && w > 1 && y <= Lw) f(w * y);
            if (w > y) { f(w - y); if (y > 1) { u64 q = w / y; if (q * y == w) f(q); } }
            else if (y > w) { f(y - w); if (w > 1) { u64 q = y / w; if (q * w == y) f(q); } }
        }
        if (!(w & 1) && (w >> 1) >= 1) f(w >> 1);
        u64 r = (u64)sqrtl((long double)w); if (r * r == w && r > 1) f(r);
    }
    void rebuildPairs() {
        int b = 14;
        while ((1ULL << b) < (size_t)nal * nal * 5) b++;
        pt.init(min(b, 20));
        int n = nal;
        for (nal = 0; nal < n;) { u64 w = av[nal]; nal++; pairs<true>(w); }
    }
    void delFull(int s) { pairs<false>(val[s]); delLight(s); }

    bool closureOK() {
        memcpy(rem_, tx, sizeof(int16_t) * tHigh);
        memset(tk, 0, tHigh);
        memset(vis, 0, sizeof vis);
        int qh = 0, qt = 0;
        for (int i = 0; i < nStart; i++) { int s = startSlots[i]; vis[s] = true; que[qt++] = s; }
        if (one >= 0 && !vis[one]) { vis[one] = true; que[qt++] = one; }
        while (qh < qt) {
            int v = que[qh++];
            for (int t : inc[v]) {
                int th;
                if (ta[t] == tb[t]) { if (ta[t] != v) continue; th = tc[t]; }
                else { rem_[t] ^= v; if (++tk[t] != 2) continue; th = rem_[t]; }
                if (!vis[th]) { vis[th] = true; que[qt++] = th; }
            }
        }
        return qt == nal;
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
                if (ta[t] == tb[t]) { if (ta[t] != v) continue; th = tc[t]; }
                else { rem_[t] ^= v; if (++tk[t] != 2) continue; th = rem_[t]; }
                if (!vis[th]) { vis[th] = true; sup[th] = t; q.push_back(th); }
            }
        }
    }

    inline bool partnersOK(int t, int x) const {
        int a = ta[t], b = tb[t], c = tc[t];
        if (a == b) return c == x && !lost[a];
        return (a == x || !lost[a]) && (b == x || !lost[b]) && (c == x || !lost[c]);
    }
    bool tryRemove(int u) {
        L1.clear(); ns.clear(); L1.push_back(u); lost[u] = true;
        for (size_t h = 0; h < L1.size(); h++) {
            int v = L1[h];
            for (int t : inc[v]) {
                int a = ta[t], b = tb[t], c = tc[t];
                if (a != v && sup[a] == t && !lost[a] && a != freeX) { lost[a] = true; L1.push_back(a); }
                if (b != v && sup[b] == t && !lost[b] && b != freeX) { lost[b] = true; L1.push_back(b); }
                if (c != v && sup[c] == t && !lost[c] && c != freeX) { lost[c] = true; L1.push_back(c); }
            }
        }
        size_t need = L1.size() - 1; Q1.clear();
        for (size_t i = 1; i < L1.size(); i++) {
            int x = L1[i]; if (!lost[x]) continue;
            for (int t : inc[x]) if (partnersOK(t, x)) { lost[x] = false; ns.push_back({x, t}); Q1.push_back(x); break; }
            while (!Q1.empty()) {
                int v = Q1.back(); Q1.pop_back();
                for (int t : inc[v]) {
                    int a = ta[t], b = tb[t], c = tc[t];
                    for (int y : {a, b, c}) {
                        if (y != v && y != u && lost[y] && !gone[y] && partnersOK(t, y)) {
                            lost[y] = false; ns.push_back({y, t}); Q1.push_back(y);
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
        auto touch = [&](int t) { if (t < 0) return; for (int y : {ta[t], tb[t], tc[t]}) zeroed.push_back(y); };
        for (auto& [x, t] : ns) { touch(sup[x]); sup[x] = t; }
        touch(sup[u]);
        delFull(u);
    }
    inline bool removable(int u) const { return !isS[u] && !isT[u]; }

    bool loadSet(const vector<u64>& S) {
        while (nal) delLight(al[nal - 1]);
        memset(isS, 0, sizeof isS); memset(isT, 0, sizeof isT);
        nStart = 0; startSlots.clear(); one = -1;
        for (u64 v : P.starts) if (look(v) < 0) { nrel = 0; int s = addLight(v); isS[s] = true; startSlots.push_back(s); nStart++; }
        {
            vector<u64> st;
            for (int s : startSlots) st.push_back(val[s]);
            while (nal) delLight(al[nal - 1]);
            startSlots.clear(); nStart = 0;
            for (u64 v : st) {
                int s = freeS.back(); isS[s] = true; enumerate(v);
                int s2 = addLight(v); (void)s; startSlots.push_back(s2); nStart++;
            }
        }
        for (u64 v : S) {
            if (nal >= MV - 4) return false;
            if (look(v) < 0) { enumerate(v); addLight(v); }
        }
        for (u64 t : P.targets) {
            int s = look(t);
            if (s < 0) return false;
            isT[s] = true;
        }
        if (!closureOK()) return false;
        rebuildPairs();
        zeroed.clear();
        memset(lost, 0, sizeof lost);
        buildSupport();
        return true;
    }

    vector<u64> curSet() const {
        vector<u64> r;
        r.reserve(nal);
        for (int i = 0; i < nal; i++) if (!isS[al[i]]) r.push_back(av[i]);
        return r;
    }

    int cost() const { return nal - nStart; }

    int pruneZeroed(int keep) {
        int removed = 0;
        while (!zeroed.empty()) {
            int j = (int)rng(zeroed.size()); int u = zeroed[j]; zeroed[j] = zeroed.back(); zeroed.pop_back();
            if (u == keep || !alive[u] || !removable(u) || crit[u] != 0) continue;
            if (tryRemove(u)) { commitRemove(u); removed++; }
        }
        return removed;
    }

    bool lateralStep(int max_cost) {
        if (pt.cand.empty()) return false;
        if (pt.used > pt.mask * 0.6) rebuildPairs();
        for (int tries = 0; tries < 24; tries++) {
            u64 w = pt.cand[rng(pt.cand.size())];
            if (w <= 1 || w > L || look(w) >= 0) continue;
            enumerate(w);
            bool der = false;
            for (int i = 0; i < nrel; i++) if (rel[i].k < 4) { der = true; break; }
            if (!der || nrel < 2) continue;
            if (nal >= MV - 4 || nTri + nrel > MT - 16) continue;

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
                if (r.k < 4) { gain(r.y); gain(r.z); } else gain(r.z);
            }
            for (int p : lst) {
                int c = crit[p];
                if (c) {
                    for (int t : inc[p]) {
                        for (int x : {ta[t], tb[t], tc[t]}) {
                            if (x != p && !fre(x) && deg[x] == 1 && mark[x] == ep && derives(t, x) && mark3[x] != p) {
                                mark3[x] = p; c--;
                            }
                        }
                    }
                    for (int t : inc[p]) for (int x : {ta[t], tb[t], tc[t]}) mark3[x] = -1;
                }
                if (c <= 0) U.push_back(p);
            }
            if (U.empty() && cost() + 1 > max_cost) continue;

            // Sort U descending by pressure[u] (plus slight random tie break) so bottleneck values leave first!
            sort(U.begin(), U.end(), [&](int a, int b) {
                return pressure[a] > pressure[b];
            });

            zeroed.clear();
            int s = addLight(w);
            sup[s] = -1;
            int nd = 0;
            for (int t : inc[s]) if (derives(t, s) && rng(++nd) == 0) sup[s] = t;
            if (sup[s] < 0) { delLight(s); zeroed.clear(); continue; }

            int u = -1;
            // Try top pressure candidates first, with small randomness
            if (!U.empty()) {
                if (U.size() > 1 && rng(4) == 0) swap(U[0], U[rng(U.size())]);
                for (int x : U) {
                    if (crit[x] == 0 && tryRemove(x)) { u = x; break; }
                }
            }
            if (u < 0 && cost() > max_cost) {
                delLight(s);
                zeroed.clear();
                continue;
            }
            pairs<true>(w);
            if (u >= 0) {
                commitRemove(u);
                pruneZeroed(s);
                return true;
            } else {
                zeroed.clear();
                return true;
            }
        }
        return false;
    }

    void updatePressure(const ScheduleSol& sol, const ValueGraph& vg) {
        memset(pressure, 0, sizeof pressure);
        if (sol.seq.empty()) return;
        int n = (int)sol.seq.size();
        vector<int> birth(vg.NV, -1), lastU(vg.NV, -1);
        for (int i = 0; i < n; i++) {
            int x = sol.seq[i];
            birth[x] = i;
            const auto& r = sol.rec[x];
            if (!(x == vg.one_id && r.op == '/' && r.a == r.b)) {
                lastU[r.a] = max(lastU[r.a], i);
                lastU[r.b] = max(lastU[r.b], i);
            }
        }
        vector<int> step_need;
        int pk; ll ov, sc;
        vg.evaluate(sol.seq, sol.rec, P.regs, pk, ov, sc, &step_need);
        for (int v = vg.NS; v < vg.NV; v++) {
            if (birth[v] < 0 || lastU[v] <= birth[v]) continue;
            int slot = look(vg.vals[v]);
            if (slot < 0) continue;
            double pr = 0.0;
            for (int i = birth[v] + 1; i <= lastU[v]; i++) {
                if (step_need[i] >= pk) pr += 4.0;
                else if (step_need[i] >= pk - 1) pr += 1.0;
            }
            pr += 0.01 * (double)(lastU[v] - birth[v]);
            pressure[slot] = pr;
        }
    }
};

// ---------- Stage 3: Selective 1-op Rematerialization Rescue ----------
static bool tryRematerializeRescue(const ValueGraph& vg, const ScheduleSol& sol,
                                   vector<array<int, 4>>& out_prog) {
    if (sol.peak_live != vg.P.regs + 1) return false;
    if ((int)sol.seq.size() > vg.P.cur_best - 2) return false;

    int n = (int)sol.seq.size();
    vector<int> step_need;
    int pk; ll ov, sc;
    vg.evaluate(sol.seq, sol.rec, vg.P.regs, pk, ov, sc, &step_need);
    if (pk != vg.P.regs + 1) return false;

    int s_min = n, s_max = -1;
    for (int i = 0; i < n; i++) {
        if (step_need[i] == pk) {
            s_min = min(s_min, i);
            s_max = max(s_max, i);
        }
    }
    if (s_max < s_min) return false;

    vector<int> birth(vg.NV, -1), lastU(vg.NV, -1);
    vector<vector<int>> use_steps(vg.NV);
    for (int i = 0; i < n; i++) {
        int x = sol.seq[i];
        birth[x] = i;
        const auto& r = sol.rec[x];
        if (!(x == vg.one_id && r.op == '/' && r.a == r.b)) {
            use_steps[r.a].push_back(i);
            lastU[r.a] = i;
            if (r.b != r.a) {
                use_steps[r.b].push_back(i);
                lastU[r.b] = i;
            }
        }
    }

    // For every value x live across [s_min, s_max] with NO uses inside [s_min, s_max]
    for (int x = 0; x < vg.NV; x++) {
        if (birth[x] >= s_min || lastU[x] <= s_max) continue;
        bool used_in_peak = false;
        int u_prev = -1, u_next = n;
        for (int u : use_steps[x]) {
            if (u >= s_min && u <= s_max) { used_in_peak = true; break; }
            if (u < s_min) u_prev = max(u_prev, u);
            if (u > s_max) u_next = min(u_next, u);
        }
        if (used_in_peak || u_next >= n) continue;

        // Gather candidate recipes for x (if x is a start, search triples that produce x)
        vector<Recipe> cand_recs;
        if (vg.is_start[x]) {
            u64 xv = vg.vals[x];
            for (int a = 0; a < vg.NV; a++) {
                u64 va = vg.vals[a];
                for (int b = a; b < vg.NV; b++) {
                    u64 vb = vg.vals[b];
                    if (va <= vg.P.L - vb && va + vb == xv) cand_recs.push_back({a, b, '+'});
                    if (va > 1 && vb > 1 && va <= vg.P.L / vb && va * vb == xv) cand_recs.push_back({a, b, '*'});
                }
                if (va > xv) {
                    auto it = vg.val_to_id.find(va - xv);
                    if (it != vg.val_to_id.end() && a != x && it->second != x) cand_recs.push_back({a, it->second, '-'});
                }
                if (va > xv && va % xv == 0) {
                    auto it = vg.val_to_id.find(va / xv);
                    if (it != vg.val_to_id.end() && a != x && it->second != x) cand_recs.push_back({a, it->second, '/'});
                }
            }
            if (xv == 1) cand_recs.push_back({0, 0, '/'});
        } else {
            cand_recs = vg.recipes[x];
        }

        for (const auto& rx : cand_recs) {
            int lo_ins = s_max + 1;
            if (!(x == vg.one_id && rx.op == '/' && rx.a == rx.b)) {
                if (birth[rx.a] >= u_next || birth[rx.b] >= u_next) continue;
                lo_ins = max(lo_ins, max(birth[rx.a], birth[rx.b]) + 1);
            }
            if (lo_ins > u_next) continue;

            // Try inserting duplicate at lo_ins and at u_next
            for (int ins_pos : {lo_ins, u_next}) {
                // Simulate exact peak_live and register allocation of n+1 steps!
                // New node id is NV (value = vals[x])
                int n2 = n + 1;
                vector<int> seq2;
                seq2.reserve(n2);
                for (int i = 0; i < ins_pos; i++) seq2.push_back(sol.seq[i]);
                seq2.push_back(vg.NV); // duplicate of x
                for (int i = ins_pos; i < n; i++) seq2.push_back(sol.seq[i]);

                vector<Recipe> rec2(vg.NV + 1);
                for (int i = 0; i < vg.NV; i++) rec2[i] = sol.rec[i];
                rec2[vg.NV] = rx;

                vector<int> lastU2(vg.NV + 1, -1);
                for (int i = 0; i < n2; i++) {
                    int node = seq2[i];
                    if (node == vg.NV) {
                        if (!(x == vg.one_id && rx.op == '/' && rx.a == rx.b)) {
                            lastU2[rx.a] = max(lastU2[rx.a], i);
                            lastU2[rx.b] = max(lastU2[rx.b], i);
                        }
                    } else {
                        const auto& r = rec2[node];
                        if (!(node == vg.one_id && r.op == '/' && r.a == r.b)) {
                            int ra = (r.a == x && i > ins_pos) ? vg.NV : r.a;
                            int rb = (r.b == x && i > ins_pos) ? vg.NV : r.b;
                            lastU2[ra] = max(lastU2[ra], i);
                            lastU2[rb] = max(lastU2[rb], i);
                        }
                    }
                }

                vector<int> die2(n2 + 1, 0);
                int cur = 0;
                for (int s = 0; s < vg.NS; s++) {
                    if (lastU2[s] >= 0) { cur++; die2[lastU2[s]]++; }
                }
                int pk2 = 0;
                for (int i = 0; i < n2; i++) {
                    int nd = cur - die2[i] + 1;
                    if (nd > pk2) pk2 = nd;
                    cur -= die2[i];
                    if (lastU2[seq2[i]] > i) { cur++; die2[lastU2[seq2[i]]]++; }
                }
                if (pk2 <= vg.P.regs) {
                    // Emit registers!
                    vector<int> reg(vg.NV + 1, -1), occ(vg.P.regs, -1);
                    for (int s = 0; s < vg.NS; s++) {
                        if (lastU2[s] >= 0) {
                            int rg = vg.start_reg[s];
                            if (rg >= vg.P.regs) { pk2 = 999; break; }
                            reg[s] = rg; occ[rg] = s;
                        }
                    }
                    if (pk2 > vg.P.regs) continue;
                    vector<array<int, 4>> prog2;
                    prog2.reserve(n2);
                    bool ok = true;
                    for (int i = 0; i < n2; i++) {
                        int node = seq2[i];
                        const auto& r = rec2[node];
                        int orig_x = (node == vg.NV) ? x : node;
                        int r1 = -1, r2 = -1;
                        if (orig_x == vg.one_id && r.op == '/' && r.a == r.b) {
                            for (int rg = 0; rg < vg.P.regs; rg++) if (occ[rg] >= 0) { r1 = r2 = rg; break; }
                            if (r1 < 0) {
                                if (i == 0 && vg.NS > 0) r1 = r2 = vg.start_reg[0];
                                else { ok = false; break; }
                            }
                        } else {
                            int ra = (node != vg.NV && r.a == x && i > ins_pos) ? vg.NV : r.a;
                            int rb = (node != vg.NV && r.b == x && i > ins_pos) ? vg.NV : r.b;
                            r1 = reg[ra]; r2 = reg[rb];
                            if (r1 < 0 || r2 < 0) { ok = false; break; }
                            if (lastU2[ra] == i) occ[r1] = -1;
                            if (lastU2[rb] == i) occ[r2] = -1;
                        }
                        int d = -1;
                        for (int rg = 0; rg < vg.P.regs; rg++) if (occ[rg] < 0) { d = rg; break; }
                        if (d < 0) { ok = false; break; }
                        prog2.push_back({(int)r.op, r1, r2, d});
                        reg[node] = d;
                        if (lastU2[node] > i) occ[d] = node;
                    }
                    if (ok && verifyProgram(vg.P, prog2)) {
                        out_prog = std::move(prog2);
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

// ---------- Full Solver Driver for One Puzzle ----------
struct SolveResult {
    string status = "FAIL";
    string id;
    int old_len = 0;
    int len = 0;
    int peak_live = 999;
    string stage = "none";
    double elapsed = 0.0;
    vector<array<int, 4>> prog;
};

static string formatProgramJson(const vector<array<int, 4>>& prog) {
    string s = "[";
    for (size_t i = 0; i < prog.size(); i++) {
        char buf[64];
        snprintf(buf, sizeof buf, "%s[\"%c\",%d,%d,%d]",
                 i ? "," : "", (char)prog[i][0], prog[i][1], prog[i][2], prog[i][3]);
        s += buf;
    }
    s += "]";
    return s;
}

static SolveResult solveOnePuzzle(const PuzzleInput& P, int num_threads, double total_time, int beam_w) {
    double t_start = now_sec();
    SolveResult res;
    res.id = P.id;
    res.old_len = P.cur_best;

    ValueGraph vg0(P);
    if (!vg0.init(P.values)) {
        res.status = "INVALID_VALUESET";
        res.elapsed = now_sec() - t_start;
        return res;
    }

    // Budget split: 50% Stage 1 (SA + Beam), 48% Stage 2 (Lateral walk if needed), 2% Stage 3 (Remat)
    double t_s1 = total_time * 0.50;
    double t_s2 = total_time * 0.48;
    if (total_time <= 2.5) {
        t_s1 = total_time * 0.65;
        t_s2 = total_time * 0.35;
    }

    atomic<bool> solved(false);
    mutex mtx;
    vector<ScheduleSol> top_sols;
    ScheduleSol global_best;

    // Stage 1 workers
    auto workerS1 = [&](int tid) {
        Rng rng(splitmix64((u64)tid * 999983ULL + 1234567ULL + (u64)P.L));
        ScheduleSol s1;
        // Thread 0 & 1 also seed directly from P.values order (which preserves near-optimal topo/recipes!)
        if (tid < 2) {
            vector<Recipe> orec;
            vector<int> oseq;
            if (vg0.buildOrderSeeded(P.values, rng, orec, oseq)) {
                int pk; ll ov, sc;
                vg0.evaluate(oseq, orec, P.regs, pk, ov, sc);
                s1.seq = oseq; s1.rec = orec; s1.peak_live = pk; s1.overflow_sum = ov; s1.score = sc;
                if (pk <= P.regs && vg0.emitProgram(oseq, orec, s1.prog)) {
                    solved.store(true, memory_order_relaxed);
                }
                if (!solved.load(memory_order_relaxed)) {
                    ScheduleSol sb = vg0.runWideBeam(orec, beam_w, rng.next(), solved);
                    if (!sb.seq.empty() && sb.score < s1.score) s1 = sb;
                }
            }
        }
        // Phase 1A: Demand-Driven SA (35% of Stage 1)
        if (!solved.load(memory_order_relaxed)) {
            ScheduleSol sd = vg0.runDemandSA(rng, t_s1 * 0.35, solved);
            if (!sd.seq.empty() && sd.score < s1.score) s1 = sd;
        }
        if (!s1.seq.empty()) {
            // Phase 1B: Topo Block-Swap SA (35% of Stage 1)
            if (!solved.load(memory_order_relaxed)) {
                vg0.runTopoSA(rng, s1, t_s1 * 0.35, solved);
            }
            // Phase 1C: Wide Zobrist Beam on s1's best recipe set
            if (!solved.load(memory_order_relaxed)) {
                ScheduleSol sb = vg0.runWideBeam(s1.rec, beam_w, rng.next(), solved);
                if (!sb.seq.empty() && sb.score < s1.score) s1 = sb;
            }
            if (!solved.load(memory_order_relaxed) && !s1.seq.empty()) {
                vg0.runTopoSA(rng, s1, max(0.05, t_start + t_s1 - now_sec()), solved);
            }
            lock_guard<mutex> lk(mtx);
            top_sols.push_back(s1);
            if (s1.score < global_best.score) global_best = s1;
        }
    };

    vector<thread> threads;
    for (int t = 0; t < num_threads; t++) threads.emplace_back(workerS1, t);
    for (auto& th : threads) th.join();

    if (!global_best.prog.empty() && verifyProgram(P, global_best.prog)) {
        res.status = "OK";
        res.len = (int)global_best.prog.size();
        res.peak_live = global_best.peak_live;
        res.stage = "stage1";
        res.prog = std::move(global_best.prog);
        res.elapsed = now_sec() - t_start;
        return res;
    }

    // Stage 3 quick check right after Stage 1 if peak_live == regs + 1 and |V| <= cur_best - 2
    for (const auto& s : top_sols) {
        if (s.peak_live == P.regs + 1 && (int)s.seq.size() <= P.cur_best - 2) {
            vector<array<int, 4>> rprog;
            if (tryRematerializeRescue(vg0, s, rprog)) {
                res.status = "OK";
                res.len = (int)rprog.size();
                res.peak_live = P.regs;
                res.stage = "stage3_s1";
                res.prog = std::move(rprog);
                res.elapsed = now_sec() - t_start;
                return res;
            }
        }
    }

    // Stage 2: Fixed-Size Lateral Min-Peak ValueSet Walk
    double rem_time = (t_start + total_time) - now_sec();
    if (rem_time > 0.1 && t_s2 > 0.05) {
        double s2_deadline = min(t_start + total_time - 0.05, now_sec() + t_s2);
        auto workerS2 = [&](int tid) {
            Rng rng(splitmix64((u64)tid * 1000003ULL + 7654321ULL));
            LateralWalker lw(P, rng.next());
            if (!lw.loadSet(P.values)) return;

            ValueGraph vg_cur(P);
            ScheduleSol cur_sol = global_best;
            if (vg_cur.init(lw.curSet())) lw.updatePressure(cur_sol, vg_cur);

            int target_cost = lw.cost();
            int best_pk = cur_sol.peak_live;
            ll best_sc = cur_sol.score;
            vector<u64> best_V = lw.curSet();
            int stale = 0;

            while (now_sec() < s2_deadline && !solved.load(memory_order_relaxed)) {
                int burst = 1 + (int)rng(6);
                int moved = 0;
                for (int b = 0; b < burst; b++) {
                    // Allow temporary +1 on non-final step of burst to unlock 2-for-2 swaps
                    int cap_b = (b + 1 < burst) ? (target_cost + 1) : target_cost;
                    if (lw.lateralStep(cap_b)) moved++;
                }
                if (lw.cost() > target_cost) {
                    if (!lw.lateralStep(target_cost)) {
                        lw.loadSet(best_V);
                        continue;
                    }
                }
                if (moved == 0) {
                    lw.loadSet(best_V);
                    continue;
                }
                vector<u64> V_now = lw.curSet();
                ValueGraph vg_now(P);
                if (!vg_now.init(V_now)) {
                    lw.loadSet(best_V);
                    continue;
                }

                // Fast 3ms evaluation first; deeper 50ms check if promising or shrunk
                double eval_t = (lw.cost() < target_cost) ? min(0.5, max(0.05, s2_deadline - now_sec())) : 0.004;
                atomic<bool> local_stop(false);
                ScheduleSol s_now = vg_now.runDemandSA(rng, eval_t * 0.5, local_stop);
                if (!s_now.seq.empty() && !local_stop.load()) {
                    vg_now.runTopoSA(rng, s_now, eval_t * 0.5, local_stop);
                }
                if (!s_now.seq.empty() && s_now.peak_live > P.regs && (s_now.peak_live <= best_pk || lw.cost() < target_cost)) {
                    vg_now.runTopoSA(rng, s_now, 0.04, local_stop);
                    if (!local_stop.load() && s_now.peak_live > P.regs) {
                        ScheduleSol sb = vg_now.runWideBeam(s_now.rec, min(beam_w, 512), rng.next(), local_stop);
                        if (!sb.seq.empty() && sb.score < s_now.score) s_now = sb;
                    }
                }

                if (!s_now.prog.empty() && verifyProgram(P, s_now.prog)) {
                    lock_guard<mutex> lk(mtx);
                    if (!solved.exchange(true)) {
                        res.status = "OK";
                        res.len = (int)s_now.prog.size();
                        res.peak_live = s_now.peak_live;
                        res.stage = "stage2";
                        res.prog = std::move(s_now.prog);
                    }
                    return;
                }

                if (!s_now.seq.empty() && s_now.peak_live == P.regs + 1 && (int)s_now.seq.size() <= P.cur_best - 2) {
                    vector<array<int, 4>> rprog;
                    if (tryRematerializeRescue(vg_now, s_now, rprog)) {
                        lock_guard<mutex> lk(mtx);
                        if (!solved.exchange(true)) {
                            res.status = "OK";
                            res.len = (int)rprog.size();
                            res.peak_live = P.regs;
                            res.stage = "stage3_s2";
                            res.prog = std::move(rprog);
                        }
                        return;
                    }
                }

                if (!s_now.seq.empty()) {
                    if (lw.cost() < target_cost || s_now.score < best_sc) {
                        if (lw.cost() < target_cost) target_cost = lw.cost();
                        best_pk = min(best_pk, s_now.peak_live);
                        best_sc = s_now.score;
                        best_V = V_now;
                        stale = 0;
                        lw.updatePressure(s_now, vg_now);
                        lock_guard<mutex> lk(mtx);
                        if (s_now.score < global_best.score) global_best = s_now;
                    } else {
                        stale++;
                        if (stale >= 12) {
                            lw.loadSet(best_V);
                            stale = 0;
                        } else {
                            lw.updatePressure(s_now, vg_now);
                        }
                    }
                }
            }
        };

        vector<thread> th2;
        for (int t = 0; t < num_threads; t++) th2.emplace_back(workerS2, t);
        for (auto& th : th2) th.join();
    }

    if (res.status == "OK") {
        res.elapsed = now_sec() - t_start;
        return res;
    }

    res.status = "FAIL_PEAK";
    res.len = (int)global_best.seq.size();
    res.peak_live = global_best.peak_live;
    res.stage = "none";
    res.elapsed = now_sec() - t_start;
    return res;
}

int main(int argc, char** argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int threads = 1;
    double time_per_puzzle = 5.0;
    int beam_w = 1024;
    string input_path = "";

    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        if (a == "--threads" && i + 1 < argc) threads = max(1, min(6, atoi(argv[++i])));
        else if (a == "--time" && i + 1 < argc) time_per_puzzle = atof(argv[++i]);
        else if (a == "--beam" && i + 1 < argc) beam_w = max(64, min(4096, atoi(argv[++i])));
        else if (a == "--input" && i + 1 < argc) input_path = argv[++i];
    }

    istream* pin = &cin;
    ifstream fin;
    if (!input_path.empty()) {
        fin.open(input_path);
        if (!fin) {
            cerr << "Failed to open input file: " << input_path << "\n";
            return 1;
        }
        pin = &fin;
    }

    string line;
    while (getline(*pin, line)) {
        PuzzleInput P;
        if (!parseLine(line, P)) continue;
        SolveResult r = solveOnePuzzle(P, threads, time_per_puzzle, beam_w);
        cout << "{\"id\":\"" << r.id << "\",\"status\":\"" << r.status
             << "\",\"old_len\":" << r.old_len
             << ",\"len\":" << r.len
             << ",\"peak_live\":" << r.peak_live
             << ",\"stage\":\"" << r.stage
             << "\",\"elapsed\":" << fixed << setprecision(3) << r.elapsed;
        if (r.status == "OK") {
            cout << ",\"program\":" << formatProgramJson(r.prog);
        }
        cout << "}\n" << flush;
    }
    return 0;
}
