// synth22_v2: Lazy-DAG + Sorted Dictionary Beam Search + Upgrades (Model 22)
// Combines konbu17's lazy DAG & sorted R0/R1/R2 reductions with:
//   1. Uncapped 3-op near-product abs(v - a*b) for a in R0, b in R2 (cost 4).
//   2. 3-op Terminal MITM: R2 op R0 and R1 op R1 (on top-8 beam nodes per layer).
//   3. Dynamic cheapest-target-first ordering (--order 1) + palette modes (--palette-mode 0|1).
//   4. Multi-trial cost-aware Belady register allocation + built-in verifyProgram().
#include <bits/stdc++.h>
using namespace std;
using Int = int64_t;

struct Puzzle {
    string id;
    Int limit;
    vector<Int> starts, targets;
    int regs;
};

static bool readBlock(istream& in, Puzzle& p) {
    string tag;
    if (!(in >> tag) || tag != "P") return false;
    int k, m;
    in >> p.id >> k;
    p.starts.resize(k);
    for (auto& x : p.starts) in >> x;
    in >> m;
    p.targets.resize(m);
    for (auto& x : p.targets) in >> x;
    int n;
    in >> p.limit >> p.regs >> n;
    for (int i = 0; i < n; i++) {
        string op; int a, b, d;
        in >> op >> a >> b >> d;
    }
    while (in >> ws) {
        if (in.peek() != 'A') break;
        string atag, apid; int an;
        in >> atag >> apid >> an;
        for (int i = 0; i < an; i++) {
            string op; int a, b, d;
            in >> op >> a >> b >> d;
        }
    }
    return true;
}

static bool verifyProgram(const Puzzle& P, const vector<array<int, 4>>& prog) {
    if (prog.size() > 4096) return false;
    vector<Int> regs(P.regs, 0);
    vector<char> def(P.regs, 0);
    unordered_set<Int> seen;
    seen.reserve(prog.size() * 2 + P.starts.size() + 16);
    for (size_t i = 0; i < P.starts.size(); i++) {
        if ((int)i >= P.regs || P.starts[i] <= 0 || P.starts[i] > P.limit) return false;
        regs[i] = P.starts[i];
        def[i] = 1;
        seen.insert(P.starts[i]);
    }
    for (const auto& ins : prog) {
        int op = ins[0], i = ins[1], j = ins[2], d = ins[3];
        if (i < 0 || j < 0 || d < 0 || i >= P.regs || j >= P.regs || d >= P.regs) return false;
        if (!def[i] || !def[j]) return false;
        Int a = regs[i], b = regs[j], v = 0;
        if (op == '+') { if (a > P.limit - b) return false; v = a + b; }
        else if (op == '-') { if (a <= b) return false; v = a - b; }
        else if (op == '*') { if (b != 0 && a > P.limit / b) return false; v = a * b; }
        else if (op == '/') { if (b == 0 || a % b != 0) return false; v = a / b; }
        else return false;
        if (v < 1 || v > P.limit) return false;
        regs[d] = v;
        def[d] = 1;
        seen.insert(v);
    }
    for (Int t : P.targets) if (!seen.count(t)) return false;
    return true;
}

struct Expr {
    Int v;
    int a = -1, b = -1;
    char op = 0;
    int cost = 0;
};

static inline Int applyOp(char op, Int a, Int b) {
    if (op == '+') return a + b;
    if (op == '-') return a - b;
    if (op == '/') return a / b;
    return a * b;
}

struct Index {
    vector<Int> keys;
    vector<int> ids, used;
    size_t mask;
    explicit Index(int bits) : keys(1ULL << bits, 0), ids(keys.size(), -1), mask(keys.size() - 1) {}
    inline size_t slot(Int v) const {
        uint64_t h = uint64_t(v) * 0x9e3779b97f4a7c15ULL;
        h ^= h >> 31;
        size_t i = h & mask;
        while (keys[i] && keys[i] != v) i = (i + 1) & mask;
        return i;
    }
    inline int get(Int v) const {
        size_t i = slot(v);
        return keys[i] ? ids[i] : -1;
    }
    inline bool insert(Int v, int id) {
        size_t i = slot(v);
        if (keys[i] || used.size() * 8 > keys.size() * 7) return false;
        used.push_back((int)i);
        keys[i] = v;
        ids[i] = id;
        return true;
    }
    void clear() {
        for (int i : used) keys[i] = 0;
        used.clear();
    }
};

struct Dictionary {
    Int limit;
    Index index;
    vector<Expr> e;
    array<vector<pair<Int, int>>, 3> sorted;
    int n0 = 0, n1 = 0;
    explicit Dictionary(Int limit, int indexBits = 21) : limit(limit), index(indexBits) {}

    inline void add(Int v, int a, int b, char op, int cost) {
        if (v > 0 && v <= limit && index.insert(v, (int)e.size()))
            e.push_back({v, a, b, op, cost});
    }
    inline void combine(int i, int j, int cost) {
        Int a = e[i].v, b = e[j].v;
        if (a <= limit - b) add(a + b, i, j, '+', cost);
        if (a != b) add(llabs(a - b), a > b ? i : j, a > b ? j : i, '-', cost);
        if (b > 0 && a <= limit / b) add(a * b, i, j, '*', cost);
        if (a > b && b > 0 && a % b == 0) add(a / b, i, j, '/', cost);
        if (b > a && a > 0 && b % a == 0) add(b / a, j, i, '/', cost);
    }
    void build(const vector<Int>& leaves) {
        index.clear();
        e.clear();
        for (auto& s : sorted) s.clear();
        for (Int v : leaves) add(v, -1, -1, 0, 0);
        n0 = (int)e.size();
        for (int i = 0; i < n0; i++)
            for (int j = 0; j <= i; j++)
                combine(i, j, 1);
        n1 = (int)e.size();
        for (int i = n0; i < n1; i++)
            for (int j = 0; j < n0; j++)
                combine(i, j, 2);
        for (int i = 0; i < (int)e.size(); i++)
            sorted[e[i].cost].emplace_back(e[i].v, i);
        for (auto& s : sorted) sort(s.begin(), s.end());
    }
};

struct Link {
    int factor = -1, factor2 = -1, atom = -1;
    char op = '+';
};

struct BState {
    Int v;
    int cost = 0, parent = -1;
    Link link;
    double rank = 0;
};

struct Search {
    Dictionary& d;
    int width;
    double alpha;
    int best = 1000, end = -1, terminal = -1;
    // Optional 2-part terminal: termVal = d[termA] termOp d[termB]
    int termA = -1, termB = -1;
    char termOp = 0;
    vector<BState> history, next;
    unordered_map<Int, int> visited;

    Search(Dictionary& d, int width, double alpha) : d(d), width(width), alpha(alpha) {}

    inline int expr_cost(int id) const { return id < 0 ? 0 : 1 + d.e[id].cost; }

    void offer(int p, Int v, int f, int a, char op, int f2 = -1) {
        if (v <= 0 || v > d.limit) return;
        int cost = history[p].cost + expr_cost(f) + expr_cost(f2) + expr_cost(a);
        if (cost >= best) return;
        int t = d.index.get(v);
        if (t >= 0) {
            if (cost + d.e[t].cost < best) {
                best = cost + d.e[t].cost;
                end = (int)history.size();
                terminal = t;
                termA = termB = -1;
                termOp = 0;
                history.push_back({v, cost, p, {f, f2, a, op}, 0});
            }
            return;
        }
        if (cost + 3 >= best || v >= history[p].v) return;
        double rank = cost + alpha * log2(double(v));
        if ((int)next.size() == width && rank >= next.back().rank) return;
        auto prev = visited.find(v);
        if (prev != visited.end() && prev->second <= cost) return;
        for (auto it = next.begin(); it != next.end(); ++it) {
            if (it->v == v) {
                if (it->cost <= cost) return;
                next.erase(it);
                break;
            }
        }
        BState s{v, cost, p, {f, f2, a, op}, rank};
        auto it = upper_bound(next.begin(), next.end(), rank, [](double k, const BState& x) { return k < x.rank; });
        next.insert(it, s);
        if ((int)next.size() > width) next.pop_back();
    }

    void offerTerm2(int p, char op, int idA, int idB) {
        int tot = history[p].cost + 1 + d.e[idA].cost + d.e[idB].cost;
        if (tot < best) {
            best = tot;
            end = p;
            terminal = -1;
            termOp = op;
            termA = idA;
            termB = idB;
        }
    }

    void checkTerm3(int p, bool allowR1xR1) {
        Int v = history[p].v;
        int c = history[p].cost;
        if (c + 3 >= best) return;
        // R2 op R0 (fast: n0 <= 80 lookups)
        for (int i = 0; i < d.n0; i++) {
            Int b = d.e[i].v;
            auto chk = [&](Int w, char op, bool rev) {
                if (w <= 0 || w > d.limit) return;
                int idw = d.index.get(w);
                if (idw >= 0 && c + 1 + d.e[idw].cost < best) {
                    offerTerm2(p, op, rev ? i : idw, rev ? idw : i);
                }
            };
            if (v > b) chk(v - b, '+', false);
            if (v <= d.limit - b) chk(v + b, '-', false);
            if (b > v) chk(b - v, '-', true);
            if (b > 1 && v % b == 0) chk(v / b, '*', false);
            if (b > 1 && v <= d.limit / b) chk(v * b, '/', false);
            if (b > v && b % v == 0) chk(b / v, '/', true);
        }
        if (!allowR1xR1 || c + 3 >= best) return;
        // R1 op R1 MITM (~25M combinations in 3 ops)
        for (int i = d.n0; i < d.n1 && c + 3 < best; i++) {
            Int x = d.e[i].v;
            auto chk1 = [&](Int w, char op, bool rev) {
                if (w <= 0 || w > d.limit) return;
                int idw = d.index.get(w);
                if (idw >= d.n0 && idw < d.n1 && c + 3 < best) {
                    offerTerm2(p, op, rev ? i : idw, rev ? idw : i);
                }
            };
            if (v > x) chk1(v - x, '+', false);
            if (v <= d.limit - x) chk1(v + x, '-', false);
            if (x > v) chk1(x - v, '-', true);
            if (x > 1 && v % x == 0) chk1(v / x, '*', false);
            if (x > 1 && v <= d.limit / x) chk1(v * x, '/', false);
            if (x > v && x % v == 0) chk1(x / v, '/', true);
        }
    }

    void shifted(int p, Int diff, int atom, char op) {
        int k = __builtin_ctzll((uint64_t)diff);
        while (k >= 4) {
            int f = d.index.get(Int(1) << k);
            if (f >= 0) {
                offer(p, diff >> k, f, atom, op);
                break;
            }
            k--;
        }
    }

    void expand(int p, bool allowR1xR1) {
        checkTerm3(p, allowR1xR1);
        Int v = history[p].v;
        if (history[p].cost + 3 >= best) return;

        // Nearest-neighbor subtraction over sorted[0..2]
        for (auto& arr : d.sorted) {
            auto it = lower_bound(arr.begin(), arr.end(), make_pair(v, -1));
            for (int k = -5; k < 5; k++) {
                auto pos = (it - arr.begin()) + k;
                if (pos < 0 || pos >= (ptrdiff_t)arr.size()) continue;
                auto [a, id] = arr[pos];
                if (a != v) offer(p, llabs(v - a), -1, id, v > a ? '+' : 'r');
            }
        }

        for (int i = 0; i < d.n1; i++) {
            Int a = d.e[i].v;
            if (a == 1) continue;
            Int diff = llabs(v - a);
            if (diff) {
                if (d.index.get(diff) >= 0) offer(p, diff, -1, i, v > a ? '+' : 'r');
                if (v > a && (diff & 15) == 0) shifted(p, diff, i, '+');
                if (a > v && (diff & 15) == 0) shifted(p, diff, i, 'r');
            }
            if (a <= d.limit - v) {
                if (d.index.get(a + v) >= 0) offer(p, a + v, -1, i, '-');
                if (((a + v) & 15) == 0) shifted(p, a + v, i, '-');
            }
            if (a >= v) continue;
            Int q = v / a, r = v % a;
            if (!r) {
                offer(p, q, i, -1, '+');
                continue;
            }
            int rid = d.index.get(r);
            if (rid >= 0) offer(p, q, i, rid, '+');
            if (a - r <= d.limit - v) {
                rid = d.index.get(a - r);
                if (rid >= 0) offer(p, q + 1, i, rid, '-');
            }
            // Near-product abs(v - a * b) over sorted[0..2] (uncapped 3-op for a in R0, b in R2!)
            if (i < d.n0 && q > 64) {
                for (int c = 0; c <= 2; c++) {
                    const auto& arr = d.sorted[c];
                    auto it = lower_bound(arr.begin(), arr.end(), make_pair(q, -1));
                    for (int k = -2; k <= 1; k++) {
                        auto pos = (it - arr.begin()) + k;
                        if (pos < 0 || pos >= (ptrdiff_t)arr.size()) continue;
                        auto [b, bi] = arr[pos];
                        if (b > d.limit / a) continue;
                        Int mul = a * b;
                        if (mul == v) continue;
                        int id = d.index.get(mul);
                        if (id >= 0) {
                            offer(p, llabs(mul - v), -1, id, mul < v ? '+' : 'r');
                        } else if (c == 2 && history[p].cost + 4 < best) {
                            // Uncapped 3-op product-diff: mul = d[i] * d[bi]
                            offer(p, llabs(mul - v), i, -1, mul < v ? '+' : 'r', bi);
                        }
                    }
                }
            }
        }
    }

    void run(Int target) {
        history.push_back({target, 0, -1, {}});
        int id = d.index.get(target);
        if (id >= 0) {
            end = 0;
            terminal = id;
            best = d.e[id].cost;
            return;
        }
        vector<int> front{0};
        for (int depth = 0; depth < 20 && !front.empty(); depth++) {
            next.clear();
            for (size_t fi = 0; fi < front.size(); fi++) {
                int p = front[fi];
                if (history[p].cost + 3 < best)
                    expand(p, fi < 8 || width <= 8);
            }
            front.clear();
            for (const BState& s : next) {
                if (s.cost + 3 >= best) continue;
                visited[s.v] = s.cost;
                front.push_back((int)history.size());
                history.push_back(s);
            }
        }
    }
};

struct Builder {
    const Puzzle& P;
    Int limit;
    vector<Int> palette, order;
    map<Int, Expr> defs;
    map<Int, pair<Int, Int>> args;
    int width, nDone, nRecent, palMode, orderMode;
    double alpha;
    uint64_t seed;

    Builder(const Puzzle& p, int w, double al, int nd, int nr, int pm, int om, uint64_t sd)
        : P(p), limit(p.limit), width(w), nDone(nd), nRecent(nr), palMode(pm), orderMode(om), alpha(al), seed(sd) {}

    Int make(char op, Int a, Int b) {
        Int v = applyOp(op, a, b);
        if (v <= 0 || v > limit) throw runtime_error("invalid construction");
        if (!defs.count(v)) {
            defs[v] = {v, -1, -1, op};
            args[v] = {a, b};
            order.push_back(v);
        }
        return v;
    }

    Int power(int k) {
        Int v = Int(1) << k;
        if (defs.count(v)) return v;
        if (k == 1) return make('+', 1, 1);
        Int right = power(k - k / 2);
        Int left = power(k / 2);
        return make('*', left, right);
    }

    Int binary(Int v) {
        if (defs.count(v)) return v;
        Int h = binary(v / 2);
        Int twice = make('+', h, h);
        return (v % 2) ? make('+', twice, 1) : twice;
    }

    void setup() {
        for (Int v : P.starts) defs[v] = {v};
        if (!defs.count(1)) make('/', P.starts[0], P.starts[0]);
        palette = {1};
        vector<int> pks = (palMode == 0)
            ? vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 32, 40, 48}
            : vector<int>{1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 40, 48};
        for (int k : pks) {
            if (k <= 60 && (Int(1) << k) <= limit) palette.push_back(power(k));
        }
        vector<int> odds = (palMode == 0)
            ? vector<int>{3, 5, 7, 9, 11, 13, 15, 17, 19, 23, 31}
            : vector<int>{3, 5, 7, 9, 11, 15};
        for (int i : odds) {
            if (i <= limit) {
                if (!defs.count(i)) {
                    if ((i == 11 || i == 13 || i == 19 || i == 23) && defs.count(i == 23 ? 16 : 8) && defs.count(i - (i == 23 ? 16 : 8)))
                        make('+', i - (i == 23 ? 16 : 8), i == 23 ? 16 : 8);
                    else if ((i & (i + 1)) == 0 && i + 1 <= limit && defs.count(i + 1))
                        make('-', i + 1, 1);
                    else
                        binary(i);
                }
                palette.push_back(i);
            }
        }
        if (palMode == 1) {
            for (Int s : P.starts) {
                if (s > 1 && s <= limit / 2) { Int s2 = make('+', s, s); palette.push_back(s2); }
                if (s > 1 && s <= limit / s) { Int ss = make('*', s, s); palette.push_back(ss); }
            }
        }
    }

    Int materialize(const Dictionary& d, int id) {
        const Expr& e = d.e[id];
        if (defs.count(e.v)) return e.v;
        Int right = materialize(d, e.b);
        Int left = materialize(d, e.a);
        return make(e.op, left, right);
    }

    void commitSearch(const Dictionary& d, const Search& s, Int target) {
        if (s.end < 0) {
            binary(target);
            return;
        }
        Int v = 0;
        if (s.terminal >= 0) {
            v = materialize(d, s.terminal);
        } else {
            Int va = materialize(d, s.termA);
            Int vb = materialize(d, s.termB);
            v = make(s.termOp, va, vb);
        }
        for (int p = s.end; s.history[p].parent >= 0; p = s.history[p].parent) {
            Link l = s.history[p].link;
            if (l.factor >= 0 && l.factor2 >= 0) {
                Int mul = make('*', materialize(d, l.factor), materialize(d, l.factor2));
                v = (l.op == 'r') ? make('-', mul, v) : make(l.op, v, mul);
            } else {
                if (l.factor >= 0) v = make('*', v, materialize(d, l.factor));
                if (l.atom >= 0) {
                    Int a = materialize(d, l.atom);
                    v = (l.op == 'r') ? make('-', a, v) : make(l.op, v, a);
                }
            }
        }
        if (v != target) throw runtime_error("reconstruction mismatch");
    }

    vector<Int> buildLeaves(const set<Int>& done) const {
        vector<Int> leaves;
        set<Int> used;
        auto add = [&](Int v) {
            if (used.insert(v).second) leaves.push_back(v);
        };
        for (Int v : palette) add(v);
        for (Int v : P.starts) add(v);
        for (auto it = done.rbegin(); it != done.rend() && (int)leaves.size() < nDone; ++it) add(*it);
        for (auto it = order.rbegin(); it != order.rend() && (int)leaves.size() < nRecent; ++it) add(*it);
        return leaves;
    }

    void solve() {
        setup();
        Dictionary d(limit, 21);
        set<Int> done;
        vector<Int> rem = P.targets;
        if (orderMode == 0) {
            sort(rem.begin(), rem.end());
        } else if (orderMode == 2) {
            sort(rem.rbegin(), rem.rend());
        } else if (orderMode >= 3) {
            mt19937_64 R(seed);
            shuffle(rem.begin(), rem.end(), R);
        }

        if (orderMode == 1) {
            // Dynamic cheapest-target-first: probe all with w=3, run w=W on top 4
            vector<Int> todo;
            for (Int t : rem) if (!defs.count(t)) todo.push_back(t);
            while (!todo.empty()) {
                d.build(buildLeaves(done));
                vector<pair<int, Int>> ranked;
                ranked.reserve(todo.size());
                for (Int t : todo) {
                    if (defs.count(t)) continue;
                    Search ps(d, 3, alpha);
                    ps.run(t);
                    ranked.push_back({ps.best, t});
                }
                sort(ranked.begin(), ranked.end());
                int topN = min<int>((int)ranked.size(), 4);
                int bestC = INT_MAX;
                Int bestT = ranked[0].second;
                unique_ptr<Search> bestS;
                for (int i = 0; i < topN; i++) {
                    Int t = ranked[i].second;
                    auto cs = make_unique<Search>(d, width, alpha);
                    cs->run(t);
                    if (cs->best < bestC) {
                        bestC = cs->best;
                        bestT = t;
                        bestS = std::move(cs);
                    }
                    if (bestC <= 2) break;
                }
                commitSearch(d, *bestS, bestT);
                done.insert(bestT);
                vector<Int> nxt;
                for (Int t : todo) if (!defs.count(t)) nxt.push_back(t);
                todo.swap(nxt);
            }
            return;
        }

        for (Int target : rem) {
            if (!defs.count(target)) {
                d.build(buildLeaves(done));
                Search s(d, width, alpha);
                s.run(target);
                commitSearch(d, s, target);
            }
            done.insert(target);
        }
    }

    // Cost-aware Belady register compiler across 4 target orders x 3 cost-weight variants
    vector<array<int, 4>> compile() {
        vector<array<int, 4>> bestProg;
        int bestLen = INT_MAX;
        set<Int> seeds(P.starts.begin(), P.starts.end());

        // Compute DAG depth/rebuild cost of every value in defs
        map<Int, int> rcost;
        auto getCost = [&](auto& self, Int v) -> int {
            if (seeds.count(v)) return 1000;
            auto it = rcost.find(v);
            if (it != rcost.end()) return it->second;
            auto [a, b] = args.at(v);
            int c = 1 + self(self, a) + (a == b ? 0 : self(self, b));
            return rcost[v] = min(c, 500);
        };
        for (const auto& [v, _] : args) getCost(getCost, v);

        vector<vector<Int>> targetOrders;
        {
            vector<Int> o0 = P.targets;
            targetOrders.push_back(o0);
            vector<Int> o1 = P.targets;
            sort(o1.begin(), o1.end());
            targetOrders.push_back(o1);
            vector<Int> o2 = P.targets;
            reverse(o2.begin(), o2.end());
            targetOrders.push_back(o2);
            vector<Int> o3 = P.targets;
            mt19937_64 R(seed + 999);
            shuffle(o3.begin(), o3.end(), R);
            targetOrders.push_back(o3);
        }

        for (const auto& tOrd : targetOrders) {
            set<Int> placed(P.starts.begin(), P.starts.end());
            vector<Int> sequence;
            auto visit = [&](auto&& self, Int v) -> void {
                if (!placed.insert(v).second) return;
                auto [a, b] = args.at(v);
                self(self, a);
                self(self, b);
                sequence.push_back(v);
            };
            for (Int t : tOrd) visit(visit, t);

            for (int mode = 0; mode < 3; mode++) {
                map<Int, vector<int>> uses;
                for (int i = (int)sequence.size() - 1; i >= 0; --i) {
                    auto [a, b] = args.at(sequence[i]);
                    uses[a].push_back(i);
                    if (a != b) uses[b].push_back(i);
                }
                array<Int, 48> bank{};
                copy(P.starts.begin(), P.starts.end(), bank.begin());
                vector<array<int, 4>> program;
                bool ok = true;

                auto emit = [&](auto&& self, Int v, uint64_t locked, int depth) -> int {
                    if (depth > 24 || (int)program.size() >= bestLen) { ok = false; return -1; }
                    auto found = find(bank.begin(), bank.end(), v);
                    if (found != bank.end()) return (int)(found - bank.begin());
                    auto [a, b] = args.at(v);
                    int ra = self(self, a, locked, depth + 1);
                    if (!ok) return -1;
                    int rb = self(self, b, locked | (1ULL << ra), depth + 1);
                    if (!ok) return -1;
                    int rd = -1;
                    double bestVictim = 1e18;
                    for (int k = 0; k < P.regs; k++) {
                        Int old = bank[k];
                        if ((locked >> k & 1) || seeds.count(old)) continue;
                        if (!old) { rd = k; break; }
                        int nextuse = uses[old].empty() ? 1000000 : uses[old].back();
                        if (nextuse == 1000000) { rd = k; break; }
                        int rc = rcost[old];
                        // mode 0: pure Belady (-nextuse); mode 1: cost/dist; mode 2: cost^2/dist
                        double score = (mode == 0) ? -(double)nextuse
                                     : (mode == 1) ? (double)rc / max(1, nextuse)
                                                   : (double)(rc * rc) / max(1, nextuse);
                        if (score < bestVictim) { bestVictim = score; rd = k; }
                    }
                    if (rd < 0) { ok = false; return -1; }
                    bank[rd] = v;
                    program.push_back({defs.at(v).op, ra, rb, rd});
                    return rd;
                };

                for (Int v : sequence) {
                    auto [a, b] = args.at(v);
                    uses[a].pop_back();
                    if (a != b) uses[b].pop_back();
                    emit(emit, v, 0, 0);
                    if (!ok) break;
                }
                if (ok && (int)program.size() < bestLen && verifyProgram(P, program)) {
                    bestLen = (int)program.size();
                    bestProg = std::move(program);
                }
            }
        }
        return bestProg;
    }
};

int main(int argc, char** argv) {
    int width = 24, nDone = 64, nRecent = 96, palMode = 0, orderMode = 0;
    double alpha = 0.18;
    uint64_t seed = 1;
    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        if (a == "--width") width = atoi(argv[++i]);
        else if (a == "--alpha") alpha = atof(argv[++i]);
        else if (a == "--ndone") nDone = atoi(argv[++i]);
        else if (a == "--nrecent") nRecent = atoi(argv[++i]);
        else if (a == "--palette-mode") palMode = atoi(argv[++i]);
        else if (a == "--order") orderMode = atoi(argv[++i]);
        else if (a == "--seed") seed = stoull(argv[++i]);
    }
    ios::sync_with_stdio(false);
    Puzzle p;
    while (readBlock(cin, p)) {
        Builder B(p, width, alpha, nDone, nRecent, palMode, orderMode, seed);
        B.solve();
        auto prog = B.compile();
        if (prog.empty() || !verifyProgram(p, prog)) {
            cerr << p.id << " INVALID_SOLVE\n";
            continue;
        }
        cout << "R " << p.id << " 0 " << prog.size() << "\n";
        for (auto& x : prog) cout << (char)x[0] << " " << x[1] << " " << x[2] << " " << x[3] << "\n";
        cout.flush();
    }
}
