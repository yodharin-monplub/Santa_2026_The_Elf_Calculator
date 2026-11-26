// Order-preserving local cone search with 6-op S1 x S1 meet-in-the-middle repair.
// Build: g++ -O3 -std=c++20 /tmp/cone_lns.cpp -o /tmp/cone_lns
// Input (stdin): id n_starts s... n_targets t... limit n_vals v...
// Args: seconds_per_puzzle seed
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

using namespace std;
using ll = long long;
using i128 = __int128;

struct HSet {
    vector<ll> t;
    int mask = 0;
    vector<int> log;
    explicit HSet(int cap = 2048) {
        int s = 1;
        while (s < cap * 2) s <<= 1;
        t.assign(s, 0);
        mask = s - 1;
    }
    static inline uint32_t h(ll x) {
        uint64_t z = static_cast<uint64_t>(x) * 0x9E3779B97F4A7C15ULL;
        return static_cast<uint32_t>(z >> 32);
    }
    inline bool has(ll x) const {
        int i = h(x) & mask;
        while (t[i]) {
            if (t[i] == x) return true;
            i = (i + 1) & mask;
        }
        return false;
    }
    inline bool add(ll x) {
        int i = h(x) & mask;
        while (t[i]) {
            if (t[i] == x) return false;
            i = (i + 1) & mask;
        }
        t[i] = x;
        log.push_back(i);
        return true;
    }
    void clear() {
        for (int idx : log) t[idx] = 0;
        log.clear();
    }
};

static mt19937_64 rng;
static ll LIM = 0;

static inline bool derivable(ll x, const vector<ll>& D, const HSet& hs) {
    for (ll a : D) {
        if (a < x && hs.has(x - a)) return true;
        if (a > x && hs.has(a - x)) return true;
        if (x <= LIM - a && hs.has(x + a)) return true;
        if (a > 1 && x % a == 0 && hs.has(x / a)) return true;
        if (x > 1 && a % x == 0 && hs.has(a / x)) return true;
        if (static_cast<i128>(a) * x <= LIM && hs.has(a * x)) return true;
    }
    return x == 1 && !D.empty();
}

static bool derive(ll x, const vector<ll>& D, const HSet& hs, char& op, ll& p, ll& q) {
    for (ll a : D) {
        if (a < x && hs.has(x - a)) { op = '+'; p = a; q = x - a; return true; }
        if (a > x && hs.has(a - x)) { op = '-'; p = a; q = a - x; return true; }
        if (x <= LIM - a && hs.has(x + a)) { op = '-'; p = x + a; q = a; return true; }
        if (a > 1 && x % a == 0 && hs.has(x / a)) { op = '*'; p = a; q = x / a; return true; }
        if (x > 1 && a % x == 0 && hs.has(a / x)) { op = '/'; p = a; q = a / x; return true; }
        if (static_cast<i128>(a) * x <= LIM && hs.has(a * x)) { op = '/'; p = a * x; q = a; return true; }
    }
    if (x == 1 && !D.empty()) { op = '/'; p = D[0]; q = D[0]; return true; }
    return false;
}

static bool order_values(const vector<ll>& S, const vector<ll>& vals,
                         const vector<double>& prio, vector<ll>& order) {
    vector<ll> D(S.begin(), S.end());
    HSet hs(1024);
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
            if (hs.has(vals[i])) { done[i] = 1; cnt++; prog = true; break; }
            if (derivable(vals[i], D, hs)) {
                done[i] = 1; cnt++;
                D.push_back(vals[i]); hs.add(vals[i]);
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

static bool build(const vector<ll>& S, const vector<ll>& order, Built& B, int& peak) {
    int ns = static_cast<int>(S.size());
    B.vals.assign(S.begin(), S.end());
    B.op.assign(ns, 0);
    B.a.assign(ns, -1);
    B.b.assign(ns, -1);
    unordered_map<ll, int> pos;
    for (int i = 0; i < ns; i++) pos.emplace(S[i], i);
    vector<ll> D(S.begin(), S.end());
    HSet hs(1024);
    for (ll s : S) hs.add(s);
    for (ll x : order) {
        char op; ll p, q;
        if (!derive(x, D, hs, op, p, q)) return false;
        B.vals.push_back(x); B.op.push_back(op);
        B.a.push_back(pos[p]); B.b.push_back(pos[q]);
        pos.emplace(x, static_cast<int>(B.vals.size()) - 1);
        D.push_back(x); hs.add(x);
    }
    int n = static_cast<int>(B.vals.size());
    vector<int> last(n, -1);
    for (int k = ns; k < n; k++) {
        last[B.a[k]] = max(last[B.a[k]], k);
        last[B.b[k]] = max(last[B.b[k]], k);
    }
    vector<int> diff(n + 2, 0);
    for (int j = 0; j < n; j++) {
        if (last[j] > j) {
            int from = max(j + 1, ns);
            if (from <= last[j] - 1) { diff[from]++; diff[last[j]]--; }
        }
    }
    peak = 0;
    int cur = 0;
    for (int k = 0; k < n; k++) {
        cur += diff[k];
        if (k >= ns) peak = max(peak, cur + 1);
    }
    return true;
}

static inline int inv6(ll u, ll x, ll out[6]) {
    int m = 0;
    if (u > x) out[m++] = u - x;
    if (x > u) out[m++] = x - u;
    if (x <= LIM - u) out[m++] = u + x;
    if (x > 1 && u % x == 0) out[m++] = u / x;
    if (u > 1 && x > u && x % u == 0) out[m++] = x / u;
    if (x > 1 && static_cast<i128>(u) * x <= LIM) out[m++] = u * x;
    return m;
}

struct Solver {
    string id;
    vector<ll> S, T, V;
    HSet tset, P1;
    Solver() : tset(256), P1(65536) {}

    void add_p1_for(ll a, const vector<ll>& D, const HSet& hs) {
        for (ll b : D) {
            if (a <= LIM - b && !hs.has(a + b)) P1.add(a + b);
            if (a > b && !hs.has(a - b)) P1.add(a - b);
            else if (b > a && !hs.has(b - a)) P1.add(b - a);
            if (a > 1 && b > 1 && static_cast<i128>(a) * b <= LIM && !hs.has(a * b)) P1.add(a * b);
            if (b > 1 && a % b == 0 && !hs.has(a / b)) P1.add(a / b);
            if (a > 1 && b % a == 0 && !hs.has(b / a)) P1.add(b / a);
        }
        if (a <= LIM - a && !hs.has(a + a)) P1.add(a + a);
        if (a > 1 && static_cast<i128>(a) * a <= LIM && !hs.has(a * a)) P1.add(a * a);
        if (!hs.has(1)) P1.add(1);
    }

    void build_p1(const vector<ll>& D, const HSet& hs) {
        P1.clear();
        for (size_t i = 0; i < D.size(); i++) {
            ll a = D[i];
            for (size_t j = 0; j <= i; j++) {
                ll b = D[j];
                if (a <= LIM - b && !hs.has(a + b)) P1.add(a + b);
                if (a > b && !hs.has(a - b)) P1.add(a - b);
                else if (b > a && !hs.has(b - a)) P1.add(b - a);
                if (a > 1 && b > 1 && static_cast<i128>(a) * b <= LIM && !hs.has(a * b)) P1.add(a * b);
                if (b > 1 && a % b == 0 && !hs.has(a / b)) P1.add(a / b);
                if (a > 1 && b % a == 0 && !hs.has(b / a)) P1.add(b / a);
            }
            if (!hs.has(1)) P1.add(1);
        }
    }

    bool make(ll u, int nb, vector<ll>& D, HSet& hs, vector<ll>& W) {
        if (hs.has(u) || derivable(u, D, hs)) return true;
        if (nb <= 0) return false;
        ll cands[6];
        // 1-helper repair: u = x op d with x in S1(D), d in D
        size_t nD = D.size(), off = nD ? rng() % nD : 0;
        for (size_t i = 0; i < nD; i++) {
            int nc = inv6(u, D[(i + off) % nD], cands);
            for (int k = 0; k < nc; k++) {
                ll x = cands[k];
                if (x > 0 && x != u && !hs.has(x) && P1.has(x)) {
                    W.push_back(x); D.push_back(x); hs.add(x); add_p1_for(x, D, hs);
                    return true;
                }
            }
        }
        if (nb < 2 || P1.log.empty()) return false;
        // 2-helper 6-op MITM repair: u = x op y with both x, y in S1(D)
        size_t nP = P1.log.size(), poff = rng() % nP;
        size_t scan = min<size_t>(nP, 12000);
        for (size_t i = 0; i < scan; i++) {
            ll x = P1.t[P1.log[(i + poff) % nP]];
            if (x == u || hs.has(x)) continue;
            int nc = inv6(u, x, cands);
            for (int k = 0; k < nc; k++) {
                ll y = cands[k];
                if (y > 0 && y != u && !hs.has(y) && P1.has(y)) {
                    W.push_back(x); D.push_back(x); hs.add(x); add_p1_for(x, D, hs);
                    if (y != x) { W.push_back(y); D.push_back(y); hs.add(y); add_p1_for(y, D, hs); }
                    return true;
                }
            }
        }
        return false;
    }

    void closure(vector<ll>& D, HSet& hs, vector<ll>& U, bool track_p1) {
        bool ch = true;
        while (ch && !U.empty()) {
            ch = false;
            for (size_t i = 0; i < U.size();) {
                if (hs.has(U[i])) { U.erase(U.begin() + i); continue; }
                if (derivable(U[i], D, hs)) {
                    ll v = U[i];
                    D.push_back(v); hs.add(v);
                    if (track_p1) add_p1_for(v, D, hs);
                    U.erase(U.begin() + i);
                    ch = true;
                } else i++;
            }
        }
    }

    void run(double secs) {
        for (ll t : T) tset.add(t);
        int ns = static_cast<int>(S.size());
        auto t0 = chrono::steady_clock::now();
        long it = 0, gains = 0, side = 0;
        Built B; int peak = 0;
        if (!build(S, V, B, peak)) return;
        while (true) {
            if ((it & 7) == 0 && chrono::duration<double>(chrono::steady_clock::now() - t0).count() > secs) break;
            it++;
            int n = static_cast<int>(B.vals.size());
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
                int r = ns + static_cast<int>(rng() % (n - ns));
                if (!inR[r]) { inR[r] = 1; R.push_back(r); }
            }
            bool ch = true;
            int cap = 3 + static_cast<int>(rng() % 8);
            while (ch && static_cast<int>(R.size()) < cap) {
                ch = false;
                for (size_t z = 0; z < R.size() && static_cast<int>(R.size()) < cap; z++) {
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
            int nonT = static_cast<int>(R.size()) - tR;
            bool plateau = (rng() % 2) == 0;
            int budget = nonT - 1 + (plateau ? 1 : 0);
            if (budget < 0) continue;

            vector<ll> D(S.begin(), S.end());
            HSet hs(1024);
            for (ll s : S) hs.add(s);
            vector<ll> U;
            for (int k = ns; k < n; k++) if (!inR[k]) U.push_back(B.vals[k]);
            for (int x : R) if (tset.has(B.vals[x])) U.push_back(B.vals[x]);
            closure(D, hs, U, false);
            if (!U.empty()) build_p1(D, hs);

            vector<ll> W;
            bool ok = true;
            while (!U.empty()) {
                ll u = U.front();
                int nb = min(2, budget - static_cast<int>(W.size()));
                if (nb < 0 || !make(u, nb, D, hs, W)) { ok = false; break; }
                closure(D, hs, U, true);
            }
            if (!ok || static_cast<int>(W.size()) > budget) continue;

            int rmin = *min_element(R.begin(), R.end());
            vector<ll> vals; vector<double> prio;
            for (int k = ns; k < n; k++)
                if (!inR[k] || tset.has(B.vals[k])) { vals.push_back(B.vals[k]); prio.push_back(k); }
            for (size_t j = 0; j < W.size(); j++) {
                vals.push_back(W[j]);
                prio.push_back(rmin - 0.5 + 0.001 * static_cast<double>(j));
            }
            HSet sx(1024);
            for (ll s : S) sx.add(s);
            vector<ll> v2; vector<double> p2;
            for (size_t j = 0; j < vals.size(); j++)
                if (sx.add(vals[j])) { v2.push_back(vals[j]); p2.push_back(prio[j]); }

            vector<ll> order;
            if (!order_values(S, v2, p2, order) || order.size() > V.size()) continue;
            Built B2; int pk = 0;
            if (!build(S, order, B2, pk) || pk > 48) continue;
            if (order.size() < V.size()) {
                gains += static_cast<long>(V.size() - order.size());
                fprintf(stderr, "  %s: %zu -> %zu (peak=%d)\n", id.c_str(), V.size(), order.size(), pk);
            } else {
                side++;
            }
            V = std::move(order);
            B = std::move(B2);
        }
        fprintf(stderr, "%s done: it=%ld plateau=%ld saved=%ld len=%zu\n", id.c_str(), it, side, gains, V.size());
    }
};

int main(int argc, char** argv) {
    double secs = argc > 1 ? atof(argv[1]) : 5.0;
    rng.seed(argc > 2 ? strtoull(argv[2], nullptr, 10) : 42ULL);
    string id;
    while (cin >> id) {
        Solver s; s.id = id;
        int n = 0;
        cin >> n; s.S.resize(n); for (auto& x : s.S) cin >> x;
        cin >> n; s.T.resize(n); for (auto& x : s.T) cin >> x;
        cin >> LIM;
        cin >> n; vector<ll> V(n); for (auto& x : V) cin >> x;
        HSet seen(1024);
        for (ll x : s.S) seen.add(x);
        for (ll x : V) if (seen.add(x)) s.V.push_back(x);
        s.run(secs);
        Built B; int peak = 0;
        build(s.S, s.V, B, peak);
        printf("%s %zu", id.c_str(), s.V.size());
        for (size_t k = s.S.size(); k < B.vals.size(); k++)
            printf(" %lld %c %d %d", B.vals[k], B.op[k], B.a[k], B.b[k]);
        printf("\n");
        fflush(stdout);
    }
    return 0;
}
