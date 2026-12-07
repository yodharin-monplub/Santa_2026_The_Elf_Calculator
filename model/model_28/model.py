import base64
import json
import math
import random
import time
import zlib
from pathlib import Path

try:
    import cupy as cp
except ImportError:
    cp = None
import numpy as np

OPS = ["+", "-", "*", "/"]

CUDA_SRC = r"""
typedef unsigned long long u64;
__device__ __forceinline__ u64 mix64(u64 x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
__device__ __forceinline__ long long ht_find(const u64* __restrict__ keys, u64 mask, u64 v) {
    u64 h = mix64(v) & mask;
    for (int p = 0; p < 256; p++) {
        u64 s = (h + p) & mask;
        u64 k = keys[s];
        if (k == v) return (long long)s;
        if (k == 0ULL) return -1;
    }
    return -1;
}
__device__ __forceinline__ long long ht_insert(u64* keys, u64 mask, u64 v, bool* fresh) {
    u64 h = mix64(v) & mask;
    for (int p = 0; p < 256; p++) {
        u64 s = (h + p) & mask;
        u64 old = atomicCAS(&keys[s], 0ULL, v);
        if (old == 0ULL) { *fresh = true; return (long long)s; }
        if (old == v) { *fresh = false; return (long long)s; }
    }
    *fresh = false; return -1;
}
__device__ __forceinline__ u64 app(int op, u64 a, u64 b, u64 L) {
    if (op == 0) { u64 v = a + b; return (v >= a && v <= L) ? v : 0ULL; }
    if (op == 1) return a > b ? a - b : 0ULL;
    if (op == 2) { if (__umul64hi(a, b)) return 0ULL; u64 v = a * b; return v <= L ? v : 0ULL; }
    if (b == 0ULL || a % b) return 0ULL; return a / b;
}
extern "C" __global__ void build_pool(const u64* pool, int m, u64* pk, u64 pmask, unsigned int* pv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= m) return;
    bool fr; long long s = ht_insert(pk, pmask, pool[i], &fr); if (s >= 0 && fr) pv[s] = i;
}
extern "C" __global__ void build_r1(const u64* __restrict__ pool, int m, u64 L, const u64* __restrict__ pk, u64 pmask,
                                    u64* r1k, u64 r1mask, u64* r1pay, u64* r1list, unsigned int* r1cnt, unsigned int r1cap) {
    long long tid = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (tid >= (long long)m * m) return;
    int i = tid / m, j = tid % m; if (j > i) return;
    u64 a = pool[i], b = pool[j];
    u64 v; int L_, R_, op;
    #pragma unroll
    for (int t = 0; t < 5; t++) {
        if (t == 0) { op = 0; L_ = i; R_ = j; v = app(0, a, b, L); }
        else if (t == 1) { op = 2; L_ = i; R_ = j; v = app(2, a, b, L); }
        else if (t == 2) { op = 1; if (a >= b) { L_ = i; R_ = j; v = app(1, a, b, L); } else { L_ = j; R_ = i; v = app(1, b, a, L); } }
        else if (t == 3) { op = 3; L_ = i; R_ = j; v = app(3, a, b, L); }
        else { op = 3; L_ = j; R_ = i; v = app(3, b, a, L); }
        if (v == 0ULL || ht_find(pk, pmask, v) >= 0) continue;
        bool fr; long long s = ht_insert(r1k, r1mask, v, &fr);
        if (s >= 0 && fr) {
            r1pay[s] = (u64)L_ | ((u64)R_ << 16) | ((u64)op << 32);
            unsigned int q = atomicAdd(r1cnt, 1u);
            if (q < r1cap) r1list[q] = v;
        }
    }
}
extern "C" __global__ void build_r2(const u64* __restrict__ r1list, int nr1, const u64* __restrict__ pool, int m, u64 L,
                                    const u64* __restrict__ pk, u64 pmask, const u64* __restrict__ r1k, u64 r1mask,
                                    u64* r2k, u64 r2mask, u64* r2pay) {
    long long tid = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (tid >= (long long)nr1 * (m + 1)) return;
    int xi = tid / (m + 1), j = tid % (m + 1);
    u64 x = r1list[xi]; u64 p = (j < m) ? pool[j] : x; u64 pj = (j < m) ? (u64)j : 65535ULL;
    #pragma unroll
    for (int code = 0; code < 6; code++) {
        u64 v;
        if (code == 0) v = app(0, x, p, L); else if (code == 1) v = app(2, x, p, L);
        else if (code == 2) v = app(1, x, p, L); else if (code == 3) v = app(1, p, x, L);
        else if (code == 4) v = app(3, x, p, L); else v = app(3, p, x, L);
        if (v == 0ULL) continue;
        if (ht_find(pk, pmask, v) >= 0 || ht_find(r1k, r1mask, v) >= 0) continue;
        bool fr; long long s = ht_insert(r2k, r2mask, v, &fr);
        if (s >= 0 && fr) r2pay[s] = (u64)xi | (pj << 24) | ((u64)code << 40);
    }
}
extern "C" __global__ void compact_keys(const u64* __restrict__ keys, u64 cap, u64* out, unsigned int* cnt, unsigned int max_out) {
    long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x; if (t >= (long long)cap) return;
    u64 k = keys[t]; if (k) { unsigned int s = atomicAdd(cnt, 1u); if (s < max_out) out[s] = k; }
}
extern "C" __global__ void lookup3(const u64* __restrict__ qv, int nq,
                                   const u64* __restrict__ pk, u64 pmask,
                                   const u64* __restrict__ r1k, u64 r1mask,
                                   const u64* __restrict__ r2k, u64 r2mask,
                                   int* out_cost) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= nq) return;
    u64 v = qv[i];
    if (ht_find(pk, pmask, v) >= 0) { out_cost[i] = 0; return; }
    if (ht_find(r1k, r1mask, v) >= 0) { out_cost[i] = 1; return; }
    if (ht_find(r2k, r2mask, v) >= 0) { out_cost[i] = 2; return; }
    out_cost[i] = -1;
}
extern "C" __global__ void lookup1(const u64* qv, int nq, const u64* keys, u64 mask, long long* out) {
    int q = blockIdx.x * blockDim.x + threadIdx.x; if (q >= nq) return; out[q] = ht_find(keys, mask, qv[q]);
}
__device__ __forceinline__ int cost3(u64 v, const u64* pk, u64 pmask, const u64* r1k, u64 r1mask, const u64* r2k, u64 r2mask) {
    if (v == 0ULL) return 99;
    if (ht_find(pk, pmask, v) >= 0) return 0;
    if (ht_find(r1k, r1mask, v) >= 0) return 1;
    if (ht_find(r2k, r2mask, v) >= 0) return 2;
    return 99;
}
__device__ __forceinline__ u64 pack_hit(int tot_cost, int gi, int mode, int tier, u64 a_idx) {
    return ((u64)tot_cost << 56) | ((u64)gi << 48) | ((u64)mode << 44) | ((u64)tier << 43) | (a_idx & ((1ULL << 43) - 1ULL));
}
extern "C" __global__ void search_abc(
    const u64* __restrict__ cands, const int* __restrict__ c_costs, int n_cand, int tier_flag,
    const u64* __restrict__ goals_v, const unsigned int* __restrict__ goals_meta, int n_goals, u64 L, int max_cost,
    const u64* __restrict__ pk, u64 pmask,
    const u64* __restrict__ r1k, u64 r1mask,
    const u64* __restrict__ r2k, u64 r2mask,
    u64* best_packed
) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= n_cand) return;
    u64 A = cands[i];
    if (A == 0ULL) return;
    int cA = c_costs ? c_costs[i] : 2;
    int tier = tier_flag;
    for (int gi = 0; gi < n_goals; gi++) {
        u64 G = goals_v[gi];
        unsigned int meta = goals_meta[gi];
        int ti = (int)(meta >> 8);
        int base_c = (int)(meta & 0xFFu);
        int best_cur = max_cost;

        // Direct equality (rare for R0/R1/R2 if lookup3 ran, still safe)
        if (A == G) {
            int tc = cA + base_c;
            if (tc <= best_cur) atomicMin(&best_packed[ti], pack_hit(tc, gi, 7, tier, (u64)i));
            continue;
        }
        // mode 0: G = A + C (G > A)
        if (G > A) {
            int cC = cost3(G - A, pk, pmask, r1k, r1mask, r2k, r2mask);
            int tc = cA + cC + 1 + base_c;
            if (tc <= best_cur) atomicMin(&best_packed[ti], pack_hit(tc, gi, 0, tier, (u64)i));
        }
        // mode 1: G = A - C (A > G)
        if (A > G) {
            int cC = cost3(A - G, pk, pmask, r1k, r1mask, r2k, r2mask);
            int tc = cA + cC + 1 + base_c;
            if (tc <= best_cur) atomicMin(&best_packed[ti], pack_hit(tc, gi, 1, tier, (u64)i));
            // mode 4: G = A / B
            if (A % G == 0ULL) {
                int cB = cost3(A / G, pk, pmask, r1k, r1mask, r2k, r2mask);
                int tc4 = cA + cB + 1 + base_c;
                if (tc4 <= best_cur) atomicMin(&best_packed[ti], pack_hit(tc4, gi, 4, tier, (u64)i));
            }
        }
        // mode 2: G = C - A (G + A <= L)
        if (G <= L - A) {
            int cC = cost3(G + A, pk, pmask, r1k, r1mask, r2k, r2mask);
            int tc = cA + cC + 1 + base_c;
            if (tc <= best_cur) atomicMin(&best_packed[ti], pack_hit(tc, gi, 2, tier, (u64)i));
        }
        if (A >= 2ULL) {
            u64 q = G / A;
            u64 r = G - q * A;
            if (r == 0ULL && q >= 2ULL) {
                // mode 3: G = A * q
                int cB = cost3(q, pk, pmask, r1k, r1mask, r2k, r2mask);
                int tc = cA + cB + 1 + base_c;
                if (tc <= best_cur) atomicMin(&best_packed[ti], pack_hit(tc, gi, 3, tier, (u64)i));
            } else {
                // mode 5: G = A * q + r
                if (q >= 2ULL && cA + 2 + base_c <= best_cur) {
                    int cB = cost3(q, pk, pmask, r1k, r1mask, r2k, r2mask);
                    if (cA + cB + 2 + base_c <= best_cur) {
                        int cC = cost3(r, pk, pmask, r1k, r1mask, r2k, r2mask);
                        int tc = cA + cB + cC + 2 + base_c;
                        if (tc <= best_cur) atomicMin(&best_packed[ti], pack_hit(tc, gi, 5, tier, (u64)i));
                    }
                }
                // mode 6: G = A * (q+1) - r2
                u64 q1 = q + 1ULL;
                if (cA + 2 + base_c <= best_cur && __umul64hi(A, q1) == 0ULL) {
                    u64 prod = A * q1;
                    if (prod <= L) {
                        u64 r2 = prod - G;
                        if (r2 > 0ULL) {
                            int cB = cost3(q1, pk, pmask, r1k, r1mask, r2k, r2mask);
                            if (cA + cB + 2 + base_c <= best_cur) {
                                int cC = cost3(r2, pk, pmask, r1k, r1mask, r2k, r2mask);
                                int tc = cA + cB + cC + 2 + base_c;
                                if (tc <= best_cur) atomicMin(&best_packed[ti], pack_hit(tc, gi, 6, tier, (u64)i));
                            }
                        }
                    }
                }
            }
        }
    }
}
extern "C" __global__ void search_best_anchor(
    const u64* __restrict__ cands, const int* __restrict__ c_costs, int n_cand,
    const u64* __restrict__ sorted_r2, int n_r2,
    const u64* __restrict__ targets, int n_targets, u64 L,
    const int* __restrict__ cur_delta_bits,
    u64* out_best_anchor
) {
    // Each thread takes A = cands[i], checks for each target T nearest B in sorted_r2 around T/A and (T/A)+1,
    // plus A itself as a direct anchor if within T/2. Minimizes: residual_bits + op_cost_weight*3
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= n_cand) return;
    u64 A = cands[i];
    if (A < 2ULL) return;
    int cA = c_costs[i];
    for (int ti = 0; ti < n_targets; ti++) {
        u64 T = targets[ti];
        int cur_db = cur_delta_bits[ti];
        // Option 1: A itself vs T
        u64 d0 = (T > A) ? (T - A) : (A - T);
        if (d0 > 0ULL && d0 < T) {
            int db = 64 - __clzll(d0);
            if (db + 4 < cur_db) {
                int score = db * 8 + cA * 12;
                u64 packed = ((u64)(score & 0x3FFF) << 50) | ((u64)0ULL << 49) | ((u64)(ti & 0x3F) << 43) | ((u64)i & 0xFFFFULL);
                atomicMin(&out_best_anchor[0], packed);
            }
        }
        // Option 2: P = A * B with B near T / A in sorted_r2 (cost of P = cA + 2 + 1)
        if (n_r2 > 0 && T > A * 2ULL) {
            u64 want = T / A;
            int lo = 0, hi = n_r2;
            while (lo < hi) {
                int mid = lo + ((hi - lo) >> 1);
                if (sorted_r2[mid] < want) lo = mid + 1;
                else hi = mid;
            }
            for (int off = -1; off <= 0; off++) {
                int idx = lo + off;
                if (idx < 0 || idx >= n_r2) continue;
                u64 B = sorted_r2[idx];
                if (B < 2ULL || __umul64hi(A, B) != 0ULL) continue;
                u64 P = A * B;
                if (P > L) continue;
                u64 d = (T > P) ? (T - P) : (P - T);
                if (d > 0ULL && d < T) {
                    int db = 64 - __clzll(d);
                    int op_c = cA + 3;
                    if (db + op_c + 2 < cur_db) {
                        int score = db * 8 + op_c * 12;
                        u64 packed = ((u64)(score & 0x3FFF) << 50) | ((u64)1ULL << 49) | ((u64)(ti & 0x3F) << 43)
                                   | (((u64)idx & 0x7FFFFFFULL) << 16) | ((u64)i & 0xFFFFULL);
                        atomicMin(&out_best_anchor[0], packed);
                    }
                }
            }
        }
    }
}
"""


def _pow2(n, cap=1 << 24):
    c = 16
    while c < n and c < cap:
        c <<= 1
    return c


def apply_host(op, a, b, L):
    if op == "+": v = a + b
    elif op == "-": v = a - b
    elif op == "*": v = a * b
    else:
        if b == 0 or a % b: return 0
        v = a // b
    return v if 1 <= v <= L else 0


def validate_program_local(starts, targets, value_limit, num_registers, prog):
    if prog is None or len(prog) > 4096:
        return False, "too long"
    regs = [None] * num_registers
    for i, v in enumerate(starts):
        regs[i] = int(v)
    seen = set(starts)
    for op, s1, s2, d in prog:
        a, b = regs[s1], regs[s2]
        if a is None or b is None:
            return False, "uninit"
        res = apply_host(op, a, b, value_limit)
        if res == 0:
            return False, "bad op"
        regs[d] = res
        seen.add(res)
    if not set(targets).issubset(seen):
        return False, "missing"
    return True, len(prog)


class GPUEngine:
    def __init__(self):
        self.mod = cp.RawModule(code=CUDA_SRC, options=("-std=c++14",))
        self.k = {n: self.mod.get_function(n) for n in [
            "build_pool", "build_r1", "build_r2", "compact_keys",
            "lookup3", "lookup1", "search_abc", "search_best_anchor"
        ]}

    def _go(self, name, n, args, block=256):
        n = int(n)
        if n <= 0:
            return
        self.k[name](((n + block - 1) // block,), (block,), args)

    def build_tables(self, pool_vals, L):
        vals = sorted(set(int(x) for x in pool_vals))
        self.pool_h = vals
        self.m = m = len(vals)
        self.L = int(L)
        self.Lu = np.uint64(L)
        self.pool = cp.asarray(np.array(vals, dtype=np.uint64))
        pc = _pow2(4 * m)
        self.pmask = np.uint64(pc - 1)
        self.pk = cp.zeros(pc, dtype=cp.uint64)
        self.pv = cp.zeros(pc, dtype=cp.uint32)
        self._go("build_pool", m, (self.pool, np.int32(m), self.pk, self.pmask, self.pv))

        r1cap = 3 * m * m + 64
        c1 = _pow2(2 * r1cap)
        self.r1mask = np.uint64(c1 - 1)
        self.r1k = cp.zeros(c1, dtype=cp.uint64)
        self.r1pay = cp.zeros(c1, dtype=cp.uint64)
        self.r1list = cp.zeros(r1cap, dtype=cp.uint64)
        cnt = cp.zeros(1, dtype=cp.uint32)
        self._go("build_r1", m * m, (self.pool, np.int32(m), self.Lu, self.pk, self.pmask,
                                      self.r1k, self.r1mask, self.r1pay, self.r1list, cnt, np.uint32(r1cap)))
        self.nr1 = int(min(int(cnt.get()[0]), r1cap))

        c2 = _pow2(int(2.2 * self.nr1 * (m + 1) * 5) + 64, cap=1 << 23)
        self.r2mask = np.uint64(c2 - 1)
        self.r2k = cp.zeros(c2, dtype=cp.uint64)
        self.r2pay = cp.zeros(c2, dtype=cp.uint64)
        self._go("build_r2", self.nr1 * (m + 1), (self.r1list, np.int32(self.nr1), self.pool, np.int32(m), self.Lu,
                                                  self.pk, self.pmask, self.r1k, self.r1mask, self.r2k, self.r2mask, self.r2pay))
        r2cap = int(c2 * 0.8) + 64
        self.r2list = cp.zeros(r2cap, dtype=cp.uint64)
        cnt2 = cp.zeros(1, dtype=cp.uint32)
        self._go("compact_keys", c2, (self.r2k, np.uint64(c2), self.r2list, cnt2, np.uint32(r2cap)))
        self.nr2 = int(min(int(cnt2.get()[0]), r2cap))
        self.r1_slice = self.r1list[:self.nr1]
        self.r2_slice = self.r2list[:self.nr2]
        # Build union R0 + R1 on GPU for fast Tier-1 & anchor kernels
        self.r01_vals = cp.concatenate([self.pool, self.r1_slice])
        self.r01_costs = cp.concatenate([
            cp.zeros(self.m, dtype=cp.int32),
            cp.ones(self.nr1, dtype=cp.int32),
        ])
        self.sorted_r2 = None
        cp.cuda.Stream.null.synchronize()

    def lookup_costs(self, vals):
        if not vals:
            return np.empty(0, dtype=np.int32)
        q = cp.asarray(np.array(vals, dtype=np.uint64))
        out = cp.zeros(len(vals), dtype=np.int32)
        self._go("lookup3", len(vals), (q, np.int32(len(vals)), self.pk, self.pmask, self.r1k, self.r1mask, self.r2k, self.r2mask, out))
        return out.get()

    def _slot1(self, v, keys, mask):
        q = cp.asarray(np.array([v], dtype=np.uint64))
        out = cp.zeros(1, dtype=np.int64)
        self._go("lookup1", 1, (q, np.int32(1), keys, mask, out))
        return int(out.get()[0])

    def chain_of(self, v):
        """Return list [(res, op, a, b), ...] computing v from self.pool_h (0..2 ops)."""
        v = int(v)
        if self._slot1(v, self.pk, self.pmask) >= 0:
            return []
        s1 = self._slot1(v, self.r1k, self.r1mask)
        if s1 >= 0:
            pay = int(self.r1pay[s1].get())
            i, j, op = pay & 0xFFFF, (pay >> 16) & 0xFFFF, (pay >> 32) & 7
            return [(v, OPS[op], self.pool_h[i], self.pool_h[j])]
        s2 = self._slot1(v, self.r2k, self.r2mask)
        if s2 >= 0:
            pay = int(self.r2pay[s2].get())
            xi, pj, code = pay & 0xFFFFFF, (pay >> 24) & 0xFFFF, (pay >> 40) & 7
            x = int(self.r1list[xi].get())
            steps = self.chain_of(x)
            p = x if pj == 65535 else self.pool_h[pj]
            op, a, b = [("+", x, p), ("*", x, p), ("-", x, p), ("-", p, x), ("/", x, p), ("/", p, x)][code]
            steps.append((v, op, a, b))
            return steps
        raise RuntimeError(f"Value {v} missing from GPU tables")

    def search_best_hit(self, goals, n_targets, max_cost=9, run_tier2=True):
        """goals: list of (g_val, ti, base_c, base_reg, sign). Returns decoded best hit dict or None."""
        if not goals:
            return None
        gv = cp.asarray(np.array([g[0] for g in goals], dtype=np.uint64))
        gm = cp.asarray(np.array([(g[1] << 8) | g[2] for g in goals], dtype=np.uint32))
        best = cp.full(n_targets, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=cp.uint64)

        # Tier 1: A in R0 U R1
        n_01 = int(self.r01_vals.size)
        self._go("search_abc", n_01, (
            self.r01_vals, self.r01_costs, np.int32(n_01), np.int32(0),
            gv, gm, np.int32(len(goals)), self.Lu, np.int32(max_cost),
            self.pk, self.pmask, self.r1k, self.r1mask, self.r2k, self.r2mask,
            best
        ))
        hb1 = best.get()
        min_c1 = int(min((int(x) >> 56) for x in hb1 if x != 0xFFFFFFFFFFFFFFFF)) if np.any(hb1 != 0xFFFFFFFFFFFFFFFF) else 999

        # Tier 2: A in R2 (skip only if we already found cost <= 3)
        if run_tier2 and min_c1 > 3 and self.nr2 > 0:
            # Cap goals sent to Tier 2 at <= 64 (targets + top 1 anchor per target)
            t2_idx = []
            seen_per_t = {}
            for idx, (_, ti, bc, _, _) in enumerate(goals):
                if bc == 0 or seen_per_t.get(ti, 0) < 2:
                    t2_idx.append(idx)
                    seen_per_t[ti] = seen_per_t.get(ti, 0) + 1
                if len(t2_idx) >= 64:
                    break
            gv2 = cp.asarray(np.array([goals[k][0] for k in t2_idx], dtype=np.uint64))
            gm2 = cp.asarray(np.array([(goals[k][1] << 8) | goals[k][2] for k in t2_idx], dtype=np.uint32))
            self._go("search_abc", self.nr2, (
                self.r2_slice, cp.empty(0, dtype=cp.int32), np.int32(self.nr2), np.int32(1),
                gv2, gm2, np.int32(len(t2_idx)), self.Lu, np.int32(min(max_cost, min_c1)),
                self.pk, self.pmask, self.r1k, self.r1mask, self.r2k, self.r2mask,
                best
            ))
            # Remap global goal index if Tier 2 wrote to best
            hb2 = best.get()
            winner_val = None
            winner_c = 999
            used_t2 = False
            for x, x1 in zip(hb2, hb1):
                xv = int(x)
                if xv == 0xFFFFFFFFFFFFFFFF:
                    continue
                c = xv >> 56
                if c < winner_c:
                    winner_c = c
                    winner_val = xv
                    used_t2 = (xv != int(x1))
            if winner_val is None:
                return None
            gi_raw = (winner_val >> 48) & 0xFF
            gi = t2_idx[gi_raw] if ((winner_val >> 43) & 1) else gi_raw
        else:
            valid = [int(x) for x in hb1 if x != 0xFFFFFFFFFFFFFFFF]
            if not valid:
                return None
            winner_val = min(valid)
            winner_c = winner_val >> 56
            gi = (winner_val >> 48) & 0xFF

        mode = (winner_val >> 44) & 0xF
        tier = (winner_val >> 43) & 1
        a_idx = winner_val & ((1 << 43) - 1)
        A = int(self.r2_slice[a_idx].get()) if tier else int(self.r01_vals[a_idx].get())
        G, ti, base_c, base_reg, base_sign = goals[gi]
        return {
            "cost": int(winner_c),
            "goal": G,
            "ti": ti,
            "base_reg": base_reg,
            "base_sign": base_sign,
            "mode": mode,
            "A": A,
        }

    def search_best_anchor(self, targets, cur_delta_bits):
        if not targets or self.nr2 == 0:
            return None
        if self.sorted_r2 is None:
            self.sorted_r2 = cp.sort(self.r2_slice)
        tg = cp.asarray(np.array(targets, dtype=np.uint64))
        cd = cp.asarray(np.array(cur_delta_bits, dtype=np.int32))
        out = cp.full(1, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=cp.uint64)
        n_01 = int(self.r01_vals.size)
        self._go("search_best_anchor", n_01, (
            self.r01_vals, self.r01_costs, np.int32(n_01),
            self.sorted_r2, np.int32(self.nr2),
            tg, np.int32(len(targets)), self.Lu, cd, out
        ))
        pv = int(out.get()[0])
        if pv == 0xFFFFFFFFFFFFFFFF:
            return None
        kind = (pv >> 49) & 1
        ti = (pv >> 43) & 0x3F
        if kind == 0:
            a_idx = pv & 0xFFFF
            A = int(self.r01_vals[a_idx].get())
            return {"kind": 0, "ti": ti, "A": A, "B": None}
        else:
            b_idx = (pv >> 16) & 0x7FFFFFF
            a_idx = pv & 0xFFFF
            A = int(self.r01_vals[a_idx].get())
            B = int(self.sorted_r2[b_idx].get())
            return {"kind": 1, "ti": ti, "A": A, "B": B}


class LiveMachine:
    """Strict 48-register machine maintaining <= (n_regs - 4) persistent live registers + >= 4 scratch registers."""

    def __init__(self, starts, targets, L, n_regs=48, m_live=44):
        self.starts = [int(x) for x in starts]
        self.target_list = [int(t) for t in targets]
        self.target_set = set(self.target_list)
        self.L = int(L)
        self.n_regs = int(n_regs)
        self.m_live = min(int(m_live), self.n_regs - 4)
        self.regs = [None] * self.n_regs
        self.pinned = set()
        self.live_set = set()
        for i, v in enumerate(self.starts):
            self.regs[i] = v
            self.pinned.add(i)
            self.live_set.add(i)
        self.prog = []
        self.solved = set(self.starts) & self.target_set
        self.val_step = {}
        for i, v in enumerate(self.starts):
            self.val_step.setdefault(v, 0)
        self.max_t_bits = max(t.bit_length() for t in self.target_list)
        self.min_t_bits = min(t.bit_length() for t in self.target_list)

    def rem_targets(self):
        return [t for t in self.target_list if t not in self.solved]

    def live_val_to_reg(self):
        m = {}
        # Prefer pinned regs when duplicates exist
        for r in sorted(self.live_set, key=lambda r: (r not in self.pinned, r)):
            v = self.regs[r]
            if v is not None and v not in m:
                m[v] = r
        return m

    def scratch_pool(self):
        return [r for r in range(self.n_regs) if r not in self.live_set]

    def emit(self, op, r1, r2, dst):
        assert dst not in self.live_set, f"Attempted overwrite of live reg {dst}"
        a, b = self.regs[r1], self.regs[r2]
        assert a is not None and b is not None
        res = apply_host(op, a, b, self.L)
        assert res > 0, f"Invalid op {a} {op} {b}"
        self.regs[dst] = res
        self.prog.append([op, int(r1), int(r2), int(dst)])
        self.val_step[res] = len(self.prog)
        if res in self.target_set:
            self.solved.add(res)
        return res

    def _emit_chain_into(self, val, chain, reg_map, dst):
        """Materialize val (given its GPU chain from live_set) into dst if not already in reg_map. Returns reg."""
        if val in reg_map:
            return reg_map[val]
        assert chain, f"Empty chain for missing val {val}"
        for idx, (res_v, op, a_v, b_v) in enumerate(chain):
            if res_v in reg_map:
                continue
            ra = reg_map[a_v]
            rb = reg_map[b_v]
            out_v = self.emit(op, ra, rb, dst)
            assert out_v == res_v
            # Update reg_map: dst now holds out_v (remove whatever else was mapped exclusively to dst)
            for k in [k for k, r in reg_map.items() if r == dst]:
                del reg_map[k]
            reg_map[out_v] = dst
        return reg_map[val]

    def emit_decoded(self, hit_ops, keep_candidates, cfg):
        """
        Execute a high-level sequence in scratch registers (<=4) and optionally promote useful values into live_set.
        hit_ops: dict describing either:
          - direct value chains: {"type": "val", "chain": [...], "target": V}
          - FMA/add/mul hit: {"type": "abc", "mode": ..., "A": A, "chainA": ..., "B": B, "chainB": ...,
                              "C": C, "chainC": ..., "base_reg": ..., "base_sign": ..., "goal": G}
          - product anchor: {"type": "prod", "A": A, "chainA": ..., "B": B, "chainB": ...}
        """
        scratch = self.scratch_pool()
        assert len(scratch) >= 4
        reg_map = self.live_val_to_reg()
        promoted_candidates = {}  # val -> reg (only scratch regs with surviving values)

        def clean_stale(r_written, new_v):
            for k in [k for k, r in reg_map.items() if r == r_written]:
                del reg_map[k]
            reg_map[new_v] = r_written
            for k in [k for k, r in list(promoted_candidates.items()) if r == r_written]:
                del promoted_candidates[k]
            if new_v in keep_candidates:
                promoted_candidates[new_v] = r_written

        if hit_ops["type"] == "val":
            V = hit_ops["target"]
            if V not in reg_map:
                r_out = self._emit_chain_into(V, hit_ops["chain"], reg_map, scratch[0])
                clean_stale(r_out, V)
        elif hit_ops["type"] == "prod":
            A, B = hit_ops["A"], hit_ops["B"]
            rA = self._emit_chain_into(A, hit_ops["chainA"], reg_map, scratch[0])
            if A in keep_candidates and rA == scratch[0]:
                promoted_candidates[A] = rA
            rB = reg_map[B] if B in reg_map else self._emit_chain_into(B, hit_ops["chainB"], reg_map, scratch[1])
            if B in keep_candidates and rB in scratch:
                promoted_candidates[B] = rB
            P = self.emit("*", rA, rB, scratch[2])
            clean_stale(scratch[2], P)
            promoted_candidates[P] = scratch[2]
        elif hit_ops["type"] == "abc":
            mode = hit_ops["mode"]
            A = hit_ops["A"]
            B = hit_ops.get("B")
            C = hit_ops.get("C")
            rA = reg_map[A] if A in reg_map else self._emit_chain_into(A, hit_ops["chainA"], reg_map, scratch[0])
            if A in keep_candidates and rA == scratch[0]:
                promoted_candidates[A] = rA

            if mode == 7:
                rG = rA
            elif mode in (0, 1, 2):  # G = A+C, A-C, C-A
                rC = reg_map[C] if C in reg_map else self._emit_chain_into(C, hit_ops["chainC"], reg_map, scratch[1])
                if C in keep_candidates and rC == scratch[1]:
                    promoted_candidates[C] = rC
                op, x, y = {0: ("+", rA, rC), 1: ("-", rA, rC), 2: ("-", rC, rA)}[mode]
                G_val = self.emit(op, x, y, scratch[2])
                clean_stale(scratch[2], G_val)
                rG = scratch[2]
            elif mode in (3, 4):  # G = A*B, A/B
                rB = reg_map[B] if B in reg_map else self._emit_chain_into(B, hit_ops["chainB"], reg_map, scratch[1])
                if B in keep_candidates and rB == scratch[1]:
                    promoted_candidates[B] = rB
                op = "*" if mode == 3 else "/"
                G_val = self.emit(op, rA, rB, scratch[2])
                clean_stale(scratch[2], G_val)
                rG = scratch[2]
            else:  # mode 5: G = A*B + C; mode 6: G = A*B - C
                rB = reg_map[B] if B in reg_map else self._emit_chain_into(B, hit_ops["chainB"], reg_map, scratch[1])
                if B in keep_candidates and rB == scratch[1]:
                    promoted_candidates[B] = rB
                P_val = self.emit("*", rA, rB, scratch[2])
                clean_stale(scratch[2], P_val)
                rC = reg_map[C] if C in reg_map else self._emit_chain_into(C, hit_ops["chainC"], reg_map, scratch[3])
                op2, x2, y2 = ("+", scratch[2], rC) if mode == 5 else ("-", scratch[2], rC)
                dst_g = scratch[3] if hit_ops["base_reg"] >= 0 or P_val in keep_candidates else scratch[2]
                G_val = self.emit(op2, x2, y2, dst_g)
                clean_stale(dst_g, G_val)
                rG = dst_g

            base_reg = hit_ops["base_reg"]
            if base_reg >= 0:
                base_sign = hit_ops["base_sign"]
                op_anc, x_anc, y_anc = ("+", base_reg, rG) if base_sign > 0 else ("-", base_reg, rG)
                dst_t = scratch[3]
                T_val = self.emit(op_anc, x_anc, y_anc, dst_t)
                clean_stale(dst_t, T_val)
                promoted_candidates[T_val] = dst_t

        self._promote_and_evict(
            promoted_candidates, cfg,
            subgoal_vals=hit_ops.get("subgoal_vals"),
            force_keep=hit_ops.get("force_keep"),
        )

    def _band_of(self, v):
        b = v.bit_length()
        if b >= self.min_t_bits - 12:
            return 3  # high anchor band
        if b <= 11:
            return 0  # small constants
        if b <= 23:
            return 1  # medium factors
        return 2      # upper-mid hubs

    def _util_score(self, r, rem, subgoal_vals, band_counts, quotas, cfg):
        if r in self.pinned:
            return 1e18
        v = self.regs[r]
        if subgoal_vals and v in subgoal_vals:
            return 1e9
        b = self._band_of(v)
        # Band scarcity bonus
        scarcity = max(-8.0, (quotas[b] - band_counts[b]) * 3.5)
        rec = (self.val_step.get(v, 0) / max(1, len(self.prog))) * cfg["rec_w"]
        if b == 3:
            # High-bit anchor only valuable if close to an unsolved target
            best_gain = 0.0
            for t in rem:
                d = abs(t - v)
                if 0 < d < t // 2:
                    g = float(t.bit_length() - d.bit_length())
                    if g > best_gain:
                        best_gain = g
            if best_gain <= 0.0:
                return -100.0 + rec
            return best_gain * 5.0 + scarcity + rec
        if v == 1 or v == 2:
            return 80.0
        # For low/mid bands, prefer compact/power-of-2/non-duplicate bit widths + recency
        score = scarcity + rec
        if b == 0:
            score += max(0.0, 12.0 - math.log2(v + 1)) * 1.4
            if (v & (v - 1)) == 0:
                score += 6.0
        elif b == 1:
            score += 6.0
        else:
            score += 4.0
        return score

    def _promote_and_evict(self, cand_map, cfg, subgoal_vals=None, force_keep=None):
        if not cand_map:
            return
        rem = self.rem_targets()
        if not rem:
            return
        quotas = cfg["quotas"]
        force_keep = force_keep or set()
        # First add into empty slots if live_set < m_live
        for v, r in list(cand_map.items()):
            if r in self.live_set or self.regs[r] != v:
                continue
            # Avoid adding duplicate value already in live_set
            if v in {self.regs[lr] for lr in self.live_set}:
                continue
            if len(self.live_set) < self.m_live:
                self.live_set.add(r)
                continue
            # Compare against worst evictable live register
            bc = [0, 0, 0, 0]
            for lr in self.live_set:
                bc[self._band_of(self.regs[lr])] += 1
            worst_r = None
            worst_s = 1e18
            for lr in self.live_set:
                if lr in self.pinned:
                    continue
                sc = self._util_score(lr, rem, subgoal_vals, bc, quotas, cfg)
                if sc < worst_s:
                    worst_s = sc
                    worst_r = lr
            if worst_r is not None:
                if v in force_keep or (subgoal_vals and v in subgoal_vals):
                    self.live_set.remove(worst_r)
                    self.live_set.add(r)
                    continue
                bc_cand = list(bc)
                bc_cand[self._band_of(self.regs[worst_r])] -= 1
                self.live_set.add(r)
                cand_s = self._util_score(r, rem, subgoal_vals, bc_cand, quotas, cfg)
                self.live_set.remove(r)
                if cand_s > worst_s + 0.5:
                    self.live_set.remove(worst_r)
                    self.live_set.add(r)


def bootstrap_machine(m: LiveMachine, max_ops=18):
    """Build compact initial constants + multi-band start combos into live_set."""
    vset = {m.regs[r] for r in m.live_set}
    # Always build 1 if absent
    if 1 not in vset:
        sr = m.starts[0]
        r0 = next(r for r in m.pinned if m.regs[r] == sr)
        dst = m.scratch_pool()[0]
        v = m.emit("/", r0, r0, dst)
        m.live_set.add(dst)
        vset.add(v)
        if not m.rem_targets():
            return

    desired = [2, 3, 4, 5, 6, 8, 9, 10, 12, 16, 20, 24, 32, 64, 128, 256]
    max_boot_bits = min(30, max(20, m.min_t_bits // 2 + 2))
    while len(m.prog) < max_ops and len(m.live_set) < m.m_live - 2:
        live_list = sorted(m.live_set)
        covered_buckets = {v.bit_length() // 4 for v in vset}
        best = None
        best_sc = -1e9
        t_set = set(m.rem_targets())
        for i, ri in enumerate(live_list):
            vi = m.regs[ri]
            for rj in live_list[:i + 1]:
                vj = m.regs[rj]
                cands = [("+", ri, rj), ("*", ri, rj)]
                if vi != vj:
                    cands.append(("-" , ri if vi > vj else rj, rj if vi > vj else ri))
                for op, x, y in cands:
                    v = apply_host(op, m.regs[x], m.regs[y], m.L)
                    if not v or v in vset:
                        continue
                    bl = v.bit_length()
                    if bl > max_boot_bits + 4:
                        continue
                    sc = 0.0
                    if v in t_set:
                        sc += 1000.0
                    elif v in desired:
                        sc += 42.0 + (20.0 / (desired.index(v) + 1))
                    elif (bl // 4) not in covered_buckets and bl <= max_boot_bits and len(m.prog) >= min(8, max_ops // 2):
                        sc += 55.0
                    elif v <= 200 and (v & (v - 1)) == 0:
                        sc += 25.0
                    elif v <= 64:
                        sc += 18.0
                    elif v <= 4096:
                        sc += 8.0
                    elif bl <= max_boot_bits:
                        sc += 4.0
                    if v <= 10000:
                        sc += 2.0
                    if sc > best_sc:
                        best_sc = sc
                        best = (op, x, y)
        if best is None or best_sc <= 0:
            break
        dst = m.scratch_pool()[0]
        v = m.emit(best[0], best[1], best[2], dst)
        m.live_set.add(dst)
        vset.add(v)
        if not m.rem_targets():
            break


def reconstruct_hit(eng: GPUEngine, hit, L):
    G = hit["goal"]
    mode = hit["mode"]
    A = hit["A"]
    chainA = eng.chain_of(A)
    res = {
        "type": "abc",
        "mode": mode,
        "A": A,
        "chainA": chainA,
        "base_reg": hit["base_reg"],
        "base_sign": hit["base_sign"],
        "goal": G,
    }
    if mode == 7:
        return res
    if mode in (0, 1, 2):
        C = (G - A) if mode == 0 else ((A - G) if mode == 1 else (G + A))
        res["C"] = C
        res["chainC"] = eng.chain_of(C)
    elif mode == 3:
        B = G // A
        res["B"] = B
        res["chainB"] = eng.chain_of(B)
    elif mode == 4:
        B = A // G
        res["B"] = B
        res["chainB"] = eng.chain_of(B)
    elif mode == 5:
        B = G // A
        C = G - A * B
        res["B"] = B
        res["C"] = C
        res["chainB"] = eng.chain_of(B)
        res["chainC"] = eng.chain_of(C)
    elif mode == 6:
        B = (G // A) + 1
        C = A * B - G
        res["B"] = B
        res["C"] = C
        res["chainB"] = eng.chain_of(B)
        res["chainC"] = eng.chain_of(C)
    return res


def solve_puzzle(eng: GPUEngine, puzzle, cfg, trace=False):
    starts = puzzle["starts"]
    targets = puzzle["targets"]
    L = puzzle["limit"]
    n_regs = puzzle["regs"]

    m = LiveMachine(starts, targets, L, n_regs=n_regs, m_live=cfg["m_live"])
    bootstrap_machine(m, max_ops=cfg["boot_ops"])

    hit_hist = {}
    fallbacks = 0
    subgoals = []  # temporary subgoals for 60b quotient splits
    seen_fb_vals = set()

    for it in range(320):
        rem = m.rem_targets()
        if not rem:
            break
        if len(m.prog) >= 1200:
            return None, {"reason": "len_abort"}

        live_map = m.live_val_to_reg()
        pool_vals = list(live_map.keys())
        eng.build_tables(pool_vals, L)
        sg_set = set(subgoals)

        # 1) Immediate target absorption from R0/R1/R2
        t_costs = eng.lookup_costs(rem)
        best_imm = None
        for t, c in zip(rem, t_costs):
            if 0 <= c <= 2 and (best_imm is None or c < best_imm[0]):
                best_imm = (int(c), t)
        if best_imm is not None and best_imm[0] <= 2:
            c, t = best_imm
            hit_hist[c] = hit_hist.get(c, 0) + 1
            if c > 0:
                chain = eng.chain_of(t)
                m.emit_decoded({"type": "val", "chain": chain, "target": t, "subgoal_vals": sg_set}, {t}, cfg)
            else:
                m.solved.add(t)
            continue

        # 2) Build goals list (real targets + subgoals + top-K closest live anchors per target)
        active_t = rem + [sg for sg in subgoals if sg not in live_map]
        goals = []
        cur_delta_bits = []
        for ti, t in enumerate(active_t):
            goals.append((t, ti, 0, -1, 0))
            deltas = []
            for lv, lr in live_map.items():
                d = abs(t - lv)
                if 0 < d < (t >> 1):
                    deltas.append((d, lr, 1 if t > lv else -1))
            deltas.sort(key=lambda x: x[0])
            for d, lr, sgn in deltas[:cfg["k_anchor"]]:
                goals.append((d, ti, 1, lr, sgn))
            if ti < len(rem):
                cur_delta_bits.append(deltas[0][0].bit_length() if deltas else t.bit_length())

        # Quick check of anchor deltas in lookup3 before launching search_abc
        delta_goals = [g for g in goals if g[2] == 1]
        if delta_goals:
            dc = eng.lookup_costs([g[0] for g in delta_goals])
            best_d = None
            for g, c in zip(delta_goals, dc):
                if 0 <= c <= 2 and (best_d is None or c + 1 < best_d[0]):
                    best_d = (int(c) + 1, g)
            if best_d is not None and best_d[0] <= 3:
                tc, g = best_d
                d_val, ti, _, lr, sgn = g
                t_val = active_t[ti]
                hit_hist[tc] = hit_hist.get(tc, 0) + 1
                chain = eng.chain_of(d_val)
                m.emit_decoded({
                    "type": "abc", "mode": 7, "A": d_val, "chainA": chain,
                    "base_reg": lr, "base_sign": sgn, "goal": d_val,
                    "subgoal_vals": sg_set,
                }, {t_val}, cfg)
                if t_val in subgoals and t_val in m.live_val_to_reg():
                    subgoals.remove(t_val)
                continue

        goals = goals[:192]
        hit = eng.search_best_hit(goals, len(active_t), max_cost=cfg["max_hit_cost"], run_tier2=True)

        if hit is not None:
            c = hit["cost"]
            hit_hist[c] = hit_hist.get(c, 0) + 1
            t_val = active_t[hit["ti"]]
            dec = reconstruct_hit(eng, hit, L)
            dec["subgoal_vals"] = sg_set
            keeps = {t_val, dec["A"]}
            if "B" in dec:
                keeps.add(dec["B"])
            if "B" in dec and dec["mode"] in (5, 6):
                keeps.add(dec["A"] * dec["B"])
            m.emit_decoded(dec, keeps, cfg)
            if t_val in subgoals and (t_val in m.live_val_to_reg() or t_val in live_map):
                subgoals.remove(t_val)
            continue

        # 3) Fallback: build highest-leverage anchor product P = A * B closer to a target, OR push quotient subgoal
        fallbacks += 1
        anc = eng.search_best_anchor(rem[:24], cur_delta_bits[:24])
        if anc is not None:
            A = anc["A"]
            t_val = rem[anc["ti"]]
            cand_v = A if anc["kind"] == 0 else A * anc["B"]
            if cand_v not in seen_fb_vals and cand_v not in live_map:
                seen_fb_vals.add(cand_v)
                if anc["kind"] == 0:
                    chainA = eng.chain_of(A)
                    m.emit_decoded({
                        "type": "val", "chain": chainA, "target": A,
                        "subgoal_vals": sg_set, "force_keep": {A},
                    }, {A}, cfg)
                else:
                    B = anc["B"]
                    P = A * B
                    chainA = eng.chain_of(A)
                    chainB = eng.chain_of(B)
                    m.emit_decoded({
                        "type": "prod", "A": A, "chainA": chainA, "B": B, "chainB": chainB,
                        "subgoal_vals": sg_set, "force_keep": {P},
                    }, {A, B, P}, cfg)
                if trace and fallbacks <= 10:
                    print(f"    [fb {fallbacks}] it={it} prog={len(m.prog)} rem={len(rem)} anc kind={anc['kind']} bits={cand_v.bit_length()}", flush=True)
                continue

        # Horner subgoal fallback if even anchor failed: pick medium pool value A (14..24b) dividing smallest rem target
        t_min = min(rem)
        mids = [v for v in pool_vals if (1 << 12) <= v <= (1 << 24) and t_min > 4 * v]
        pick_a = mids[-1] if mids else max(v for v in pool_vals if v >= 2 and v * 2 < t_min)
        q_sub = t_min // pick_a
        if q_sub > 1 and q_sub not in subgoals and len(subgoals) < 3:
            subgoals.append(q_sub)
        else:
            return None, {"reason": "stall", "rem": len(rem), "fallbacks": fallbacks}

    if m.rem_targets():
        return None, {"reason": "max_iters", "rem": len(m.rem_targets()), "fallbacks": fallbacks}
    ok, info = validate_program_local(starts, targets, L, n_regs, m.prog)
    if not ok:
        return None, {"reason": f"invalid:{info}"}
    return m.prog, {
        "len": len(m.prog),
        "hit_hist": hit_hist,
        "fallbacks": fallbacks,
        "nr1": eng.nr1,
        "nr2": eng.nr2,
    }


CONFIGS = [
    {"name": "c0_44_b18_k2", "m_live": 44, "boot_ops": 18, "k_anchor": 2, "max_hit_cost": 9, "quotas": [9, 17, 11, 7], "rec_w": 3.0},
    {"name": "c1_43_b22_k3", "m_live": 43, "boot_ops": 22, "k_anchor": 3, "max_hit_cost": 9, "quotas": [8, 16, 12, 7], "rec_w": 4.0},
    {"name": "c2_44_b14_k3", "m_live": 44, "boot_ops": 14, "k_anchor": 3, "max_hit_cost": 8, "quotas": [8, 18, 12, 6], "rec_w": 2.5},
    {"name": "c3_43_b20_k2", "m_live": 43, "boot_ops": 20, "k_anchor": 2, "max_hit_cost": 9, "quotas": [10, 17, 10, 6], "rec_w": 5.0},
]


def run_all(puzzles):
    eng = GPUEngine()
    results = []
    # Sanity gate on first 2 puzzles (scored_0647, scored_0932)
    sanity_ratios = []
    for idx, pz in enumerate(puzzles):
        t0 = time.time()
        best_prog = None
        best_meta = None
        best_cfg = None
        for cfg in CONFIGS:
            prog, meta = solve_puzzle(eng, pz, cfg, trace=(idx < 2))
            if prog is not None and (best_prog is None or len(prog) < len(best_prog)):
                best_prog = prog
                best_meta = meta
                best_cfg = cfg["name"]
        dt = time.time() - t0
        ratio = (len(best_prog) / pz["m26_len"]) if best_prog is not None else 9.99
        row = {
            "id": pz["id"],
            "family": pz["family"],
            "m26_len": pz["m26_len"],
            "fresh_len": len(best_prog) if best_prog else None,
            "ratio": round(ratio, 3),
            "cfg": best_cfg,
            "meta": best_meta,
            "elapsed_s": round(dt, 2),
            "prog": best_prog,
        }
        results.append(row)
        print(
            f"[{idx+1:2d}/{len(puzzles)}] {pz['id']} ({pz['family']}): m26={pz['m26_len']} fresh={row['fresh_len']} "
            f"ratio={ratio:.3f} cfg={best_cfg} meta={best_meta} t={dt:.1f}s",
            flush=True,
        )
        if idx < 2:
            sanity_ratios.append(ratio)
        if idx == 1 and min(sanity_ratios) > 1.35:
            print(f"SANITY GATE TRIGGERED: min ratio {min(sanity_ratios):.3f} > 1.35 on first 2 puzzles. Aborting sweep early!", flush=True)
            break

    payload = base64.b64encode(zlib.compress(json.dumps(results, separators=(",", ":")).encode("utf-8"), 9)).decode("ascii")
    print(f"M28_RESULTS_B64:{payload}", flush=True)
    return results
