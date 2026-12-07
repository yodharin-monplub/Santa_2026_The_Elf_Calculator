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
extern "C" __global__ void collect_band(const u64* __restrict__ r2list, int nr2, u64 lo, u64 hi, int stride,
                                        u64* out, unsigned int* cnt, unsigned int max_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    long long idx = (long long)i * stride;
    if (idx >= nr2) return;
    u64 v = r2list[idx];
    if (v >= lo && v <= hi) {
        unsigned int s = atomicAdd(cnt, 1u);
        if (s < max_out) out[s] = v;
    }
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
extern "C" __global__ void score_shared_hubs(
    const u64* __restrict__ hcands, const int* __restrict__ hcosts, int nh,
    const u64* __restrict__ targets, int nt, u64 L,
    const u64* __restrict__ pk, u64 pmask,
    const u64* __restrict__ r1k, u64 r1mask,
    const u64* __restrict__ r2k, u64 r2mask,
    float* out_scores, int* out_hits
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nh) return;
    u64 h = hcands[i];
    if (h < 1024ULL || h > (1ULL << 28)) { out_scores[i] = -1e9f; out_hits[i] = 0; return; }
    float total = -(float)hcosts[i] * 3.0f;
    int hits = 0;
    for (int j = 0; j < nt; j++) {
        u64 T = targets[j];
        if (T <= h * 2ULL) continue;
        u64 q = T / h;
        u64 r = T - q * h;
        float bg = 0.0f;
        if (r == 0ULL) {
            int cq = cost3(q, pk, pmask, r1k, r1mask, r2k, r2mask);
            bg = 35.0f + (cq <= 2 ? 50.0f : 0.0f);
        } else {
            int cr1 = cost3(r, pk, pmask, r1k, r1mask, r2k, r2mask);
            if (cr1 <= 1) {
                int cq1 = cost3(q, pk, pmask, r1k, r1mask, r2k, r2mask);
                float sc = (cr1 == 0 ? 18.0f : 9.0f) + (cq1 <= 2 ? 40.0f : 0.0f);
                if (sc > bg) bg = sc;
            }
            u64 r2 = h - r;
            if (T <= L - r2) {
                int cr2 = cost3(r2, pk, pmask, r1k, r1mask, r2k, r2mask);
                if (cr2 <= 1) {
                    int cq2 = cost3(q + 1ULL, pk, pmask, r1k, r1mask, r2k, r2mask);
                    float sc = (cr2 == 0 ? 18.0f : 9.0f) + (cq2 <= 2 ? 40.0f : 0.0f);
                    if (sc > bg) bg = sc;
                }
            }
        }
        if (bg > 0.0f) { total += bg; hits++; }
    }
    if (hits > 1) total += (float)(hits - 1) * 10.0f;
    out_scores[i] = hits > 0 ? total : -1e9f;
    out_hits[i] = hits;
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
        if (cA + base_c > max_cost) continue;

        if (A == G) {
            int tc = cA + base_c;
            if (tc <= max_cost) atomicMin(&best_packed[ti], pack_hit(tc, gi, 7, tier, (u64)i));
            continue;
        }
        if (G > A) {
            int cC = cost3(G - A, pk, pmask, r1k, r1mask, r2k, r2mask);
            int tc = cA + cC + 1 + base_c;
            if (tc <= max_cost) atomicMin(&best_packed[ti], pack_hit(tc, gi, 0, tier, (u64)i));
        }
        if (A > G) {
            int cC = cost3(A - G, pk, pmask, r1k, r1mask, r2k, r2mask);
            int tc = cA + cC + 1 + base_c;
            if (tc <= max_cost) atomicMin(&best_packed[ti], pack_hit(tc, gi, 1, tier, (u64)i));
            if (A % G == 0ULL) {
                int cB = cost3(A / G, pk, pmask, r1k, r1mask, r2k, r2mask);
                int tc4 = cA + cB + 1 + base_c;
                if (tc4 <= max_cost) atomicMin(&best_packed[ti], pack_hit(tc4, gi, 4, tier, (u64)i));
            }
        }
        if (G <= L - A) {
            int cC = cost3(G + A, pk, pmask, r1k, r1mask, r2k, r2mask);
            int tc = cA + cC + 1 + base_c;
            if (tc <= max_cost) atomicMin(&best_packed[ti], pack_hit(tc, gi, 2, tier, (u64)i));
        }
        if (A >= 2ULL) {
            u64 q = G / A;
            u64 r = G - q * A;
            if (r == 0ULL && q >= 2ULL) {
                int cB = cost3(q, pk, pmask, r1k, r1mask, r2k, r2mask);
                int tc = cA + cB + 1 + base_c;
                if (tc <= max_cost) atomicMin(&best_packed[ti], pack_hit(tc, gi, 3, tier, (u64)i));
            } else {
                if (q >= 2ULL && cA + 2 + base_c <= max_cost) {
                    int cB = cost3(q, pk, pmask, r1k, r1mask, r2k, r2mask);
                    if (cA + cB + 2 + base_c <= max_cost) {
                        int cC = cost3(r, pk, pmask, r1k, r1mask, r2k, r2mask);
                        int tc = cA + cB + cC + 2 + base_c;
                        if (tc <= max_cost) atomicMin(&best_packed[ti], pack_hit(tc, gi, 5, tier, (u64)i));
                    }
                }
                u64 q1 = q + 1ULL;
                if (cA + 2 + base_c <= max_cost && __umul64hi(A, q1) == 0ULL) {
                    u64 prod = A * q1;
                    if (prod <= L) {
                        u64 r2 = prod - G;
                        if (r2 > 0ULL) {
                            int cB = cost3(q1, pk, pmask, r1k, r1mask, r2k, r2mask);
                            if (cA + cB + 2 + base_c <= max_cost) {
                                int cC = cost3(r2, pk, pmask, r1k, r1mask, r2k, r2mask);
                                int tc = cA + cB + cC + 2 + base_c;
                                if (tc <= max_cost) atomicMin(&best_packed[ti], pack_hit(tc, gi, 6, tier, (u64)i));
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
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= n_cand) return;
    u64 A = cands[i];
    if (A < 2ULL) return;
    int cA = c_costs[i];
    for (int ti = 0; ti < n_targets; ti++) {
        u64 T = targets[ti];
        int cur_db = cur_delta_bits[ti];
        u64 d0 = (T > A) ? (T - A) : (A - T);
        if (d0 > 0ULL && d0 < T) {
            int db = 64 - __clzll(d0);
            if (db + 4 < cur_db) {
                int score = db * 8 + cA * 12;
                u64 packed = ((u64)(score & 0x3FFF) << 50) | ((u64)0ULL << 49) | ((u64)(ti & 0x3F) << 43) | ((u64)i & 0xFFFFULL);
                atomicMin(&out_best_anchor[0], packed);
            }
        }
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


# -------- Exact Post-DCE Reallocator --------
def _dce_nodes_from_prog(starts, targets, prog):
    regs = [None] * 48
    reg_node = [-1] * 48
    nodes = []
    for i, s in enumerate(starts):
        regs[i] = int(s)
        reg_node[i] = len(nodes)
        nodes.append((int(s), None, -1, -1))
    target_set = set(int(t) for t in targets)
    first_t_node = {}
    for s in starts:
        if int(s) in target_set and int(s) not in first_t_node:
            first_t_node[int(s)] = reg_node[starts.index(s)]
    for op, a, b, dst in prog:
        na, nb = reg_node[a], reg_node[b]
        va, vb = regs[a], regs[b]
        res = apply_host(op, va, vb, (1 << 63))
        nid = len(nodes)
        nodes.append((res, op, na, nb))
        regs[dst] = res
        reg_node[dst] = nid
        if res in target_set and res not in first_t_node:
            first_t_node[res] = nid
    need = set()
    st = list(first_t_node.values())
    while st:
        u = st.pop()
        if u in need:
            continue
        need.add(u)
        if nodes[u][1] is not None:
            st.append(nodes[u][2])
            st.append(nodes[u][3])
    for i in range(len(starts)):
        need.add(i)
    keep = sorted(need)
    remap = {old: new for new, old in enumerate(keep)}
    out_nodes = []
    for old in keep:
        v, op, a, b = nodes[old]
        out_nodes.append((v, op, remap[a], remap[b]) if op is not None else (v, None, -1, -1))
    return out_nodes


def _allocate_nodes(starts, nodes, regs_cnt):
    n = len(nodes)
    last = [-1] * n
    for k, (_, op, a, b) in enumerate(nodes):
        if op is not None:
            last[a] = max(last[a], k)
            last[b] = max(last[b], k)
    regof = [-1] * n
    busy = [False] * regs_cnt
    prog = []
    for i in range(len(starts)):
        regof[i] = i
        if last[i] >= 0:
            busy[i] = True
    for k, (_, op, a, b) in enumerate(nodes):
        if op is None:
            continue
        ra, rb = regof[a], regof[b]
        if last[a] == k:
            busy[ra] = False
        if last[b] == k:
            busy[rb] = False
        d = next((r for r in range(regs_cnt) if not busy[r]), None)
        if d is None:
            return None
        prog.append([op, ra, rb, d])
        regof[k] = d
        if last[k] > k:
            busy[d] = True
    return prog


def _schedule_nodes(nodes, rng, noise=0.0):
    n = len(nodes)
    users = [[] for _ in range(n)]
    indeg = [0] * n
    for k, (_, op, a, b) in enumerate(nodes):
        if op is None:
            continue
        users[a].append(k)
        if b != a:
            users[b].append(k)
        indeg[k] = 1 if a == b else 2
    rem = [len(u) for u in users]
    order = [k for k in range(n) if nodes[k][1] is None]
    ready = set()
    for k in order:
        for u in users[k]:
            indeg[u] -= 1
            if indeg[u] == 0:
                ready.add(u)
    while ready:
        best = max(ready, key=lambda u: (
            (rem[nodes[u][2]] == 1) + (nodes[u][3] != nodes[u][2] and rem[nodes[u][3]] == 1)
            + (rng.random() - 0.5) * noise, -u))
        ready.discard(best)
        order.append(best)
        a, b = nodes[best][2], nodes[best][3]
        rem[a] -= 1
        if b != a:
            rem[b] -= 1
        for u in users[best]:
            indeg[u] -= 1
            if indeg[u] == 0:
                ready.add(u)
    pos = {k: i for i, k in enumerate(order)}
    return [(nodes[k][0], nodes[k][1], pos[nodes[k][2]], pos[nodes[k][3]]) if nodes[k][1] is not None else (nodes[k][0], None, -1, -1) for k in order]


def post_dce_program(starts, targets, L, n_regs, prog):
    nodes = _dce_nodes_from_prog(starts, targets, prog)
    if len(nodes) - len(starts) >= len(prog):
        return prog, 0
    cand = _allocate_nodes(starts, nodes, n_regs)
    if cand is not None:
        ok, _ = validate_program_local(starts, targets, L, n_regs, cand)
        if ok and len(cand) < len(prog):
            return cand, len(prog) - len(cand)
    rng = random.Random(7)
    for tr in range(12):
        sn = _schedule_nodes(nodes, rng, noise=0.4 * tr)
        cand = _allocate_nodes(starts, sn, n_regs)
        if cand is not None:
            ok, _ = validate_program_local(starts, targets, L, n_regs, cand)
            if ok and len(cand) < len(prog):
                return cand, len(prog) - len(cand)
    return prog, 0


class GPUEngine:
    def __init__(self):
        self.mod = cp.RawModule(code=CUDA_SRC, options=("-std=c++14",))
        self.k = {n: self.mod.get_function(n) for n in [
            "build_pool", "build_r1", "build_r2", "compact_keys", "collect_band",
            "lookup3", "lookup1", "score_shared_hubs", "search_abc", "search_best_anchor"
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

        c2 = _pow2(int(2.0 * self.nr1 * (m + 1) * 5) + 64, cap=1 << 23)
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
        out = cp.zeros(1, dtype=cp.int64)
        self._go("lookup1", 1, (q, np.int32(1), keys, mask, out))
        return int(out.get()[0])

    def chain_of(self, v):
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

    def score_shared_hubs(self, rem_targets, lo_b=10, hi_b=28):
        if not rem_targets:
            return []
        lo_v = np.uint64(1 << lo_b)
        hi_v = np.uint64(min(self.L, (1 << hi_b) - 1))
        r1_all = self.r1_slice.get() if self.nr1 > 0 else np.empty(0, dtype=np.uint64)
        r1_filt = r1_all[(r1_all >= lo_v) & (r1_all <= hi_v)]
        max_r2 = 60000
        if self.nr2 > 0:
            stride = max(1, self.nr2 // (max_r2 * 2))
            n_scan = (self.nr2 + stride - 1) // stride
            r2_out = cp.zeros(max_r2, dtype=cp.uint64)
            r2_cnt = cp.zeros(1, dtype=cp.uint32)
            self._go("collect_band", n_scan, (self.r2_slice, np.int32(self.nr2), lo_v, hi_v, np.int32(stride), r2_out, r2_cnt, np.uint32(max_r2)))
            n_r2p = int(min(int(r2_cnt.get()[0]), max_r2))
            r2_filt = r2_out[:n_r2p].get()
        else:
            r2_filt = np.empty(0, dtype=np.uint64)
        hc = np.concatenate([r1_filt, r2_filt])
        hcosts = np.concatenate([np.ones(r1_filt.size, dtype=np.int32), np.full(r2_filt.size, 2, dtype=np.int32)])
        if hc.size == 0:
            return []
        hc_g = cp.asarray(hc)
        hco_g = cp.asarray(hcosts)
        tg_g = cp.asarray(np.array(rem_targets, dtype=np.uint64))
        sc_g = cp.zeros(hc.size, dtype=cp.float32)
        ht_g = cp.zeros(hc.size, dtype=cp.int32)
        self._go("score_shared_hubs", int(hc.size), (
            hc_g, hco_g, np.int32(hc.size), tg_g, np.int32(len(rem_targets)), self.Lu,
            self.pk, self.pmask, self.r1k, self.r1mask, self.r2k, self.r2mask, sc_g, ht_g
        ))
        sc = sc_g.get()
        ht = ht_g.get()
        valid = np.nonzero(ht > 0)[0]
        if valid.size == 0:
            return []
        top_k = min(32, int(valid.size))
        ord_idx = valid[np.argpartition(-sc[valid], top_k - 1)[:top_k]]
        ord_idx = ord_idx[np.argsort(-sc[ord_idx])]
        return [(int(hc[k]), float(sc[k]), int(ht[k]), int(hcosts[k])) for k in ord_idx]

    def search_best_hit(self, goals, n_targets, max_cost=9, run_tier2=True, rng=None, seed=0):
        """goals: list of dicts {G, ti, base_c, kind, meta}. Returns list of per-target best hit dicts (or best decoded hit)."""
        if not goals:
            return None
        gv = cp.asarray(np.array([g["G"] for g in goals], dtype=np.uint64))
        gm = cp.asarray(np.array([(g["ti"] << 8) | g["base_c"] for g in goals], dtype=np.uint32))
        best = cp.full(n_targets, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=cp.uint64)

        n_01 = int(self.r01_vals.size)
        self._go("search_abc", n_01, (
            self.r01_vals, self.r01_costs, np.int32(n_01), np.int32(0),
            gv, gm, np.int32(len(goals)), self.Lu, np.int32(max_cost),
            self.pk, self.pmask, self.r1k, self.r1mask, self.r2k, self.r2mask, best
        ))
        hb1 = best.get()
        min_c1 = int(min((int(x) >> 56) for x in hb1 if x != 0xFFFFFFFFFFFFFFFF)) if np.any(hb1 != 0xFFFFFFFFFFFFFFFF) else 999

        t2_map = None
        if run_tier2 and min_c1 > 3 and self.nr2 > 0:
            # Select <= 64 highest-leverage goals (compact G & small base_c) for R2 scan
            scored_g = sorted(
                range(len(goals)),
                key=lambda idx: (goals[idx]["base_c"] * 12 + goals[idx]["G"].bit_length(), goals[idx]["kind"], idx)
            )
            t2_map = scored_g[:64]
            gv2 = cp.asarray(np.array([goals[k]["G"] for k in t2_map], dtype=np.uint64))
            gm2 = cp.asarray(np.array([(goals[k]["ti"] << 8) | goals[k]["base_c"] for k in t2_map], dtype=np.uint32))
            self._go("search_abc", self.nr2, (
                self.r2_slice, cp.empty(0, dtype=cp.int32), np.int32(self.nr2), np.int32(1),
                gv2, gm2, np.int32(len(t2_map)), self.Lu, np.int32(min(max_cost, min_c1 + 1)),
                self.pk, self.pmask, self.r1k, self.r1mask, self.r2k, self.r2mask, best
            ))
            hb2 = best.get()
        else:
            hb2 = hb1

        cands = []
        for x in hb2:
            xv = int(x)
            if xv == 0xFFFFFFFFFFFFFFFF:
                continue
            tc = xv >> 56
            if tc > max_cost:
                continue
            tier = (xv >> 43) & 1
            gi_raw = (xv >> 48) & 0xFF
            gi = t2_map[gi_raw] if (tier == 1 and t2_map is not None) else gi_raw
            mode = (xv >> 44) & 0xF
            a_idx = xv & ((1 << 43) - 1)
            A = int(self.r2_slice[a_idx].get()) if tier else int(self.r01_vals[a_idx].get())
            g = goals[gi]
            cands.append((tc, g, mode, A))
        if not cands:
            return None
        min_tc = min(c[0] for c in cands)
        slack = 1 if (seed > 0 and min_tc >= 5) else 0
        pool_c = [c for c in cands if c[0] <= min_tc + slack]
        # Prefer lower cost, then lower kind (cleaner direct/div), then stochastic jitter if seed > 0
        chosen = min(pool_c, key=lambda c: (
            c[0] + (rng.uniform(0.0, 0.85) if (rng is not None and seed > 0) else 0.0),
            c[1]["kind"],
            c[1]["G"].bit_length(),
        ))
        tc, g, mode, A = chosen
        return {"cost": tc, "goal_obj": g, "mode": mode, "A": A}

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
    """Strict 48-register machine maintaining <= 44 persistent live registers + >= 4 scratch registers."""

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
        for v in self.starts:
            self.val_step.setdefault(v, 0)
        self.min_t_bits = min(t.bit_length() for t in self.target_list)
        self.max_t_bits = max(t.bit_length() for t in self.target_list)

    def rem_targets(self):
        return [t for t in self.target_list if t not in self.solved]

    def live_val_to_reg(self):
        m = {}
        for r in sorted(self.live_set, key=lambda r: (r not in self.pinned, r)):
            v = self.regs[r]
            if v is not None and v not in m:
                m[v] = r
        return m

    def scratch_pool(self):
        return [r for r in range(self.n_regs) if r not in self.live_set]

    def emit(self, op, r1, r2, dst):
        assert dst not in self.live_set, f"Overwrite of live reg {dst}"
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
        if val in reg_map:
            return reg_map[val]
        assert chain, f"Empty chain for {val}"
        for res_v, op, a_v, b_v in chain:
            if res_v in reg_map:
                continue
            ra = reg_map[a_v]
            rb = reg_map[b_v]
            out_v = self.emit(op, ra, rb, dst)
            assert out_v == res_v
            for k in [k for k, r in reg_map.items() if r == dst]:
                del reg_map[k]
            reg_map[out_v] = dst
        return reg_map[val]

    def emit_hit(self, hit_ops, keep_candidates, cfg):
        """
        Execute ANY base expression + outer anchor/quotient reconstruction strictly using <= 4 scratch regs!
        goal_wrap: None or dict describing kind 1..4 outer wrap from G:
          - kind=1: {"kind": 1, "base_reg": rX, "sign": +1|-1}       -> T = X +/- G
          - kind=2: {"kind": 2, "reg_m": rm}                         -> T = m * G
          - kind=3: {"kind": 3, "reg_m": rm, "reg_r": rr, "sign": s} -> T = m * G +/- rr
          - kind=4: {"kind": 4, "reg_m": rm, "r_chain": [...], "r_val": rv, "sign": s} -> T = m * G +/- r1_val
        """
        scratch = self.scratch_pool()
        assert len(scratch) >= 4
        reg_map = self.live_val_to_reg()
        promoted = {}

        def clean_stale(r_written, new_v):
            for k in [k for k, r in reg_map.items() if r == r_written]:
                del reg_map[k]
            reg_map[new_v] = r_written
            for k in [k for k, r in list(promoted.items()) if r == r_written]:
                del promoted[k]
            if new_v in keep_candidates and r_written in scratch:
                promoted[new_v] = r_written

        def pick_s(exclude=()):
            for s in scratch:
                if s not in exclude and s not in promoted.values():
                    return s
            for s in scratch:
                if s not in exclude:
                    return s
            raise RuntimeError("No scratch available")

        kind_ops = hit_ops["type"]
        rG = None
        if kind_ops == "val":
            V = hit_ops["target"]
            if V in reg_map:
                rG = reg_map[V]
            else:
                s0 = scratch[0]
                rG = self._emit_chain_into(V, hit_ops["chain"], reg_map, s0)
                clean_stale(rG, V)
        elif kind_ops == "prod":
            A, B = hit_ops["A"], hit_ops["B"]
            rA = reg_map[A] if A in reg_map else self._emit_chain_into(A, hit_ops["chainA"], reg_map, scratch[0])
            if A in keep_candidates and rA in scratch:
                promoted[A] = rA
            rB = reg_map[B] if B in reg_map else self._emit_chain_into(B, hit_ops["chainB"], reg_map, pick_s({rA}))
            if B in keep_candidates and rB in scratch:
                promoted[B] = rB
            s_out = pick_s({rA, rB})
            P = self.emit("*", rA, rB, s_out)
            clean_stale(s_out, P)
            rG = s_out
        elif kind_ops == "abc":
            mode = hit_ops["mode"]
            A = hit_ops["A"]
            B = hit_ops.get("B")
            C = hit_ops.get("C")
            rA = reg_map[A] if A in reg_map else self._emit_chain_into(A, hit_ops["chainA"], reg_map, scratch[0])
            if A in keep_candidates and rA in scratch:
                promoted[A] = rA
            if mode == 7:
                rG = rA
            elif mode in (0, 1, 2):
                rC = reg_map[C] if C in reg_map else self._emit_chain_into(C, hit_ops["chainC"], reg_map, pick_s({rA}))
                if C in keep_candidates and rC in scratch:
                    promoted[C] = rC
                op, x, y = {0: ("+", rA, rC), 1: ("-", rA, rC), 2: ("-", rC, rA)}[mode]
                s_g = pick_s({rA, rC})
                Gv = self.emit(op, x, y, s_g)
                clean_stale(s_g, Gv)
                rG = s_g
            elif mode in (3, 4):
                rB = reg_map[B] if B in reg_map else self._emit_chain_into(B, hit_ops["chainB"], reg_map, pick_s({rA}))
                if B in keep_candidates and rB in scratch:
                    promoted[B] = rB
                op = "*" if mode == 3 else "/"
                s_g = pick_s({rA, rB})
                Gv = self.emit(op, rA, rB, s_g)
                clean_stale(s_g, Gv)
                rG = s_g
            else:  # mode 5: A*B + C; mode 6: A*B - C
                rB = reg_map[B] if B in reg_map else self._emit_chain_into(B, hit_ops["chainB"], reg_map, pick_s({rA}))
                if B in keep_candidates and rB in scratch:
                    promoted[B] = rB
                s_p = pick_s({rA, rB})
                P_val = self.emit("*", rA, rB, s_p)
                clean_stale(s_p, P_val)
                s_c = pick_s({rA, rB, s_p})
                rC = reg_map[C] if C in reg_map else self._emit_chain_into(C, hit_ops["chainC"], reg_map, s_c)
                op2, x2, y2 = ("+", s_p, rC) if mode == 5 else ("-", s_p, rC)
                # Write G over s_c if s_c is scratch (preserving s_p=P if desired), else pick_s({s_p})
                dst_g = s_c if s_c in scratch else pick_s({s_p})
                Gv = self.emit(op2, x2, y2, dst_g)
                clean_stale(dst_g, Gv)
                rG = dst_g

        gw = hit_ops.get("goal_wrap")
        if gw is not None:
            wk = gw["kind"]
            if wk == 1:
                op_anc, x_anc, y_anc = ("+", gw["base_reg"], rG) if gw["sign"] > 0 else ("-", gw["base_reg"], rG)
                dst_t = pick_s({rG})
                Tv = self.emit(op_anc, x_anc, y_anc, dst_t)
                clean_stale(dst_t, Tv)
            elif wk == 2:
                dst_t = pick_s({rG})
                Tv = self.emit("*", gw["reg_m"], rG, dst_t)
                clean_stale(dst_t, Tv)
            elif wk == 3:
                s_pt = pick_s({rG})
                Pt = self.emit("*", gw["reg_m"], rG, s_pt)
                clean_stale(s_pt, Pt)
                op_r = "+" if gw["sign"] > 0 else "-"
                dst_t = pick_s({s_pt})
                Tv = self.emit(op_r, s_pt, gw["reg_r"], dst_t)
                clean_stale(dst_t, Tv)
            elif wk == 4:
                s_pt = pick_s({rG})
                Pt = self.emit("*", gw["reg_m"], rG, s_pt)
                clean_stale(s_pt, Pt)
                rv = gw["r_val"]
                s_rem = pick_s({s_pt})
                r_rem = reg_map[rv] if rv in reg_map else self._emit_chain_into(rv, gw["r_chain"], reg_map, s_rem)
                op_r = "+" if gw["sign"] > 0 else "-"
                dst_t = r_rem if r_rem in scratch else pick_s({s_pt})
                Tv = self.emit(op_r, s_pt, r_rem, dst_t)
                clean_stale(dst_t, Tv)

        self._promote_and_evict(
            promoted, cfg,
            subgoal_vals=hit_ops.get("subgoal_vals"),
            force_keep=hit_ops.get("force_keep"),
        )

    def _band_of(self, v):
        b = v.bit_length()
        if b >= max(36, self.min_t_bits - 12):
            return 3
        if b <= 10:
            return 0
        if b <= 21:
            return 1
        return 2

    def _util_score(self, r, rem, subgoal_vals, band_counts, quotas, cfg):
        if r in self.pinned:
            return 1e18
        v = self.regs[r]
        if subgoal_vals and v in subgoal_vals:
            return 1e9
        b = self._band_of(v)
        scarcity = max(-8.0, (quotas[b] - band_counts[b]) * 3.5)
        rec = (self.val_step.get(v, 0) / max(1, len(self.prog))) * cfg["rec_w"]
        if b == 3:
            best_gain = 0.0
            for t in rem:
                d = abs(t - v)
                if 0 < d < (t >> 1):
                    g = float(t.bit_length() - d.bit_length())
                    if g > best_gain:
                        best_gain = g
            if best_gain <= 0.0:
                return -100.0 + rec
            return best_gain * 5.0 + scarcity + rec
        if v == 1 or v == 2:
            return 85.0
        score = scarcity + rec
        if b == 0:
            score += max(0.0, 12.0 - math.log2(v + 1)) * 1.4
            if (v & (v - 1)) == 0:
                score += 6.0
        elif b == 1:
            score += 7.0
        else:
            score += 4.5
        return score

    def _promote_and_evict(self, cand_map, cfg, subgoal_vals=None, force_keep=None):
        if not cand_map:
            return
        rem = self.rem_targets()
        if not rem:
            return
        quotas = cfg["quotas"]
        force_keep = force_keep or set()
        for v, r in list(cand_map.items()):
            if r in self.live_set or self.regs[r] != v:
                continue
            if v in {self.regs[lr] for lr in self.live_set}:
                continue
            b_new = self._band_of(v)
            high_regs = [lr for lr in self.live_set if self._band_of(self.regs[lr]) == 3]
            if b_new == 3 and len(high_regs) >= cfg["max_high"]:
                # Strict cap on band 3: only replace worst non-pinned band-3 reg
                ev_high = [lr for lr in high_regs if lr not in self.pinned]
                if not ev_high:
                    continue
                bc = [0, 0, 0, 0]
                for lr in self.live_set:
                    bc[self._band_of(self.regs[lr])] += 1
                worst_h = min(ev_high, key=lambda lr: self._util_score(lr, rem, subgoal_vals, bc, quotas, cfg))
                ws = self._util_score(worst_h, rem, subgoal_vals, bc, quotas, cfg)
                self.live_set.add(r)
                cs = self._util_score(r, rem, subgoal_vals, bc, quotas, cfg)
                self.live_set.remove(r)
                if cs > ws + 0.5 or v in force_keep:
                    self.live_set.remove(worst_h)
                    self.live_set.add(r)
                continue

            if len(self.live_set) < self.m_live:
                self.live_set.add(r)
                continue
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


def bootstrap_skeleton(m: LiveMachine, max_skeleton_ops=13):
    """Build compact binary/small-factor skeleton {1,2,4,8,16,32,64,256,4096,65536,3,15,9,...}."""
    vset = {m.regs[r] for r in m.live_set}
    if 1 not in vset:
        sr = m.starts[0]
        r0 = next(r for r in m.pinned if m.regs[r] == sr)
        dst = m.scratch_pool()[0]
        v = m.emit("/", r0, r0, dst)
        m.live_set.add(dst)
        vset.add(v)
        if not m.rem_targets():
            return
    priority = [2, 4, 16, 64, 4096, 65536, 3, 15, 8, 9, 32, 256, 5, 6, 7, 12]
    pri_set = set(priority)
    start_prog = len(m.prog)
    while len(m.prog) - start_prog < max_skeleton_ops and len(m.live_set) < m.m_live - 4:
        live_list = sorted(m.live_set)
        t_set = set(m.rem_targets())
        best = None
        best_sc = -1e9
        for i, ri in enumerate(live_list):
            vi = m.regs[ri]
            for rj in live_list[:i + 1]:
                vj = m.regs[rj]
                cands = [("+", ri, rj), ("*", ri, rj)]
                if vi != vj:
                    cands.append(("-", ri if vi > vj else rj, rj if vi > vj else ri))
                for op, x, y in cands:
                    v = apply_host(op, m.regs[x], m.regs[y], m.L)
                    if not v or v in vset or v > 131072:
                        continue
                    sc = 0.0
                    if v in t_set:
                        sc += 1000.0
                    elif v in pri_set:
                        sc += 80.0 - priority.index(v) * 2.5
                    elif v <= 4096 and (v & (v - 1)) == 0:
                        sc += 20.0
                    elif v <= 64:
                        sc += 10.0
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


def warmup_shared_hubs(eng: GPUEngine, m: LiveMachine, cfg, rng):
    """Fill live_set up to cfg['init_fill'] using target-scored 10..28b shared hubs from GPU R1/R2."""
    target_fill = min(cfg["init_fill"], m.m_live)
    while len(m.live_set) < target_fill and m.rem_targets():
        live_map = m.live_val_to_reg()
        pool_vals = list(live_map.keys())
        rem = m.rem_targets()
        eng.build_tables(pool_vals, m.L)
        hubs = eng.score_shared_hubs(rem, lo_b=10, hi_b=28)
        picked = None
        # Filter too-close hubs & sample top-3 for seed > 0
        cands = []
        for h, sc, hits, cost in hubs:
            if h in live_map:
                continue
            too_close = any(abs(h - lv) <= max(4, lv // 128) for lv in pool_vals if lv >= 512)
            if not too_close:
                cands.append((h, sc, hits, cost))
        if not cands and hubs:
            cands = [x for x in hubs if x[0] not in live_map]
        if cands:
            idx = 0 if cfg["seed"] == 0 else rng.randrange(min(3, len(cands)))
            picked = cands[idx][0]
        else:
            # Spread fallback from R1 in 10..26b
            r1_vals = [int(x) for x in eng.r1_slice.get() if (1 << 10) <= int(x) <= (1 << 26) and int(x) not in live_map]
            if not r1_vals:
                r1_vals = [int(x) for x in eng.r1_slice.get() if int(x) <= (1 << 28) and int(x) not in live_map]
            if not r1_vals:
                break
            if len(r1_vals) > 200:
                r1_vals = rng.sample(r1_vals, 200)
            mid_pool = [v for v in pool_vals if v >= 512] or pool_vals
            picked = max(r1_vals, key=lambda h: min(abs(math.log2(h) - math.log2(v)) for v in mid_pool))
        chain = eng.chain_of(picked)
        m.emit_hit({"type": "val", "chain": chain, "target": picked, "force_keep": {picked}}, {picked}, cfg)


def reconstruct_abc(eng: GPUEngine, hit):
    g = hit["goal_obj"]
    G = g["G"]
    mode = hit["mode"]
    A = hit["A"]
    res = {"type": "abc", "mode": mode, "A": A, "chainA": eng.chain_of(A), "goal_wrap": None}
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

    gk = g["kind"]
    if gk == 1:
        res["goal_wrap"] = {"kind": 1, "base_reg": g["base_reg"], "sign": g["sign"]}
    elif gk == 2:
        res["goal_wrap"] = {"kind": 2, "reg_m": g["reg_m"]}
    elif gk == 3:
        res["goal_wrap"] = {"kind": 3, "reg_m": g["reg_m"], "reg_r": g["reg_r"], "sign": g["sign"]}
    elif gk == 4:
        res["goal_wrap"] = {"kind": 4, "reg_m": g["reg_m"], "r_chain": eng.chain_of(g["r_val"]), "r_val": g["r_val"], "sign": g["sign"]}
    return res


def build_goals(eng: GPUEngine, active_t, rem_count, live_map, cfg):
    goals = []
    cur_delta_bits = []
    pool_m = [(v, r) for v, r in live_map.items() if v >= 2]
    # Collect quotient-remainder pairs to batch-lookup in GPU
    qr_cands = []
    for ti, t in enumerate(active_t):
        goals.append({"G": t, "ti": ti, "base_c": 0, "kind": 0})
        # Kind 1: additive anchors |t - X|
        deltas = []
        for lv, lr in live_map.items():
            d = abs(t - lv)
            if 0 < d < (t >> 1):
                deltas.append((d, lr, 1 if t > lv else -1))
        deltas.sort(key=lambda x: x[0])
        for d, lr, sgn in deltas[:cfg["k_anchor"]]:
            goals.append({"G": d, "ti": ti, "base_c": 1, "kind": 1, "base_reg": lr, "sign": sgn})
        if ti < rem_count:
            cur_delta_bits.append(deltas[0][0].bit_length() if deltas else t.bit_length())

        # Kind 2: exact divisors T = m * G
        for mv, mr in pool_m:
            if t > mv and t % mv == 0:
                goals.append({"G": t // mv, "ti": ti, "base_c": 1, "kind": 2, "reg_m": mr})
            elif mv >= 16 and t > 2 * mv:
                q = t // mv
                r = t - q * mv
                if q >= 2:
                    qr_cands.append((ti, mv, mr, q, r, +1))
                q1 = q + 1
                if (mv * q1) <= cfg["L"]:
                    r2 = mv - r
                    if r2 > 0:
                        qr_cands.append((ti, mv, mr, q1, r2, -1))

    if qr_cands:
        rc = eng.lookup_costs([x[4] for x in qr_cands])
        r1_per_t = {}
        for (ti, mv, mr, q, r, sgn), c in zip(qr_cands, rc):
            if c == 0:
                goals.append({"G": q, "ti": ti, "base_c": 2, "kind": 3, "reg_m": mr, "reg_r": live_map[r], "sign": sgn})
            elif c == 1:
                lst = r1_per_t.setdefault(ti, [])
                lst.append((q.bit_length(), q, mv, mr, r, sgn))
        for ti, lst in r1_per_t.items():
            lst.sort()
            for _, q, mv, mr, r, sgn in lst[:2]:
                goals.append({"G": q, "ti": ti, "base_c": 3, "kind": 4, "reg_m": mr, "r_val": r, "sign": sgn})

    return goals, cur_delta_bits


def solve_puzzle(eng: GPUEngine, puzzle, cfg, trace=False):
    rng = random.Random(1000 + cfg["seed"])
    starts = puzzle["starts"]
    targets = puzzle["targets"]
    L = puzzle["limit"]
    n_regs = puzzle["regs"]
    cfg_run = dict(cfg)
    cfg_run["L"] = L

    m = LiveMachine(starts, targets, L, n_regs=n_regs, m_live=cfg["m_live"])
    bootstrap_skeleton(m, max_skeleton_ops=cfg["skel_ops"])
    warmup_shared_hubs(eng, m, cfg_run, rng)

    init_len = len(m.prog)
    hit_hist = {}
    kind_hist = {}
    fallbacks = 0
    subgoals = []
    seen_fb_vals = set()

    for it in range(320):
        rem = m.rem_targets()
        if not rem:
            break
        if len(m.prog) >= 1100:
            return None, {"reason": "len_abort"}

        live_map = m.live_val_to_reg()
        pool_vals = list(live_map.keys())
        eng.build_tables(pool_vals, L)
        sg_set = set(subgoals)

        active_t = rem + [sg for sg in subgoals if sg not in live_map]
        goals, cur_delta_bits = build_goals(eng, active_t, len(rem), live_map, cfg_run)

        # Fast path: check ALL goals (kind 0..4!) in R0/R1/R2 via lookup3
        gc = eng.lookup_costs([g["G"] for g in goals])
        best_fast = None
        for g, c in zip(goals, gc):
            if c >= 0:
                tc = int(c) + g["base_c"]
                if tc <= 4 and (best_fast is None or tc < best_fast[0]):
                    best_fast = (tc, g, int(c))
        if best_fast is not None:
            tc, g, cG = best_fast
            t_val = active_t[g["ti"]]
            hit_hist[tc] = hit_hist.get(tc, 0) + 1
            kind_hist[g["kind"]] = kind_hist.get(g["kind"], 0) + 1
            if tc == 0:
                m.solved.add(t_val)
            else:
                chainG = eng.chain_of(g["G"]) if cG > 0 else []
                gw = None
                if g["kind"] == 1:
                    gw = {"kind": 1, "base_reg": g["base_reg"], "sign": g["sign"]}
                elif g["kind"] == 2:
                    gw = {"kind": 2, "reg_m": g["reg_m"]}
                elif g["kind"] == 3:
                    gw = {"kind": 3, "reg_m": g["reg_m"], "reg_r": g["reg_r"], "sign": g["sign"]}
                elif g["kind"] == 4:
                    gw = {"kind": 4, "reg_m": g["reg_m"], "r_chain": eng.chain_of(g["r_val"]), "r_val": g["r_val"], "sign": g["sign"]}
                m.emit_hit({"type": "val", "chain": chainG, "target": g["G"], "goal_wrap": gw, "subgoal_vals": sg_set}, {t_val, g["G"]}, cfg_run)
            if t_val in subgoals and t_val in m.live_val_to_reg():
                subgoals.remove(t_val)
            continue

        # Cap goals sent to GPU search_abc at <= 180 (prioritizing lowest base_c & smallest G)
        goals_s = sorted(goals, key=lambda g: (g["base_c"] * 12 + g["G"].bit_length(), g["kind"]))[:180]
        hit = eng.search_best_hit(goals_s, len(active_t), max_cost=cfg["max_hit_cost"], run_tier2=True, rng=rng, seed=cfg["seed"])

        if hit is not None:
            c = hit["cost"]
            g = hit["goal_obj"]
            hit_hist[c] = hit_hist.get(c, 0) + 1
            kind_hist[g["kind"]] = kind_hist.get(g["kind"], 0) + 1
            t_val = active_t[g["ti"]]
            dec = reconstruct_abc(eng, hit)
            dec["subgoal_vals"] = sg_set
            keeps = {t_val, dec["A"]}
            if "B" in dec:
                keeps.add(dec["B"])
            if "B" in dec and dec["mode"] in (5, 6):
                keeps.add(dec["A"] * dec["B"])
            m.emit_hit(dec, keeps, cfg_run)
            if t_val in subgoals and (t_val in m.live_val_to_reg() or t_val in live_map):
                subgoals.remove(t_val)
            continue

        # Fallback: best anchor product or Horner quotient subgoal
        fallbacks += 1
        anc = eng.search_best_anchor(rem[:24], cur_delta_bits[:24])
        if anc is not None:
            A = anc["A"]
            cand_v = A if anc["kind"] == 0 else A * anc["B"]
            if cand_v not in seen_fb_vals and cand_v not in live_map:
                seen_fb_vals.add(cand_v)
                if anc["kind"] == 0:
                    m.emit_hit({"type": "val", "chain": eng.chain_of(A), "target": A, "goal_wrap": None, "subgoal_vals": sg_set, "force_keep": {A}}, {A}, cfg_run)
                else:
                    B = anc["B"]
                    P = A * B
                    m.emit_hit({"type": "prod", "A": A, "chainA": eng.chain_of(A), "B": B, "chainB": eng.chain_of(B), "goal_wrap": None, "subgoal_vals": sg_set, "force_keep": {P}}, {A, B, P}, cfg_run)
                continue

        t_min = min(rem)
        mids = [v for v in pool_vals if (1 << 12) <= v <= (1 << 26) and t_min > 4 * v]
        pick_a = mids[-1] if mids else max(v for v in pool_vals if v >= 2 and v * 2 < t_min)
        q_sub = t_min // pick_a
        if q_sub > 1 and q_sub not in subgoals and len(subgoals) < 3:
            subgoals.append(q_sub)
        else:
            return None, {"reason": "stall", "rem": len(rem), "fallbacks": fallbacks}

    if m.rem_targets():
        return None, {"reason": "max_iters", "rem": len(m.rem_targets()), "fallbacks": fallbacks}

    prog_dce, dce_saved = post_dce_program(starts, targets, L, n_regs, m.prog)
    ok, info = validate_program_local(starts, targets, L, n_regs, prog_dce)
    if not ok:
        return None, {"reason": f"invalid:{info}"}
    return prog_dce, {
        "len": len(prog_dce),
        "raw_len": len(m.prog),
        "dce_saved": dce_saved,
        "init_len": init_len,
        "hit_hist": hit_hist,
        "kind_hist": kind_hist,
        "fallbacks": fallbacks,
        "nr1": eng.nr1,
        "nr2": eng.nr2,
    }


CONFIGS = [
    {"name": "c0_f34_h4_s0", "m_live": 44, "skel_ops": 13, "init_fill": 34, "max_high": 4, "k_anchor": 2, "max_hit_cost": 9, "quotas": [8, 19, 13, 4], "rec_w": 3.0, "seed": 0},
    {"name": "c1_f38_h4_s0", "m_live": 44, "skel_ops": 13, "init_fill": 38, "max_high": 4, "k_anchor": 2, "max_hit_cost": 9, "quotas": [8, 20, 12, 4], "rec_w": 3.5, "seed": 0},
    {"name": "c2_f36_h5_s1", "m_live": 43, "skel_ops": 12, "init_fill": 36, "max_high": 5, "k_anchor": 3, "max_hit_cost": 9, "quotas": [8, 18, 12, 5], "rec_w": 3.0, "seed": 1},
    {"name": "c3_f40_h4_s2", "m_live": 44, "skel_ops": 14, "init_fill": 40, "max_high": 4, "k_anchor": 2, "max_hit_cost": 9, "quotas": [8, 20, 12, 4], "rec_w": 4.0, "seed": 2},
    {"name": "c4_f36_h4_s3", "m_live": 44, "skel_ops": 13, "init_fill": 36, "max_high": 4, "k_anchor": 3, "max_hit_cost": 9, "quotas": [8, 19, 13, 4], "rec_w": 3.0, "seed": 3},
    {"name": "c5_f32_h5_s4", "m_live": 43, "skel_ops": 11, "init_fill": 32, "max_high": 5, "k_anchor": 2, "max_hit_cost": 9, "quotas": [8, 18, 12, 5], "rec_w": 2.5, "seed": 4},
    {"name": "c6_f38_h5_s5", "m_live": 44, "skel_ops": 13, "init_fill": 38, "max_high": 5, "k_anchor": 2, "max_hit_cost": 9, "quotas": [8, 19, 12, 5], "rec_w": 3.5, "seed": 5},
    {"name": "c7_f36_h4_s6", "m_live": 43, "skel_ops": 12, "init_fill": 36, "max_high": 4, "k_anchor": 3, "max_hit_cost": 9, "quotas": [8, 19, 12, 4], "rec_w": 3.0, "seed": 6},
]


def run_all(puzzles):
    eng = GPUEngine()
    results = []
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
        if idx == 1 and min(sanity_ratios) > 1.25:
            print(f"SANITY GATE TRIGGERED: min ratio {min(sanity_ratios):.3f} > 1.25 on first 2 puzzles. Aborting sweep early!", flush=True)
            break

    payload = base64.b64encode(zlib.compress(json.dumps(results, separators=(",", ":")).encode("utf-8"), 9)).decode("ascii")
    print(f"M29_RESULTS_B64:{payload}", flush=True)
    return results
