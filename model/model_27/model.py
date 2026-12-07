import base64
import json
import math
import random
import time
import zlib
from collections import deque
from pathlib import Path

import cupy as cp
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
    if (ht_find(pk, pmask, v) >= 0) return 0;
    if (ht_find(r1k, r1mask, v) >= 0) return 1;
    if (ht_find(r2k, r2mask, v) >= 0) return 2;
    return 99;
}
extern "C" __global__ void score_mults(const u64* __restrict__ mcands, const int* __restrict__ mcosts, int nm,
                                       const u64* __restrict__ goals, int ng, u64 L,
                                       const u64* __restrict__ pk, u64 pmask,
                                       const u64* __restrict__ r1k, u64 r1mask,
                                       const u64* __restrict__ r2k, u64 r2mask,
                                       float r0_pen, float r1_pen, float r2_pen, float fin_bonus,
                                       float* out_scores, int* out_hits) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nm) return;
    u64 m = mcands[i];
    if (m < 2ULL) { out_scores[i] = -1e9f; out_hits[i] = 0; return; }
    int b_m = 64 - __clzll(m);
    float total = -(float)mcosts[i] * 1.15f;
    int hits = 0;
    for (int j = 0; j < ng; j++) {
        u64 g = goals[j];
        if (g <= m * 2ULL) continue;
        u64 q = g / m;
        u64 r = g - q * m;
        int best_cr = 99;
        u64 best_q = q;
        float best_g = 0.0f;
        if (r == 0ULL) {
            best_cr = 0;
            best_q = q;
            int cq = cost3(q, pk, pmask, r1k, r1mask, r2k, r2mask);
            best_g = (float)b_m * 1.35f + 12.0f;
            if (cq == 0) best_g += fin_bonus;
            else if (cq == 1) best_g += fin_bonus * 0.85f;
            else if (cq == 2) best_g += fin_bonus * 0.70f;
        } else {
            int cr1 = cost3(r, pk, pmask, r1k, r1mask, r2k, r2mask);
            if (cr1 <= 2) {
                int cq1 = cost3(q, pk, pmask, r1k, r1mask, r2k, r2mask);
                float pen = (cr1 == 0 ? r0_pen : (cr1 == 1 ? r1_pen : r2_pen));
                float sc = (float)b_m - pen;
                if (cq1 == 0) sc += fin_bonus;
                else if (cq1 == 1) sc += fin_bonus * 0.85f;
                else if (cq1 == 2) sc += fin_bonus * 0.70f;
                if (sc > best_g) { best_g = sc; best_cr = cr1; best_q = q; }
            }
            u64 r2 = m - r;
            if (g <= L - r2) {
                u64 q2 = q + 1ULL;
                int cr2 = cost3(r2, pk, pmask, r1k, r1mask, r2k, r2mask);
                if (cr2 <= 2) {
                    int cq2 = cost3(q2, pk, pmask, r1k, r1mask, r2k, r2mask);
                    float pen = (cr2 == 0 ? r0_pen : (cr2 == 1 ? r1_pen : r2_pen));
                    float sc = (float)b_m - pen;
                    if (cq2 == 0) sc += fin_bonus;
                    else if (cq2 == 1) sc += fin_bonus * 0.85f;
                    else if (cq2 == 2) sc += fin_bonus * 0.70f;
                    if (sc > best_g) { best_g = sc; best_cr = cr2; best_q = q2; }
                }
            }
        }
        if (best_cr <= 2 && best_g > 2.5f) {
            total += best_g;
            hits++;
        }
    }
    if (hits > 1) total += (float)(hits - 1) * 4.5f;
    out_scores[i] = hits > 0 ? total : -1e9f;
    out_hits[i] = hits;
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


def validate_program(starts, targets, value_limit, num_registers, prog):
    if prog is None or len(prog) > 4096: return False, "too long"
    regs = [None] * num_registers
    for i, v in enumerate(starts): regs[i] = int(v)
    seen = set(starts)
    for op, s1, s2, d in prog:
        a, b = regs[s1], regs[s2]
        if a is None or b is None: return False, "uninit"
        res = apply_host(op, a, b, value_limit)
        if res == 0: return False, "bad op"
        regs[d] = res
        seen.add(res)
    if not set(targets).issubset(seen): return False, "missing"
    return True, len(prog)


# -------- Exact DCE + Multi-Trial Pressure Scheduler + Belady Remat Compiler --------
def dce_nodes(starts, targets, raw_steps):
    """raw_steps: dict val -> (op, a_val, b_val). Returns topologically ordered node list [(val, op, a_idx, b_idx)]."""
    need = set()
    st = [int(t) for t in targets if int(t) not in starts]
    start_set = set(starts)
    while st:
        v = st.pop()
        if v in need or v in start_set:
            continue
        need.add(v)
        op, a, b = raw_steps[v]
        st.append(a)
        st.append(b)
    order = []
    seen = set()
    for s in starts:
        if s not in seen:
            seen.add(s)
            order.append((s, None, -1, -1))
    vis = set(seen)

    def dfs(v):
        if v in vis:
            return
        op, a, b = raw_steps[v]
        dfs(a)
        dfs(b)
        vis.add(v)
        order.append((v, op, a, b))

    for v in sorted(need):
        dfs(v)
    idx_of = {x[0]: i for i, x in enumerate(order)}
    nodes = []
    for v, op, a, b in order:
        if op is None:
            nodes.append((v, None, -1, -1))
        else:
            nodes.append((v, op, idx_of[a], idx_of[b]))
    return nodes


def allocate_nodes(starts, nodes, regs_cnt):
    n = len(nodes); last = [-1] * n
    for k, (v, op, a, b) in enumerate(nodes):
        if op is not None: last[a] = k; last[b] = k
    regof = [-1] * n; busy = [False] * regs_cnt; prog = []
    sreg = {}
    for i, s in enumerate(starts): sreg.setdefault(s, i)
    for k, (v, op, a, b) in enumerate(nodes):
        if op is None:
            regof[k] = sreg[v]
            if last[k] >= 0: busy[regof[k]] = True
    for k, (v, op, a, b) in enumerate(nodes):
        if op is None: continue
        ra, rb = regof[a], regof[b]
        if last[a] == k: busy[ra] = False
        if last[b] == k: busy[rb] = False
        d = next((r for r in range(regs_cnt) if not busy[r]), None)
        if d is None: return None
        prog.append([op, ra, rb, d]); regof[k] = d
        if last[k] > k: busy[d] = True
    return prog


def schedule_nodes(nodes, rng, noise=0.0):
    n = len(nodes); users = [[] for _ in range(n)]; indeg = [0] * n
    for k, (v, op, a, b) in enumerate(nodes):
        if op is None: continue
        users[a].append(k)
        if b != a: users[b].append(k)
        indeg[k] = 1 if a == b else 2
    rem = [len(u) for u in users]; order = [k for k in range(n) if nodes[k][1] is None]; ready = set()
    for k in order:
        for u in users[k]:
            indeg[u] -= 1
            if indeg[u] == 0: ready.add(u)
    while ready:
        best = max(ready, key=lambda u: (
            (rem[nodes[u][2]] == 1) + (nodes[u][3] != nodes[u][2] and rem[nodes[u][3]] == 1)
            + (rng.random() - 0.5) * noise, -u))
        ready.discard(best); order.append(best)
        a, b = nodes[best][2], nodes[best][3]; rem[a] -= 1
        if b != a: rem[b] -= 1
        for u in users[best]:
            indeg[u] -= 1
            if indeg[u] == 0: ready.add(u)
    pos = {k: i for i, k in enumerate(order)}; out = []
    for k in order:
        v, op, a, b = nodes[k]
        out.append((v, op, pos[a], pos[b]) if op is not None else (v, op, -1, -1))
    return out


def peak_live(starts, nodes):
    n = len(nodes); last = [-1] * n
    for k, (v, op, a, b) in enumerate(nodes):
        if op is not None: last[a] = k; last[b] = k
    live = set()
    for k, (v, op, a, b) in enumerate(nodes):
        if op is None and last[k] >= 0: live.add(k)
    pk = len(live)
    for k, (v, op, a, b) in enumerate(nodes):
        if op is None: continue
        if last[a] == k: live.discard(a)
        if last[b] == k: live.discard(b)
        if last[k] > k: live.add(k)
        pk = max(pk, len(live) + 1)
    return pk


def belady_remat_compile(starts, targets, limit, regs_cnt, nodes, rng, debug=False):
    """Spill/remat emitter when 48 registers cannot hold peak liveness directly."""
    import bisect
    n = len(nodes)
    uses = [[] for _ in range(n)]
    for i, (_, op, a, b) in enumerate(nodes):
        if op is not None:
            uses[a].append(i)
            if b != a: uses[b].append(i)
    occ = [-1] * regs_cnt
    reg_of = [-1] * n
    # Pin ALL start nodes permanently in their input registers so any future remat can always reach starts
    for i, (v, op, _, _) in enumerate(nodes):
        if op is None:
            for k, sv in enumerate(starts):
                if sv == v and reg_of[i] < 0:
                    reg_of[i] = k; occ[k] = i
    prog = []

    def next_use(s, cur_step):
        u = uses[s]
        p = bisect.bisect_left(u, cur_step)
        return u[p] if p < len(u) else 10**9

    def pick_evict(cur_step, protected):
        for r in range(regs_cnt):
            if occ[r] < 0: return r
            if nodes[occ[r]][1] is not None and occ[r] not in protected and next_use(occ[r], cur_step) >= 10**8:
                return r
        best_r = -1; best_cost = 1e18
        for r in range(regs_cnt):
            s = occ[r]
            if s in protected or nodes[s][1] is None: continue
            nu = next_use(s, cur_step)
            easy = (reg_of[nodes[s][2]] >= 0 and reg_of[nodes[s][3]] >= 0)
            c = (1.0 if easy else 4.0) * 10000.0 - nu + (rng.random() - 0.5) * 200.0
            if c < best_cost: best_cost = c; best_r = r
        return best_r

    def ensure_loaded(x, cur_step, protected, depth=0):
        if reg_of[x] >= 0: return reg_of[x]
        if nodes[x][1] is None or depth > 24 or len(prog) > 3800:
            if debug:
                print(f"      [remat abort] x={x} is_start={nodes[x][1] is None} depth={depth} plen={len(prog)}", flush=True)
            return None
        _, op, a, b = nodes[x]
        ra = ensure_loaded(a, cur_step, protected | {b}, depth + 1)
        if ra is None: return None
        rb = ensure_loaded(b, cur_step, protected | {a}, depth + 1)
        if rb is None: return None
        ra = reg_of[a]; rb = reg_of[b]
        if ra < 0 or rb < 0:
            if debug: print(f"      [remat lost] a={a} ra={ra} b={b} rb={rb}", flush=True)
            return None
        d = pick_evict(cur_step, protected | {a, b})
        if d < 0 or occ[d] == a or occ[d] == b:
            if debug: print(f"      [remat no_evict] d={d} len_prot={len(protected)}", flush=True)
            return None
        if occ[d] >= 0: reg_of[occ[d]] = -1
        prog.append([op, ra, rb, d])
        occ[d] = x; reg_of[x] = d
        return d

    for i, (v, op, a, b) in enumerate(nodes):
        if op is None: continue
        ra = ensure_loaded(a, i, frozenset({b}))
        if ra is None: return None
        rb = ensure_loaded(b, i, frozenset({a}))
        if rb is None: return None
        ra = reg_of[a]; rb = reg_of[b]
        if ra < 0 or rb < 0: return None
        # Only reclaim registers of NON-start operands after their final use
        free_a = ra if (nodes[a][1] is not None and next_use(a, i + 1) >= 10**8) else -1
        free_b = rb if (nodes[b][1] is not None and next_use(b, i + 1) >= 10**8) else -1
        if free_a >= 0: d = free_a
        elif free_b >= 0: d = free_b
        else: d = pick_evict(i + 1, frozenset({a, b}))
        if d < 0:
            if debug: print(f"      [main no_evict] step={i} plen={len(prog)}", flush=True)
            return None
        if free_a >= 0 and d != free_a: reg_of[occ[free_a]] = -1; occ[free_a] = -1
        if free_b >= 0 and d != free_b and occ[free_b] >= 0: reg_of[occ[free_b]] = -1; occ[free_b] = -1
        if occ[d] >= 0: reg_of[occ[d]] = -1
        prog.append([op, ra, rb, d])
        if next_use(i, i + 1) < 10**8: occ[d] = i; reg_of[i] = d
        else: occ[d] = -1; reg_of[i] = -1
        if len(prog) > 3800:
            if debug: print(f"      [main len>3800] step={i}", flush=True)
            return None

    ok, info = validate_program(starts, targets, limit, regs_cnt, prog)
    if not ok and debug:
        print(f"      [remat validate_fail] {info}", flush=True)
    return prog if ok else None


def dfs_target_order(targets, nodes):
    """Order DAG nodes target-by-target (smallest remaining unbuilt cone first) to retire private intermediates fast."""
    n = len(nodes)
    v2i = {nodes[k][0]: k for k in range(n)}
    built = [nodes[k][1] is None for k in range(n)]
    order = [k for k in range(n) if built[k]]
    t_indices = [v2i[t] for t in targets if t in v2i and not built[v2i[t]]]

    def cone_of(root):
        st = [root]; seen = set()
        while st:
            u = st.pop()
            if built[u] or u in seen: continue
            seen.add(u)
            st.append(nodes[u][2]); st.append(nodes[u][3])
        return seen

    rem_t = list(dict.fromkeys(t_indices))
    while rem_t:
        best_t = min(rem_t, key=lambda r: len(cone_of(r)))
        rem_t.remove(best_t)
        sub = cone_of(best_t)
        def emit_dfs(u):
            if built[u]: return
            emit_dfs(nodes[u][2])
            emit_dfs(nodes[u][3])
            if not built[u]:
                built[u] = True
                order.append(u)
        if sub: emit_dfs(best_t)
    for k in range(n):
        if not built[k]:
            def emit_rest(u):
                if built[u]: return
                emit_rest(nodes[u][2]); emit_rest(nodes[u][3])
                if not built[u]: built[u] = True; order.append(u)
            emit_rest(k)
    pos = {k: i for i, k in enumerate(order)}
    return [(nodes[k][0], nodes[k][1], pos[nodes[k][2]], pos[nodes[k][3]]) if nodes[k][1] is not None else (nodes[k][0], None, -1, -1) for k in order]


def compile_and_validate(starts, targets, limit, regs_cnt, nodes, debug=False):
    rng = random.Random(42)
    t_ord = dfs_target_order(targets, nodes)
    for cand_ord in (t_ord, nodes):
        prog = allocate_nodes(starts, cand_ord, regs_cnt)
        if prog is not None:
            ok, _ = validate_program(starts, targets, limit, regs_cnt, prog)
            if ok: return prog
    best_sn = t_ord
    best_pk = peak_live(starts, t_ord)
    for tr in range(28):
        noise = 0.0 if tr == 0 else 0.3 + 2.2 * tr / 28.0
        sn = schedule_nodes(t_ord if tr % 2 == 0 else nodes, rng, noise=noise)
        pk = peak_live(starts, sn)
        if pk < best_pk: best_pk = pk; best_sn = sn
        prog = allocate_nodes(starts, sn, regs_cnt)
        if prog is not None:
            ok, _ = validate_program(starts, targets, limit, regs_cnt, prog)
            if ok: return prog
    # Fallback: Belady remat on target-ordered & scheduled topological orders
    for cand_sn in (best_sn, t_ord, nodes):
        for tr in range(4):
            rp = belady_remat_compile(starts, targets, limit, regs_cnt, cand_sn, rng, debug=(debug and tr == 0))
            if rp is not None: return rp
    if debug:
        print(f"    [compile_and_validate fail] min_peak_live={best_pk} vs regs={regs_cnt}", flush=True)
    return None


# -------- GPU Table & Joint Multiplier Engine --------
class GPUEngine:
    def __init__(self):
        self.mod = cp.RawModule(code=CUDA_SRC, options=("-std=c++14",))
        self.k = {n: self.mod.get_function(n) for n in [
            "build_pool", "build_r1", "build_r2", "compact_keys", "collect_band",
            "lookup3", "lookup1", "score_mults"
        ]}

    def _go(self, name, n, args, block=256):
        n = int(n)
        if n <= 0: return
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
        self._go("build_r1", m * m, (self.pool, np.int32(m), self.Lu, self.pk, self.pmask, self.r1k, self.r1mask, self.r1pay, self.r1list, cnt, np.uint32(r1cap)))
        self.nr1 = int(min(int(cnt.get()[0]), r1cap))

        c2 = _pow2(int(1.6 * self.nr1 * (m + 1) * 5) + 64, cap=1 << 24)
        self.r2mask = np.uint64(c2 - 1)
        self.r2k = cp.zeros(c2, dtype=cp.uint64)
        self.r2pay = cp.zeros(c2, dtype=cp.uint64)
        self._go("build_r2", self.nr1 * (m + 1), (self.r1list, np.int32(self.nr1), self.pool, np.int32(m), self.Lu, self.pk, self.pmask, self.r1k, self.r1mask, self.r2k, self.r2mask, self.r2pay))
        r2cap = int(c2 * 0.8) + 64
        self.r2list = cp.zeros(r2cap, dtype=cp.uint64)
        cnt2 = cp.zeros(1, dtype=cp.uint32)
        self._go("compact_keys", c2, (self.r2k, np.uint64(c2), self.r2list, cnt2, np.uint32(r2cap)))
        self.nr2 = int(min(int(cnt2.get()[0]), r2cap))
        cp.cuda.Stream.null.synchronize()

    def lookup_costs(self, vals):
        if not vals: return np.empty(0, dtype=np.int32)
        q = cp.asarray(np.array(vals, dtype=np.uint64))
        out = cp.zeros(len(vals), dtype=np.int32)
        self._go("lookup3", len(vals), (q, np.int32(len(vals)), self.pk, self.pmask, self.r1k, self.r1mask, self.r2k, self.r2mask, out))
        return out.get()

    def _slot1(self, v, keys, mask):
        q = cp.asarray(np.array([v], dtype=np.uint64))
        out = cp.zeros(1, dtype=np.int64)
        self._go("lookup1", 1, (q, np.int32(1), keys, mask, out))
        return int(out.get()[0])

    def chain_of(self, v, steps_list):
        if self._slot1(v, self.pk, self.pmask) >= 0:
            return
        s1 = self._slot1(v, self.r1k, self.r1mask)
        if s1 >= 0:
            pay = int(self.r1pay[s1].get())
            i, j, op = pay & 0xFFFF, (pay >> 16) & 0xFFFF, (pay >> 32) & 7
            steps_list.append((v, OPS[op], self.pool_h[i], self.pool_h[j]))
            return
        s2 = self._slot1(v, self.r2k, self.r2mask)
        if s2 >= 0:
            pay = int(self.r2pay[s2].get())
            xi, pj, code = pay & 0xFFFFFF, (pay >> 24) & 0xFFFF, (pay >> 40) & 7
            x = int(self.r1list[xi].get())
            self.chain_of(x, steps_list)
            p = x if pj == 65535 else self.pool_h[pj]
            op, a, b = [("+", x, p), ("*", x, p), ("-", x, p), ("-", p, x), ("/", x, p), ("/", p, x)][code]
            steps_list.append((v, op, a, b))
            return
        raise RuntimeError(f"Value {v} missing from GPU tables")

    def score_candidates(self, goals, lo_bits, hi_bits, r0_pen, r1_pen, r2_pen, fin_bonus):
        if not goals: return [], [], []
        lo_v = np.uint64(max(2, 1 << lo_bits))
        hi_v = np.uint64(min(self.L, (1 << hi_bits) - 1))

        # Collect V + R1 + up to 80,000 band-filtered R2
        r1_all = self.r1list[:self.nr1].get() if self.nr1 > 0 else np.empty(0, dtype=np.uint64)
        r1_filt = r1_all[(r1_all >= 2) & (r1_all <= hi_v)]
        v_filt = np.array([x for x in self.pool_h if 2 <= x <= int(hi_v)], dtype=np.uint64)

        max_r2_pick = 80000
        if self.nr2 > 0:
            stride = max(1, self.nr2 // (max_r2_pick * 3))
            n_scan = (self.nr2 + stride - 1) // stride
            r2_out = cp.zeros(max_r2_pick, dtype=np.uint64)
            r2_cnt = cp.zeros(1, dtype=cp.uint32)
            self._go("collect_band", n_scan, (self.r2list, np.int32(self.nr2), lo_v, hi_v, np.int32(stride), r2_out, r2_cnt, np.uint32(max_r2_pick)))
            n_r2p = int(min(int(r2_cnt.get()[0]), max_r2_pick))
            r2_filt = r2_out[:n_r2p].get()
        else:
            r2_filt = np.empty(0, dtype=np.uint64)

        mc_arr = np.concatenate([v_filt, r1_filt, r2_filt])
        cost_arr = np.concatenate([
            np.zeros(v_filt.size, dtype=np.int32),
            np.ones(r1_filt.size, dtype=np.int32),
            np.full(r2_filt.size, 2, dtype=np.int32),
        ])
        if mc_arr.size == 0:
            return [], [], []
        mc_gpu = cp.asarray(mc_arr)
        cost_gpu = cp.asarray(cost_arr)
        goals_gpu = cp.asarray(np.array(goals, dtype=np.uint64))
        scores_gpu = cp.zeros(mc_arr.size, dtype=np.float32)
        hits_gpu = cp.zeros(mc_arr.size, dtype=cp.int32)
        self._go("score_mults", int(mc_arr.size), (
            mc_gpu, cost_gpu, np.int32(mc_arr.size),
            goals_gpu, np.int32(len(goals)), self.Lu,
            self.pk, self.pmask, self.r1k, self.r1mask, self.r2k, self.r2mask,
            np.float32(r0_pen), np.float32(r1_pen), np.float32(r2_pen), np.float32(fin_bonus),
            scores_gpu, hits_gpu
        ))
        sc = scores_gpu.get()
        ht = hits_gpu.get()
        valid_idx = np.nonzero(ht > 0)[0]
        if valid_idx.size == 0:
            return [], [], []
        top_k = min(16, int(valid_idx.size))
        order = valid_idx[np.argpartition(-sc[valid_idx], top_k - 1)[:top_k]]
        order = order[np.argsort(-sc[order])]
        return [int(mc_arr[k]) for k in order], [float(sc[k]) for k in order], [int(ht[k]) for k in order]


def bootstrap_constants(starts, L, want_targets, max_ops=12):
    """Build compact initial seed constants from starts."""
    steps = {}
    vals = list(dict.fromkeys(int(x) for x in starts))
    vset = set(vals)
    # Also allow getting 1 immediately if not in starts
    if 1 not in vset and vals:
        s = vals[0]
        steps[1] = ("/", s, s)
        vset.add(1); vals.append(1)

    q = deque(vals)
    seen = set(vals)
    while len(steps) < max_ops and len(vals) < 40:
        cur_vals = list(vals)
        best_next = None
        best_score = -1e9
        for i, a in enumerate(cur_vals):
            for b in cur_vals[:i + 1]:
                for op, x, y in (("+", a, b), ("*", a, b), ("-", max(a, b), min(a, b))):
                    v = apply_host(op, x, y, L)
                    if not v or v in vset or v > 65536:
                        continue
                    sc = 0.0
                    if v in want_targets: sc += 100.0
                    if v in (2, 3, 4, 8, 16, 32, 64, 256, 4096): sc += 30.0
                    elif v <= 20: sc += 15.0
                    elif (v & (v - 1)) == 0: sc += 10.0
                    if sc > best_score:
                        best_score = sc; best_next = (v, op, x, y)
        if best_next is None or best_score <= 0:
            break
        v, op, x, y = best_next
        steps[v] = (op, x, y)
        vset.add(v); vals.append(v)
    return steps


def select_active_pool(starts, all_vals, raw_steps, use_cnt, cur_pool_cap=165):
    """Curate active pool <= cur_pool_cap values so GPU R2 builds stay <25ms."""
    if len(all_vals) <= cur_pool_cap:
        return list(all_vals)
    keep = set(starts)
    # Keep small constants <= 2^18 and recent values and high-use hubs
    scored = []
    n_all = len(all_vals)
    for idx, v in enumerate(all_vals):
        if v in keep: continue
        sc = 0.0
        if v <= (1 << 18): sc += 20.0
        if idx >= n_all - 64: sc += 15.0
        sc += use_cnt.get(v, 0) * 8.0
        scored.append((sc, v))
    scored.sort(reverse=True)
    for _, v in scored[:cur_pool_cap - len(keep)]:
        keep.add(v)
    return list(keep)


def synthesize_puzzle(gpu, pz, cfg):
    starts = [int(x) for x in pz["starts"]]
    targets = [int(t) for t in pz["targets"]]
    L = int(pz["limit"])
    regs_cnt = int(pz["regs"])
    rng = random.Random(cfg["seed"])

    raw_steps = bootstrap_constants(starts, L, set(targets), max_ops=cfg["boot_ops"])
    all_vals = list(dict.fromkeys(starts + list(raw_steps.keys())))
    vset = set(all_vals)
    use_cnt = {}

    def add_step(v, op, a, b):
        if v in vset: return
        raw_steps[v] = (op, a, b)
        vset.add(v); all_vals.append(v)
        use_cnt[a] = use_cnt.get(a, 0) + 1
        use_cnt[b] = use_cnt.get(b, 0) + 1

    def materialize_chain(steps_list):
        for v, op, a, b in steps_list:
            add_step(v, op, a, b)

    goals = set(targets) - vset
    deferred = []  # (g, qv, m, sgn, rv) where g = (qv * m) sgn rv (or qv * m if rv==0)
    it = 0
    while goals and it < 600:
        it += 1
        active = select_active_pool(starts, all_vals, raw_steps, use_cnt, cur_pool_cap=cfg["pool_cap"])
        gpu.build_tables(active, L)

        # 1. Exact absorption: any goal directly in V, R1, or R2
        g_list = sorted(goals)
        costs = gpu.lookup_costs(g_list)
        for g, c in zip(g_list, costs):
            if 0 <= c <= 2:
                st = []
                gpu.chain_of(g, st)
                materialize_chain(st)
                goals.discard(g)
        goals -= vset
        if not goals: break

        g_list = sorted(goals)
        # 2. Choose adaptive multiplier bit band based on remaining goals
        max_b = max(g.bit_length() for g in g_list)
        if max_b >= 44:
            lo_b, hi_b = cfg["band_hi"]
        elif max_b >= 28:
            lo_b, hi_b = cfg["band_mid"]
        else:
            lo_b, hi_b = (4, min(14, max_b - 2)) if max_b > 7 else (1, max(2, max_b - 1))

        top_m, top_sc, top_ht = gpu.score_candidates(
            g_list, lo_b, hi_b, cfg["r0_pen"], cfg["r1_pen"], cfg["r2_pen"], cfg["fin_bonus"]
        )

        applied = False
        if top_m:
            pick_idx = 0
            if cfg["rand_k"] > 1 and len(top_m) > 1:
                pick_idx = rng.randrange(min(cfg["rand_k"], len(top_m)))
            m_star = top_m[pick_idx]
            st_m = []
            gpu.chain_of(m_star, st_m)
            materialize_chain(st_m)

            rems = []
            rmeta = []
            for g in g_list:
                if g <= m_star * 2: continue
                q, r = divmod(g, m_star)
                if r == 0:
                    rems.append(1); rmeta.append((g, q, 0, "*"))
                else:
                    rems.append(r); rmeta.append((g, q, r, "+"))
                    r2 = m_star - r
                    if g + r2 <= L:
                        rems.append(r2); rmeta.append((g, q + 1, r2, "-"))
            rc = gpu.lookup_costs(rems) if rems else []
            per_g = {}
            for (g, qv, rv, sgn), c in zip(rmeta, rc):
                cc = 0 if rv == 0 else (c if 0 <= c <= 2 else 99)
                if cc <= 2:
                    if g not in per_g or cc < per_g[g][0]:
                        per_g[g] = (cc, qv, rv, sgn)
            elig = sorted([(cc, g, qv, rv, sgn) for g, (cc, qv, rv, sgn) in per_g.items()])
            for cc, g, qv, rv, sgn in elig[:cfg["max_apply"]]:
                if rv > 0:
                    st_r = []
                    gpu.chain_of(rv, st_r)
                    materialize_chain(st_r)
                goals.discard(g)
                if qv not in vset:
                    goals.add(qv)
                deferred.append((g, qv, m_star, sgn, rv))
                applied = True
            goals -= vset

        # 3. Multi-target quotient-ladder fallback if no cr<=2 multiplier hit:
        #    Pick largest medium multiplier m in V u R1 (<= 2^18) and decompose up to 4 large goals g -> (q, r)
        if not applied:
            r1_vals = [int(x) for x in gpu.r1list[:min(gpu.nr1, 4000)].get()] if gpu.nr1 > 0 else []
            cand_m = [x for x in (active + r1_vals) if 2 <= x <= (1 << 18)]
            g_big = g_list[-1]
            cand_m = [x for x in cand_m if x * 2 <= g_big]
            if cand_m:
                # Score medium multipliers maximizing total bits saved across goals where r is smallest
                best_pair = None
                for m_cand in cand_m[:400]:
                    # Fast check across goals
                    sc = 0.0
                    hits_m = []
                    for g in g_list:
                        if g <= m_cand * 2: continue
                        q, r = divmod(g, m_cand)
                        r2 = m_cand - r if r > 0 and g + (m_cand - r) <= L else m_cand
                        use_r, use_q, sgn = (r, q, "+") if r <= r2 else (r2, q + 1, "-")
                        sc += m_cand.bit_length() - (use_r.bit_length() * 0.6 if use_r > 0 else -8.0)
                        hits_m.append((g, use_q, use_r, sgn))
                    if hits_m and (best_pair is None or sc > best_pair[0]):
                        best_pair = (sc, m_cand, hits_m)
                if best_pair is not None:
                    _, m_cand, hits_m = best_pair
                    st_m = []
                    gpu.chain_of(m_cand, st_m)
                    materialize_chain(st_m)
                    for g, qv, rv, sgn in hits_m[:max(1, min(4, len(hits_m)))]:
                        goals.discard(g)
                        if qv not in vset: goals.add(qv)
                        if rv > 0 and rv not in vset: goals.add(rv)
                        deferred.append((g, qv, m_cand, sgn, rv))
                        applied = True
            if not applied:
                g = g_list[0]
                p = max(x for x in active if x < g)
                r = g - p
                goals.discard(g)
                if r > 0 and r not in vset: goals.add(r)
                deferred.append((g, r, 0, "+", p))
            goals -= vset

    if goals:
        if cfg.get("debug"):
            print(f"    [DBG {pz['id']} {cfg['name']}] incomplete it={it} rem_goals={len(goals)} raw={len(raw_steps)}", flush=True)
        return None, None

    # Resolve deferred edges bottom-up (smallest target values first)
    for g, qv, m, sgn, rv in reversed(deferred):
        if m == 0:
            add_step(g, "+", qv, rv)
        elif rv == 0:
            add_step(g, "*", qv, m)
        else:
            prod = qv * m
            add_step(prod, "*", qv, m)
            add_step(g, sgn, prod, rv)

    nodes = dce_nodes(starts, targets, raw_steps)
    prog = compile_and_validate(starts, targets, L, regs_cnt, nodes, debug=bool(cfg.get("debug")))
    if prog is None:
        if cfg.get("debug"):
            print(f"    [DBG {pz['id']} {cfg['name']}] compile_fail it={it} nodes={len(nodes)} raw={len(raw_steps)}", flush=True)
        return None, None, 0
    dag_ops = sum(1 for _, op, _, _ in nodes if op is not None)
    return len(prog), prog, dag_ops


CONFIGS = [
    {"name": "c0_boot12_16_24", "boot_ops": 12, "pool_cap": 165, "band_hi": (15, 23), "band_mid": (10, 17), "r0_pen": 1.2, "r1_pen": 2.3, "r2_pen": 3.6, "fin_bonus": 80.0, "max_apply": 12, "rand_k": 1, "seed": 11},
    {"name": "c1_boot20_14_25", "boot_ops": 20, "pool_cap": 175, "band_hi": (14, 25), "band_mid": (10, 18), "r0_pen": 1.2, "r1_pen": 2.4, "r2_pen": 3.8, "fin_bonus": 70.0, "max_apply": 32, "rand_k": 1, "seed": 22},
    {"name": "c2_boot26_16_22", "boot_ops": 26, "pool_cap": 165, "band_hi": (16, 22), "band_mid": (11, 17), "r0_pen": 1.1, "r1_pen": 2.2, "r2_pen": 3.5, "fin_bonus": 95.0, "max_apply": 4,  "rand_k": 1, "seed": 33},
    {"name": "c3_boot32_18_26", "boot_ops": 32, "pool_cap": 170, "band_hi": (18, 26), "band_mid": (11, 18), "r0_pen": 1.3, "r1_pen": 2.5, "r2_pen": 4.0, "fin_bonus": 85.0, "max_apply": 8,  "rand_k": 1, "seed": 44},
    {"name": "c4_boot20_12_20", "boot_ops": 20, "pool_cap": 165, "band_hi": (12, 20), "band_mid": (9, 15),  "r0_pen": 1.0, "r1_pen": 2.2, "r2_pen": 3.5, "fin_bonus": 75.0, "max_apply": 16, "rand_k": 2, "seed": 55},
    {"name": "c5_boot26_rk3",   "boot_ops": 26, "pool_cap": 165, "band_hi": (15, 24), "band_mid": (10, 17), "r0_pen": 1.2, "r1_pen": 2.3, "r2_pen": 3.7, "fin_bonus": 80.0, "max_apply": 8,  "rand_k": 3, "seed": 66},
    {"name": "c6_boot32_rk3",   "boot_ops": 32, "pool_cap": 175, "band_hi": (14, 24), "band_mid": (10, 18), "r0_pen": 1.2, "r1_pen": 2.3, "r2_pen": 3.6, "fin_bonus": 90.0, "max_apply": 6,  "rand_k": 3, "seed": 77},
    {"name": "c7_boot22_rk4",   "boot_ops": 22, "pool_cap": 160, "band_hi": (15, 25), "band_mid": (10, 17), "r0_pen": 1.2, "r1_pen": 2.4, "r2_pen": 3.9, "fin_bonus": 80.0, "max_apply": 10, "rand_k": 4, "seed": 88},
]


def run_all(puzzles):
    gpu = GPUEngine()
    print(f"=== Model 27: L4 GPU Joint Multi-Target Quotient-Ladder Synthesizer ({len(puzzles)} puzzles) ===", flush=True)

    # Built-in sanity check on first 2 puzzles (4 configs)
    sanity_ids = [p["id"] for p in puzzles[:2]]
    print(f"Running built-in 2-puzzle sanity check on {sanity_ids}...", flush=True)
    for pz in puzzles[:2]:
        t0 = time.time()
        best_l = 999999; best_p = None; best_c = None; best_dag = 0
        for cfg in CONFIGS[:4]:
            dcfg = dict(cfg, debug=True)
            l, pr, dag = synthesize_puzzle(gpu, pz, dcfg)
            if l is not None and l < best_l:
                best_l, best_p, best_c, best_dag = l, pr, cfg["name"], dag
        dt = time.time() - t0
        ratio = best_l / pz["m26_len"] if best_p is not None else 999.0
        print(f"  SANITY {pz['id']} ({pz['family']}): m26={pz['m26_len']} fresh={best_l} dag={best_dag} remat=+{best_l-best_dag if best_p else 0} ({ratio:.2f}x) cfg={best_c} dt={dt:.1f}s", flush=True)
        if best_p is None or ratio > 1.80:
            print(f"  [SANITY WARN] ratio={ratio:.2f} > 1.80 on {pz['id']} - aborting full sweep so planner can adjust!", flush=True)
            if best_p is not None:
                print(f"FRESH_JSON:{json.dumps({'id': pz['id'], 'family': pz['family'], 'm26_len': pz['m26_len'], 'fresh_len': best_l, 'dag_ops': best_dag, 'cfg': best_c, 'program': best_p}, separators=(',', ':'))}", flush=True)
            return

    print("Sanity passed! Running full 8-config sweep across all 16 puzzles...", flush=True)
    tot_m26 = 0; tot_fresh = 0
    for idx, pz in enumerate(puzzles):
        t0 = time.time()
        best_l = 999999; best_p = None; best_c = None; best_dag = 0
        for cfg in CONFIGS:
            l, pr, dag = synthesize_puzzle(gpu, pz, cfg)
            if l is not None and l < best_l:
                best_l, best_p, best_c, best_dag = l, pr, cfg["name"], dag
        dt = time.time() - t0
        tot_bits = sum(int(t).bit_length() for t in set(pz["targets"]) - set(pz["starts"]))
        bpi = tot_bits / max(1, best_l)
        tot_m26 += pz["m26_len"]
        if best_p is not None:
            tot_fresh += best_l
            print(f"  [{idx+1:2d}/16] {pz['id']} ({pz['family']:11s}): m26={pz['m26_len']:3d} fresh={best_l:3d} dag={best_dag:3d} remat=+{best_l-best_dag:<3d} (diff={best_l-pz['m26_len']:+4d}, {best_l/pz['m26_len']:.2f}x) bpi={bpi:4.2f} cfg={best_c} dt={dt:.1f}s", flush=True)
            print(f"FRESH_JSON:{json.dumps({'id': pz['id'], 'family': pz['family'], 'm26_len': pz['m26_len'], 'fresh_len': best_l, 'dag_ops': best_dag, 'cfg': best_c, 'program': best_p}, separators=(',', ':'))}", flush=True)
        else:
            tot_fresh += pz["m26_len"] * 2
            print(f"  [{idx+1:2d}/16] {pz['id']} FAILED dt={dt:.1f}s", flush=True)
    print(f"TOTALS across {len(puzzles)} puzzles: m26={tot_m26}, fresh={tot_fresh} (ratio={tot_fresh/max(1,tot_m26):.2f}x)", flush=True)

