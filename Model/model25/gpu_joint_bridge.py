import base64
import json
import random
import time
import zlib
from collections import Counter, defaultdict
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
__device__ __forceinline__ u64 inv1(u64 T, u64 p, u64 L, int k) {
    switch (k) {
        case 0: return T > p ? T - p : 0ULL;
        case 1: { u64 x = T + p; return (x >= T && x <= L) ? x : 0ULL; }
        case 2: return p > T ? p - T : 0ULL;
        case 3: return (p > 1ULL && T % p == 0ULL) ? T / p : 0ULL;
        case 4: { if (p <= 1ULL || __umul64hi(T, p)) return 0ULL; u64 x = T * p; return x <= L ? x : 0ULL; }
        default: return (p > T && p % T == 0ULL) ? p / T : 0ULL;
    }
}
__device__ __forceinline__ void report(int* flag, long long* w, long long a, long long b, long long c) {
    if (atomicCAS(flag, 0, 1) == 0) { w[0] = a; w[1] = b; w[2] = c; }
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
    u64 v; int L_, R_; int op;
    #pragma unroll
    for (int t = 0; t < 5; t++) {
        if (t == 0) { op = 0; L_ = i; R_ = j; v = app(0, a, b, L); }
        else if (t == 1) { op = 2; L_ = i; R_ = j; v = app(2, a, b, L); }
        else if (t == 2) { op = 1; if (a >= b) { L_ = i; R_ = j; v = app(1, a, b, L); } else { L_ = j; R_ = i; v = app(1, b, a, L); } }
        else if (t == 3) { op = 3; L_ = i; R_ = j; v = app(3, a, b, L); }
        else { op = 3; L_ = j; R_ = i; v = app(3, b, a, L); }
        if (v == 0ULL) continue;
        if (ht_find(pk, pmask, v) >= 0) continue;
        bool fr; long long s = ht_insert(r1k, r1mask, v, &fr);
        if (s >= 0 && fr) { r1pay[s] = (u64)L_ | ((u64)R_ << 16) | ((u64)op << 32); unsigned int q = atomicAdd(r1cnt, 1u); if (q < r1cap) r1list[q] = v; }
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
extern "C" __global__ void lookup(const u64* qv, int nq, const u64* keys, u64 mask, long long* out) {
    int q = blockIdx.x * blockDim.x + threadIdx.x; if (q >= nq) return; out[q] = ht_find(keys, mask, qv[q]);
}
extern "C" __global__ void pool_into(const u64* __restrict__ qv, int nq, const u64* __restrict__ pool, int m, u64 L,
                                     const u64* __restrict__ keys, u64 mask, int* flag, long long* w) {
    long long tid = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (tid >= (long long)nq * m * 6 || *flag) return;
    int k = tid % 6; long long r = tid / 6; int j = r % m; int q = r / m;
    u64 A = inv1(qv[q], pool[j], L, k); if (A == 0ULL) return;
    if (ht_find(keys, mask, A) >= 0) report(flag, w, q, j, k);
}
extern "C" __global__ void list_into(u64 T, const u64* __restrict__ lst, int nl, u64 L, const u64* __restrict__ keys, u64 mask,
                                     const u64* __restrict__ pk, u64 pmask, int* flag, long long* w) {
    long long tid = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (tid >= (long long)nl * 6 || *flag) return;
    int k = tid % 6; int t = tid / 6; u64 x = lst[t]; if (x == 0ULL) return;
    if (ht_find(pk, pmask, x) >= 0) return;
    u64 A = inv1(T, x, L, k); if (A == 0ULL || A == x) return;
    if (ht_find(keys, mask, A) >= 0 && ht_find(pk, pmask, A) < 0) report(flag, w, t, k, 0);
}
extern "C" __global__ void list_into_batch(const u64* __restrict__ qv, int nq, const u64* __restrict__ lst, int nl, u64 L,
                                           const u64* __restrict__ keys, u64 mask, const u64* __restrict__ pk, u64 pmask, int* flag, long long* w) {
    long long tid = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (tid >= (long long)nq * nl * 6 || *flag) return;
    int k = tid % 6; long long r = tid / 6; int t = r % nl; int q = r / nl;
    u64 x = lst[t]; if (x == 0ULL) return; if (ht_find(pk, pmask, x) >= 0) return;
    u64 A = inv1(qv[q], x, L, k); if (A == 0ULL || A == x) return;
    if (ht_find(keys, mask, A) >= 0 && ht_find(pk, pmask, A) < 0) report(flag, w, q, t, k);
}
extern "C" __global__ void expand_pool(const u64* __restrict__ qv, int nq, const u64* __restrict__ pool, int m, u64 L, u64* out) {
    long long tid = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (tid >= (long long)nq * m * 6) return;
    int k = tid % 6; long long r = tid / 6; int j = r % m; int q = r / m;
    out[tid] = inv1(qv[q], pool[j], L, k);
}
// Build hash table H1 from Inv2(T1) elements that exist in R1 or R2 (store idx in q2 array as payload+1)
extern "C" __global__ void insert_inv2_in_tables(const u64* __restrict__ cand, int nc,
                                                 const u64* __restrict__ r1k, u64 r1mask,
                                                 const u64* __restrict__ r2k, u64 r2mask,
                                                 u64* h1k, u64 h1mask, long long* h1idx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= nc) return;
    u64 v = cand[i]; if (v == 0ULL) return;
    if (ht_find(r1k, r1mask, v) < 0 && ht_find(r2k, r2mask, v) < 0) return;
    bool fr; long long s = ht_insert(h1k, h1mask, v, &fr);
    if (s >= 0 && fr) h1idx[s] = (long long)i;
}
// Probe cand2[0..nc2-1] against H1 hash set; report best (minimum depth score: R1=1, R2=2) via atomicMin
extern "C" __global__ void probe_bridge(const u64* __restrict__ cand2, int nc2,
                                        const u64* __restrict__ h1k, u64 h1mask, const long long* __restrict__ h1idx,
                                        const u64* __restrict__ r1k, u64 r1mask,
                                        int* flag, long long* w) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= nc2 || *flag) return;
    u64 v = cand2[i]; if (v == 0ULL) return;
    long long s = ht_find(h1k, h1mask, v);
    if (s >= 0) {
        int is_r1 = (ht_find(r1k, r1mask, v) >= 0) ? 1 : 0;
        report(flag, w, h1idx[s], (long long)i, (long long)is_r1);
    }
}
"""


def _pow2(n, cap=1 << 26):
    c = 16
    while c < n and c < cap:
        c <<= 1
    return c


def inv_host(T, p, L, k):
    if k == 0: return T - p if T > p else 0
    if k == 1: x = T + p; return x if x <= L else 0
    if k == 2: return p - T if p > T else 0
    if k == 3: return T // p if p > 1 and T % p == 0 else 0
    if k == 4: x = T * p; return x if p > 1 and x <= L else 0
    return p // T if p > T and p % T == 0 else 0


def step_for(T, x, p, k):
    if k == 0: return ("+", x, p)
    if k == 1: return ("-", x, p)
    if k == 2: return ("-", p, x)
    if k == 3: return ("*", x, p)
    if k == 4: return ("/", x, p)
    return ("/", p, x)


def apply_host(op, a, b, L):
    if op == "+": v = a + b
    elif op == "-": v = a - b
    elif op == "*": v = a * b
    else:
        if b == 0 or a % b: return 0
        v = a // b
    return v if 1 <= v <= L else 0


def validate_program(starts, targets, value_limit, num_registers, prog):
    if len(prog) > 4096: return False, "too long"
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


# -------- Node DAG & Multi-trial 48-register Compiler --------
def to_nodes(starts, targets, limit, regs_cnt, prog):
    nodes = []; idx = {}; reg = [None] * regs_cnt
    for i, s in enumerate(starts):
        if s not in idx: idx[s] = len(nodes); nodes.append((s, None, -1, -1))
        reg[i] = idx[s]
    for op, i, j, d in prog:
        a, b = reg[i], reg[j]; v = apply_host(op, nodes[a][0], nodes[b][0], limit)
        if v in idx: reg[d] = idx[v]; continue
        idx[v] = len(nodes); reg[d] = len(nodes); nodes.append((v, op, a, b))
    T = set(targets); keep = [False] * len(nodes); st = [k for k, x in enumerate(nodes) if x[0] in T]
    while st:
        k = st.pop()
        if keep[k]: continue
        keep[k] = True
        if nodes[k][1] is not None: st += [nodes[k][2], nodes[k][3]]
    remap = {}; out = []
    for k, x in enumerate(nodes):
        if x[1] is None or keep[k]:
            v, op, a, b = x
            if op is not None: a, b = remap[a], remap[b]
            remap[k] = len(out); out.append((v, op, a, b))
    return out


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


def compile_and_validate(starts, targets, limit, regs_cnt, nodes):
    rng = random.Random(42)
    prog = allocate_nodes(starts, nodes, regs_cnt)
    if prog is not None:
        ok, _ = validate_program(starts, targets, limit, regs_cnt, prog)
        if ok: return prog
    for tr in range(24):
        noise = 0.0 if tr == 0 else 0.4 + 2.0 * tr / 24.0
        sn = schedule_nodes(nodes, rng, noise=noise)
        prog = allocate_nodes(starts, sn, regs_cnt)
        if prog is not None:
            ok, _ = validate_program(starts, targets, limit, regs_cnt, prog)
            if ok: return prog
    return None


class GPUMITM:
    def __init__(self):
        self.mod = cp.RawModule(code=CUDA_SRC, options=("-std=c++14",))
        self.k = {n: self.mod.get_function(n) for n in [
            "build_pool", "build_r1", "build_r2", "compact_keys", "lookup",
            "pool_into", "list_into", "list_into_batch", "expand_pool",
            "insert_inv2_in_tables", "probe_bridge"
        ]}
        self.flag = cp.zeros(1, dtype=cp.int32)
        self.w = cp.zeros(3, dtype=cp.int64)

    def _go(self, name, n, args, block=256):
        n = int(n)
        if n <= 0: return
        self.k[name](((n + block - 1) // block,), (block,), args)

    def build(self, pool, L):
        vals = sorted(set(int(x) for x in pool))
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

        c2 = _pow2(int(1.6 * self.nr1 * (m + 1) * 5) + 64, cap=1 << 26)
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
        return self.nr1, self.nr2

    def _slots(self, vals, keys, mask):
        if not len(vals): return np.empty(0, dtype=np.int64)
        q = cp.asarray(np.array(vals, dtype=np.uint64))
        out = cp.zeros(len(vals), dtype=cp.int64)
        self._go("lookup", len(vals), (q, np.int32(len(vals)), keys, mask, out))
        return out.get()

    def where(self, v):
        if self._slots([v], self.pk, self.pmask)[0] >= 0: return 0
        if self._slots([v], self.r1k, self.r1mask)[0] >= 0: return 1
        if self._slots([v], self.r2k, self.r2mask)[0] >= 0: return 2
        return -1

    def chain_of(self, v, steps):
        w = self.where(v)
        if w == 0: return v
        if w == 1:
            s = self._slots([v], self.r1k, self.r1mask)[0]
            pay = int(self.r1pay[int(s)].get())
            i, j, op = pay & 0xFFFF, (pay >> 16) & 0xFFFF, (pay >> 32) & 7
            steps.append((v, OPS[op], self.pool_h[i], self.pool_h[j]))
            return v
        if w == 2:
            s = self._slots([v], self.r2k, self.r2mask)[0]
            pay = int(self.r2pay[int(s)].get())
            xi, pj, code = pay & 0xFFFFFF, (pay >> 24) & 0xFFFF, (pay >> 40) & 7
            x = int(self.r1list[xi].get())
            self.chain_of(x, steps)
            p = x if pj == 65535 else self.pool_h[pj]
            op, a, b = [("+", x, p), ("*", x, p), ("-", x, p), ("-", p, x), ("/", x, p), ("/", p, x)][code]
            steps.append((v, op, a, b))
            return v
        raise RuntimeError(f"value {v} not in tables")

    def _pool_into(self, qv, keys, mask):
        self.flag[...] = 0
        nq = int(qv.size)
        if nq <= 0: return None
        self._go("pool_into", nq * self.m * 6, (qv, np.int32(nq), self.pool, np.int32(self.m), self.Lu, keys, mask, self.flag, self.w))
        if int(self.flag.get()[0]): return [int(x) for x in self.w.get()]
        return None

    def _list_into(self, T, lst, nl, keys, mask):
        self.flag[...] = 0
        if nl <= 0: return None
        self._go("list_into", nl * 6, (np.uint64(T), lst, np.int32(nl), self.Lu, keys, mask, self.pk, self.pmask, self.flag, self.w))
        if int(self.flag.get()[0]): return [int(x) for x in self.w.get()]
        return None

    def _list_into_batch(self, qv, lst, nl, keys, mask, deadline=1e18):
        nq = int(qv.size)
        if nq <= 0 or nl <= 0: return None
        step = max(1, min(64, int(3e8 // max(1, nl * 6))))
        for s in range(0, nq, step):
            if time.time() > deadline: return None
            sub = qv[s:s + step]
            self.flag[...] = 0
            self._go("list_into_batch", int(sub.size) * nl * 6, (sub, np.int32(sub.size), lst, np.int32(nl), self.Lu, keys, mask, self.pk, self.pmask, self.flag, self.w))
            if int(self.flag.get()[0]):
                w = [int(x) for x in self.w.get()]
                w[0] += s
                return w
        return None

    def solve(self, T, maxc=5, deadline=1e18):
        T = int(T); L = self.L
        w = self.where(T)
        if w >= 0:
            steps = []; self.chain_of(T, steps); return len(steps), steps
        q = cp.asarray(np.array([T], dtype=cp.uint64))
        if maxc >= 3:
            r = self._pool_into(q, self.r2k, self.r2mask)
            if r:
                _, j, k = r; p = self.pool_h[j]; A = inv_host(T, p, L, k); steps = []; self.chain_of(A, steps)
                op, a, b = step_for(T, A, p, k); steps.append((T, op, a, b)); return len(steps), steps
            r = self._list_into(T, self.r1list, self.nr1, self.r1k, self.r1mask)
            if r:
                t, k, _ = r; x = int(self.r1list[t].get()); A = inv_host(T, x, L, k); steps = []
                self.chain_of(A, steps); self.chain_of(x, steps); op, a, b = step_for(T, A, x, k); steps.append((T, op, a, b)); return len(steps), steps
        cand = np.empty(0, dtype=np.uint64)
        if maxc >= 4:
            r = self._list_into(T, self.r1list, self.nr1, self.r2k, self.r2mask)
            if r:
                t, k, _ = r; x = int(self.r1list[t].get()); A = inv_host(T, x, L, k); steps = []
                self.chain_of(A, steps); self.chain_of(x, steps); op, a, b = step_for(T, A, x, k); steps.append((T, op, a, b)); return len(steps), steps
            ex = cp.zeros(self.m * 6, dtype=cp.uint64)
            self._go("expand_pool", self.m * 6, (q, np.int32(1), self.pool, np.int32(self.m), self.Lu, ex))
            exh = ex.get()
            cand = np.unique(exh[exh != 0])
            if cand.size:
                cq = cp.asarray(cand)
                r = self._pool_into(cq, self.r2k, self.r2mask)
                if r:
                    qi, j, k = r; A = int(cand[qi]); p = self.pool_h[j]; B = inv_host(A, p, L, k); steps = []
                    self.chain_of(B, steps); op, a, b = step_for(A, B, p, k); steps.append((A, op, a, b))
                    idx = int(np.nonzero(exh == np.uint64(A))[0][0]); j0 = (idx // 6) % self.m; k0 = idx % 6
                    op, a, b = step_for(T, A, self.pool_h[j0], k0); steps.append((T, op, a, b)); return len(steps), steps
                r = self._list_into_batch(cq, self.r1list, self.nr1, self.r1k, self.r1mask, deadline=deadline)
                if r:
                    qi, t, k = r; A = int(cand[qi]); x = int(self.r1list[t].get()); B = inv_host(A, x, L, k); steps = []
                    self.chain_of(B, steps); self.chain_of(x, steps); op, a, b = step_for(A, B, x, k); steps.append((A, op, a, b))
                    idx = int(np.nonzero(exh == np.uint64(A))[0][0]); j0 = (idx // 6) % self.m; k0 = idx % 6
                    op, a, b = step_for(T, A, self.pool_h[j0], k0); steps.append((T, op, a, b)); return len(steps), steps
        if maxc >= 5 and time.time() < deadline:
            r = self._list_into(T, self.r2list, self.nr2, self.r2k, self.r2mask)
            if r:
                t, k, _ = r; y = int(self.r2list[t].get()); A = inv_host(T, y, L, k); steps = []
                self.chain_of(A, steps); self.chain_of(y, steps); op, a, b = step_for(T, A, y, k); steps.append((T, op, a, b)); return len(steps), steps
            if cand.size:
                l2 = cp.zeros(int(cand.size) * self.m * 6, dtype=cp.uint64)
                self._go("expand_pool", int(cand.size) * self.m * 6, (cq, np.int32(cand.size), self.pool, np.int32(self.m), self.Lu, l2))
                l2h = l2.get(); c2 = np.unique(l2h[l2h != 0])
                if c2.size:
                    r = self._pool_into(cp.asarray(c2), self.r2k, self.r2mask)
                    if r:
                        qi, j, k = r; B = int(c2[qi]); p = self.pool_h[j]; C = inv_host(B, p, L, k); steps = []
                        self.chain_of(C, steps); op, a, b = step_for(B, C, p, k); steps.append((B, op, a, b))
                        idx = int(np.nonzero(l2h == np.uint64(B))[0][0]); kk = idx % 6; jj = (idx // 6) % self.m; A = int(cand[idx // (6 * self.m)])
                        op, a, b = step_for(A, B, self.pool_h[jj], kk); steps.append((A, op, a, b))
                        idx0 = int(np.nonzero(exh == np.uint64(A))[0][0]); j0 = (idx0 // 6) % self.m; k0 = idx0 % 6
                        op, a, b = step_for(T, A, self.pool_h[j0], k0); steps.append((T, op, a, b))
                        return len(steps), steps
                    # Also check c2 in R1 x R1 (depth 5 = 2+1+1+1+1? No: R1(2) op R1(2) = 5 -> +2 V' = 7; wait: cand in R1xR1 = 5 steps!)
                r = self._list_into_batch(cq, self.r1list, self.nr1, self.r2k, self.r2mask, deadline=deadline)
                if r:
                    qi, t, k = r; A = int(cand[qi]); x = int(self.r1list[t].get()); B = inv_host(A, x, L, k); steps = []
                    self.chain_of(B, steps); self.chain_of(x, steps); op, a, b = step_for(A, B, x, k); steps.append((A, op, a, b))
                    idx0 = int(np.nonzero(exh == np.uint64(A))[0][0]); j0 = (idx0 // 6) % self.m; k0 = idx0 % 6
                    op, a, b = step_for(T, A, self.pool_h[j0], k0); steps.append((T, op, a, b)); return len(steps), steps
        return None, None


def verify_chain(pool, T, steps, L):
    have = set(int(x) for x in pool)
    for v, op, a, b in steps:
        if a not in have or b not in have: return False
        if apply_host(op, a, b, L) != v: return False
        have.add(v)
    return (bool(steps) and steps[-1][0] == T) or (not steps and T in have)


def splice_and_compile(pz, kept_nodes, extra_steps):
    newn = list(kept_nodes)
    vidx = {x[0]: i for i, x in enumerate(newn)}
    for v, op, a, b in extra_steps:
        if v in vidx: continue
        if a not in vidx or b not in vidx: return None
        newn.append((v, op, vidx[a], vidx[b]))
        vidx[v] = len(newn) - 1
    if len(newn) - len(set(pz["starts"])) >= len(pz["prog"]):
        return None
    prog = compile_and_validate(pz["starts"], pz["targets"], pz["limit"], pz["regs"], newn)
    if prog is not None and len(prog) < len(pz["prog"]):
        return prog
    return None


def run_all(exp1_puzzles, exp2_puzzles):
    solver = GPUMITM()
    wins = {}

    def record_win(pz, new_prog, tag):
        pid = pz["id"]
        if pid not in wins or len(new_prog) < wins[pid]["new_len"]:
            wins[pid] = {"id": pid, "old_len": len(pz["prog"]), "new_len": len(new_prog), "tag": tag, "program": new_prog}
            print(f"WIN_JSON:{json.dumps(wins[pid], separators=(',', ':'))}", flush=True)

    print("=== EXPERIMENT 1: Full Depth-6 Exact Cone Search (12 hardest priv>=7 targets) ===", flush=True)
    targets_tested = 0
    exp1_hits = 0
    for pz in exp1_puzzles:
        pid = pz["id"]; L = pz["limit"]; starts = pz["starts"]; targets = pz["targets"]
        nodes = to_nodes(starts, targets, L, pz["regs"], pz["prog"])
        vi = {x[0]: k for k, x in enumerate(nodes)}
        tn = sorted({vi[t] for t in targets if t in vi and nodes[vi[t]][1] is not None})
        cs = []
        for t in tn:
            seen = set(); st = [t]
            while st:
                k = st.pop()
                if k in seen or nodes[k][1] is None: continue
                seen.add(k); st += [nodes[k][2], nodes[k][3]]
            cs.append(seen)
        use = Counter(k for c in cs for k in c)
        for ti, tnode in enumerate(tn):
            pv = {k for k in cs[ti] if use[k] == 1}
            if len(pv) < 7 or tn[ti] not in pv: continue
            if len(pv) < max(7, pz.get("min_priv", 7)): continue
            targets_tested += 1
            if targets_tested > 12: break
            T = nodes[tnode][0]
            kept_idx = [k for k in range(len(nodes)) if k not in pv]
            kmap = {k: i for i, k in enumerate(kept_idx)}
            kept_nodes = [(nodes[k][0], nodes[k][1], kmap[nodes[k][2]], kmap[nodes[k][3]]) if nodes[k][1] is not None else (nodes[k][0], None, -1, -1) for k in kept_idx]
            pool = [x[0] for x in kept_nodes]
            tb = time.time()
            nr1, nr2 = solver.build(pool, L)
            build_ms = (time.time() - tb) * 1000
            deadline = time.time() + 24.0
            ts = time.time()

            c_priv = len(pv)
            c, steps = solver.solve(T, maxc=min(5, c_priv - 1), deadline=deadline)
            hit_steps = None
            hit_tag = None
            if c is not None and c < c_priv and verify_chain(pool, T, steps, L):
                hit_steps = steps; hit_tag = f"d{c}"

            # Full Depth-6: ALL inv1(T, V') checked against R1 op R2 (cost 5) and R2 op R2 (cost 6)!
            if hit_steps is None and time.time() < deadline:
                q = cp.asarray(np.array([T], dtype=cp.uint64))
                ex = cp.zeros(solver.m * 6, dtype=cp.uint64)
                solver._go("expand_pool", solver.m * 6, (q, np.int32(1), solver.pool, np.int32(solver.m), solver.Lu, ex))
                exh = ex.get()
                cand = np.unique(exh[exh != 0])
                cq = cp.asarray(cand) if cand.size else cp.empty(0, dtype=cp.uint64)
                if cand.size:
                    # Check A in R1 x R2 (cost 5 = R1+R2+1+1? No: A = x_r1 op y_r2 costs 2+1+1 = 4 -> T costs 5!)
                    r5 = solver._list_into_batch(cq, solver.r1list, solver.nr1, solver.r2k, solver.r2mask, deadline=deadline)
                    if r5:
                        qi, t_ix, k5 = r5
                        A = int(cand[qi]); x = int(solver.r1list[t_ix].get()); B = inv_host(A, x, L, k5)
                        st6 = []
                        solver.chain_of(B, st6); solver.chain_of(x, st6)
                        op, a, b = step_for(A, B, x, k5); st6.append((A, op, a, b))
                        idx0 = int(np.nonzero(exh == np.uint64(A))[0][0]); j0 = (idx0 // 6) % solver.m; k0 = idx0 % 6
                        op, a, b = step_for(T, A, solver.pool_h[j0], k0); st6.append((T, op, a, b))
                        if len(st6) < c_priv and verify_chain(pool, T, st6, L):
                            hit_steps = st6; hit_tag = "d5_r1r2"
                    # Full ALL-cand R2 x R2 (cost 6: A = y_r2 op Z_r2 -> T = A op p)
                    if hit_steps is None and time.time() < deadline:
                        r6 = solver._list_into_batch(cq, solver.r2list, solver.nr2, solver.r2k, solver.r2mask, deadline=deadline)
                        if r6:
                            qi, t_ix, k6 = r6
                            A = int(cand[qi]); y = int(solver.r2list[t_ix].get()); Z = inv_host(A, y, L, k6)
                            st6 = []
                            solver.chain_of(Z, st6); solver.chain_of(y, st6)
                            op, a, b = step_for(A, Z, y, k6); st6.append((A, op, a, b))
                            idx0 = int(np.nonzero(exh == np.uint64(A))[0][0]); j0 = (idx0 // 6) % solver.m; k0 = idx0 % 6
                            op, a, b = step_for(T, A, solver.pool_h[j0], k0); st6.append((T, op, a, b))
                            if len(st6) < c_priv and verify_chain(pool, T, st6, L):
                                hit_steps = st6; hit_tag = "d6_full_r2r2"

            # Also check quotient-remainder T = q*f +- r with r in R0 u R1 (batched lookup for r!)
            if hit_steps is None and time.time() < deadline:
                q_cands = []
                f_arr = [f for f in pool if 1 < f < T]
                rems = []
                meta = []
                for f in f_arr:
                    q0, rem = divmod(T, f)
                    if rem > 0 and q0 > 1:
                        rems.append(rem); meta.append((f, q0, rem, "+"))
                    r2 = f - rem
                    if rem > 0 and T + r2 <= L:
                        rems.append(r2); meta.append((f, q0 + 1, r2, "-"))
                if rems:
                    s_pk = solver._slots(rems, solver.pk, solver.pmask)
                    s_r1 = solver._slots(rems, solver.r1k, solver.r1mask)
                    for idx_r, (f, qv, rv, sgn) in enumerate(meta):
                        if time.time() >= deadline: break
                        cost_r = 0 if s_pk[idx_r] >= 0 else (1 if s_r1[idx_r] >= 0 else 99)
                        if cost_r > 1: continue
                        max_cq = c_priv - 1 - (2 + cost_r)
                        if max_cq >= 1 and qv * f <= L:
                            cq_len, sq = solver.solve(qv, maxc=min(4, max_cq), deadline=deadline)
                            if cq_len is not None and cq_len + 2 + cost_r < c_priv:
                                st6 = []
                                if cost_r == 1: solver.chain_of(rv, st6)
                                st6.extend(sq)
                                st6.append((qv * f, "*", qv, f))
                                st6.append((T, sgn, qv * f, rv))
                                if len(st6) < c_priv and verify_chain(pool, T, st6, L):
                                    hit_steps = st6; hit_tag = "d6_qr"
                                    break

            dt_s = time.time() - ts
            if hit_steps is not None:
                exp1_hits += 1
                prog = splice_and_compile(pz, kept_nodes, hit_steps)
                print(f"  HIT [{hit_tag}] {pid} T={T} (priv={c_priv} -> {len(hit_steps)}, build={build_ms:.0f}ms solve={dt_s:.2f}s, sched_ok={prog is not None})", flush=True)
                if prog is not None:
                    record_win(pz, prog, hit_tag)
            else:
                print(f"  MISS {pid} T={T} (priv={c_priv}, nr1={nr1}, nr2={nr2}, build={build_ms:.0f}ms, solve={dt_s:.2f}s)", flush=True)
        if targets_tested >= 12: break

    print(f"\nExperiment 1 summary: hits={exp1_hits}/{targets_tested}", flush=True)

    print("\n=== EXPERIMENT 2: Multi-Target Shared-Bridge R1/R2 Collision Search (16 hard puzzles) ===", flush=True)
    pairs_tested = 0
    exp2_hits = 0
    for pz in exp2_puzzles:
        pid = pz["id"]; L = pz["limit"]; starts = pz["starts"]; targets = pz["targets"]
        nodes = to_nodes(starts, targets, L, pz["regs"], pz["prog"])
        vi = {x[0]: k for k, x in enumerate(nodes)}
        tn = sorted({vi[t] for t in targets if t in vi and nodes[vi[t]][1] is not None})
        cs = []
        for t in tn:
            seen = set(); st = [t]
            while st:
                k = st.pop()
                if k in seen or nodes[k][1] is None: continue
                seen.add(k); st += [nodes[k][2], nodes[k][3]]
            cs.append(seen)
        use = Counter(k for c in cs for k in c)

        # Rank target pairs by joint exclusive cone size J (6 <= |J| <= 16)
        cand_pairs = []
        nt = len(tn)
        for i in range(nt):
            for j in range(i + 1, nt):
                uni = cs[i] | cs[j]
                J = {k for k in uni if (k in cs[i] and k in cs[j] and use[k] == 2) or (use[k] == 1)}
                if 6 <= len(J) <= 16 and tn[i] in J and tn[j] in J:
                    sh = sum(1 for k in (cs[i] & cs[j]) if use[k] == 2)
                    cand_pairs.append((sh * 100 + len(J), i, j, J))
        cand_pairs.sort(reverse=True)
        picked_pairs = cand_pairs[:8]
        p_hits = 0
        t_pz = time.time()
        for _, ti, tj, J in picked_pairs:
            pairs_tested += 1
            T1, T2 = nodes[tn[ti]][0], nodes[tn[tj]][0]
            kept_idx = [k for k in range(len(nodes)) if k not in J]
            kmap = {k: i for i, k in enumerate(kept_idx)}
            kept_nodes = [(nodes[k][0], nodes[k][1], kmap[nodes[k][2]], kmap[nodes[k][3]]) if nodes[k][1] is not None else (nodes[k][0], None, -1, -1) for k in kept_idx]
            pool = [x[0] for x in kept_nodes]
            nr1, nr2 = solver.build(pool, L)
            Jlen = len(J)

            # Expand Inv1(T1) and Inv1(T2) -> Inv2(T1) and Inv2(T2) on GPU
            q12 = cp.asarray(np.array([T1, T2], dtype=cp.uint64))
            ex = cp.zeros(2 * solver.m * 6, dtype=cp.uint64)
            solver._go("expand_pool", 2 * solver.m * 6, (q12, np.int32(2), solver.pool, np.int32(solver.m), solver.Lu, ex))
            exh = ex.get().reshape(2, solver.m, 6)
            inv1_1 = np.unique(exh[0][exh[0] != 0])
            inv1_2 = np.unique(exh[1][exh[1] != 0])

            # Check shared Cost<=4 (Inv1(T1) & Inv1(T2) in R1 u R2) or Asymmetric Cost<=5 or Symmetric Cost<=6!
            c2_1_gpu = cp.zeros(int(inv1_1.size) * solver.m * 6, dtype=cp.uint64)
            if inv1_1.size:
                solver._go("expand_pool", int(inv1_1.size) * solver.m * 6, (cp.asarray(inv1_1), np.int32(inv1_1.size), solver.pool, np.int32(solver.m), solver.Lu, c2_1_gpu))
            c2_2_gpu = cp.zeros(int(inv1_2.size) * solver.m * 6, dtype=cp.uint64)
            if inv1_2.size:
                solver._go("expand_pool", int(inv1_2.size) * solver.m * 6, (cp.asarray(inv1_2), np.int32(inv1_2.size), solver.pool, np.int32(solver.m), solver.Lu, c2_2_gpu))

            # Build GPU hash table H1 from Inv1(T1) (for cost<=4/5) + Inv2(T1) (for cost<=5/6)
            # First test exact shared bridge: probe Inv1(T1) and Inv2(T1) against Inv1(T2) and Inv2(T2)
            def reconstruct_from_1(T, cand_arr, raw_mat, idx_flat):
                # raw_mat shape (m, 6)
                pos = int(np.nonzero(raw_mat.ravel() == np.uint64(cand_arr[idx_flat]))[0][0]) if False else None
                val = int(cand_arr[idx_flat]) if idx_flat is not None else None
                return val

            # Helper: reconstruct path from X in R0/R1/R2 up to T using 1 or 2 steps
            def check_bridge_hit(x_val, steps_to_T1, steps_to_T2, tag):
                st_all = []
                if solver.where(x_val) > 0:
                    solver.chain_of(x_val, st_all)
                st_all.extend(steps_to_T1)
                st_all.extend(steps_to_T2)
                # Dedup preserving order
                seen_v = set(pool)
                dedup = []
                for tup in st_all:
                    if tup[0] not in seen_v:
                        seen_v.add(tup[0])
                        dedup.append(tup)
                if len(dedup) < Jlen and verify_chain(pool, T1, dedup, L) and verify_chain(pool, T2, dedup, L):
                    prog = splice_and_compile(pz, kept_nodes, dedup)
                    print(f"  BRIDGE_HIT [{tag}] {pid} ({T1},{T2}) J={Jlen} -> {len(dedup)} (X={x_val}, sched_ok={prog is not None})", flush=True)
                    if prog is not None:
                        record_win(pz, prog, tag)
                    return True
                return False

            hit_pair = False
            # Pass 2a: Inv1(T1) & Inv1(T2) intersection
            inter11 = np.intersect1d(inv1_1, inv1_2, assume_unique=True)
            if inter11.size:
                s_pk = solver._slots(inter11, solver.pk, solver.pmask)
                s_r1 = solver._slots(inter11, solver.r1k, solver.r1mask)
                s_r2 = solver._slots(inter11, solver.r2k, solver.r2mask)
                for ii, xv in enumerate(inter11):
                    c_x = 0 if s_pk[ii] >= 0 else (1 if s_r1[ii] >= 0 else (2 if s_r2[ii] >= 0 else 99))
                    if c_x + 2 < Jlen:
                        ix1 = int(np.nonzero(exh[0].ravel() == xv)[0][0]); j1, k1 = ix1 // 6, ix1 % 6
                        ix2 = int(np.nonzero(exh[1].ravel() == xv)[0][0]); j2, k2 = ix2 // 6, ix2 % 6
                        op1, a1, b1 = step_for(T1, int(xv), solver.pool_h[j1], k1)
                        op2, a2, b2 = step_for(T2, int(xv), solver.pool_h[j2], k2)
                        if check_bridge_hit(int(xv), [(T1, op1, a1, b1)], [(T2, op2, a2, b2)], "bridge_1_1"):
                            hit_pair = True; exp2_hits += 1; p_hits += 1; break

            # Pass 2b: Inv2(T1) vs Inv2(T2) in R1 u R2 via GPU hash table H1
            if not hit_pair and c2_1_gpu.size and c2_2_gpu.size:
                nc1 = int(c2_1_gpu.size)
                hcap = _pow2(int(nc1 * 2) + 64, cap=1 << 24)
                hmask = np.uint64(hcap - 1)
                h1k = cp.zeros(hcap, dtype=cp.uint64)
                h1idx = cp.zeros(hcap, dtype=cp.int64)
                solver._go("insert_inv2_in_tables", nc1, (c2_1_gpu, np.int32(nc1), solver.r1k, solver.r1mask, solver.r2k, solver.r2mask, h1k, hmask, h1idx))
                # First probe Inv1(T2) -> cost <= 5 (x in H1 & Inv1(T2))
                if inv1_2.size:
                    solver.flag[...] = 0
                    solver._go("probe_bridge", int(inv1_2.size), (cp.asarray(inv1_2), np.int32(inv1_2.size), h1k, hmask, h1idx, solver.r1k, solver.r1mask, solver.flag, solver.w))
                    if int(solver.flag.get()[0]):
                        idx1, idx2, _ = [int(z) for z in solver.w.get()]
                        xv = int(inv1_2[idx2])
                        q_ix1 = idx1 // (solver.m * 6); r_ix1 = idx1 % (solver.m * 6); j_12, k_12 = r_ix1 // 6, r_ix1 % 6
                        A1 = int(inv1_1[q_ix1])
                        ix10 = int(np.nonzero(exh[0].ravel() == np.uint64(A1))[0][0]); j_11, k_11 = ix10 // 6, ix10 % 6
                        op1a, a1a, b1a = step_for(A1, xv, solver.pool_h[j_12], k_12)
                        op1b, a1b, b1b = step_for(T1, A1, solver.pool_h[j_11], k_11)
                        ix20 = int(np.nonzero(exh[1].ravel() == np.uint64(xv))[0][0]); j2, k2 = ix20 // 6, ix20 % 6
                        op2, a2, b2 = step_for(T2, xv, solver.pool_h[j2], k2)
                        if check_bridge_hit(xv, [(A1, op1a, a1a, b1a), (T1, op1b, a1b, b1b)], [(T2, op2, a2, b2)], "bridge_2_1"):
                            hit_pair = True; exp2_hits += 1; p_hits += 1

                # Probe full Inv2(T2) -> cost <= 6 (x in R1(1) or R2(2) + 2 + 2)
                if not hit_pair:
                    solver.flag[...] = 0
                    solver._go("probe_bridge", int(c2_2_gpu.size), (c2_2_gpu, np.int32(c2_2_gpu.size), h1k, hmask, h1idx, solver.r1k, solver.r1mask, solver.flag, solver.w))
                    if int(solver.flag.get()[0]):
                        idx1, idx2, _ = [int(z) for z in solver.w.get()]
                        xv = int(c2_2_gpu[idx2].get())
                        q_ix1 = idx1 // (solver.m * 6); r_ix1 = idx1 % (solver.m * 6); j_12, k_12 = r_ix1 // 6, r_ix1 % 6
                        A1 = int(inv1_1[q_ix1])
                        ix10 = int(np.nonzero(exh[0].ravel() == np.uint64(A1))[0][0]); j_11, k_11 = ix10 // 6, ix10 % 6
                        q_ix2 = idx2 // (solver.m * 6); r_ix2 = idx2 % (solver.m * 6); j_22, k_22 = r_ix2 // 6, r_ix2 % 6
                        A2 = int(inv1_2[q_ix2])
                        ix20 = int(np.nonzero(exh[1].ravel() == np.uint64(A2))[0][0]); j_21, k_21 = ix20 // 6, ix20 % 6
                        sT1 = [(A1, *step_for(A1, xv, solver.pool_h[j_12], k_12)), (T1, *step_for(T1, A1, solver.pool_h[j_11], k_11))]
                        sT2 = [(A2, *step_for(A2, xv, solver.pool_h[j_22], k_22)), (T2, *step_for(T2, A2, solver.pool_h[j_21], k_21))]
                        if check_bridge_hit(xv, sT1, sT2, "bridge_2_2"):
                            hit_pair = True; exp2_hits += 1; p_hits += 1

        print(f"  [{pid}] ({pz['family']}) len={len(pz['prog'])} pairs_tested={len(picked_pairs)} hits={p_hits} dt={time.time()-t_pz:.2f}s", flush=True)

    print(f"\nExperiment 2 summary: hits={exp2_hits}/{pairs_tested} | Total distinct puzzle wins={len(wins)}", flush=True)
