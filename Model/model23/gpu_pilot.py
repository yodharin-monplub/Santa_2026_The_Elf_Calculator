import base64
import json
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


class GPUMITM:
    def __init__(self):
        self.mod = cp.RawModule(code=CUDA_SRC, options=("-std=c++14",))
        self.k = {n: self.mod.get_function(n) for n in [
            "build_pool", "build_r1", "build_r2", "compact_keys", "lookup",
            "pool_into", "list_into", "list_into_batch", "expand_pool"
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
        self._go("pool_into", nq * self.m * 6, (qv, np.int32(nq), self.pool, np.int32(self.m), self.Lu, keys, mask, self.flag, self.w))
        if int(self.flag.get()[0]): return [int(x) for x in self.w.get()]
        return None

    def _list_into(self, T, lst, nl, keys, mask):
        self.flag[...] = 0
        self._go("list_into", nl * 6, (np.uint64(T), lst, np.int32(nl), self.Lu, keys, mask, self.pk, self.pmask, self.flag, self.w))
        if int(self.flag.get()[0]): return [int(x) for x in self.w.get()]
        return None

    def _list_into_batch(self, qv, lst, nl, keys, mask):
        nq = int(qv.size)
        step = max(1, int(4e8 // max(1, nl * 6)))
        for s in range(0, nq, step):
            sub = qv[s:s + step]
            self.flag[...] = 0
            self._go("list_into_batch", int(sub.size) * nl * 6, (sub, np.int32(sub.size), lst, np.int32(nl), self.Lu, keys, mask, self.pk, self.pmask, self.flag, self.w))
            if int(self.flag.get()[0]):
                w = [int(x) for x in self.w.get()]
                w[0] += s
                return w
        return None

    def solve(self, T, maxc=5):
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
                    idx = np.nonzero(exh == np.uint64(A))[0][0]; j0 = (idx // 6) % self.m; k0 = idx % 6
                    op, a, b = step_for(T, A, self.pool_h[j0], k0); steps.append((T, op, a, b)); return len(steps), steps
                r = self._list_into_batch(cq, self.r1list, self.nr1, self.r1k, self.r1mask)
                if r:
                    qi, t, k = r; A = int(cand[qi]); x = int(self.r1list[t].get()); B = inv_host(A, x, L, k); steps = []
                    self.chain_of(B, steps); self.chain_of(x, steps); op, a, b = step_for(A, B, x, k); steps.append((A, op, a, b))
                    idx = np.nonzero(exh == np.uint64(A))[0][0]; j0 = (idx // 6) % self.m; k0 = idx % 6
                    op, a, b = step_for(T, A, self.pool_h[j0], k0); steps.append((T, op, a, b)); return len(steps), steps
        if maxc >= 5:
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
                        idx = np.nonzero(l2h == np.uint64(B))[0][0]; kk = idx % 6; jj = (idx // 6) % self.m; A = int(cand[idx // (6 * self.m)])
                        op, a, b = step_for(A, B, self.pool_h[jj], kk); steps.append((A, op, a, b))
                        idx0 = np.nonzero(exh == np.uint64(A))[0][0]; j0 = (idx0 // 6) % self.m; k0 = idx0 % 6
                        op, a, b = step_for(T, A, self.pool_h[j0], k0); steps.append((T, op, a, b))
                        return len(steps), steps
        return None, None


def verify_chain(pool, T, steps, L):
    have = set(int(x) for x in pool)
    for v, op, a, b in steps:
        if a not in have or b not in have: return False
        if apply_host(op, a, b, L) != v: return False
        have.add(v)
    return (bool(steps) and steps[-1][0] == T) or (not steps and T in have)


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


def run_pilot(puzzles):
    solver = GPUMITM()
    print("=== EXPERIMENT A: GPU Depth-5 & Depth-6 Cone Destroyer ===")
    exp_a_hits = 0
    for pz in puzzles:
        pid = pz["id"]
        starts = pz["starts"]
        targets = pz["targets"]
        L = pz["limit"]
        prog = pz["m20_prog"]
        regs = list(starts) + [None] * pz["regs"]
        rec = {}
        for op, i, j, d in prog:
            a, b = regs[i], regs[j]
            v = apply_host(op, a, b, L)
            regs[d] = v
            if v not in rec: rec[v] = (op, a, b)
        tset = set(targets) - set(starts)
        cones = {}
        use = Counter()
        for t in tset:
            seen = set(); st = [t]
            while st:
                x = st.pop()
                if x in seen or x in starts or x not in rec: continue
                seen.add(x); st.extend(rec[x][1:])
            cones[t] = seen
            for x in seen: use[x] += 1
        priv_nodes = {t: [x for x in cones[t] if use[x] == 1] for t in cones}
        hard_ts = sorted([t for t, pv in priv_nodes.items() if len(pv) >= 6], key=lambda t: -len(priv_nodes[t]))[:4]
        print(f"[{pid}] len={len(prog)} targets_ge6={len(hard_ts)}")
        for T in hard_ts:
            pv = set(priv_nodes[T])
            c_priv = len(pv)
            pool = list(set(starts) | (set(rec.keys()) - pv))
            tb = time.time()
            nr1, nr2 = solver.build(pool, L)
            build_ms = (time.time() - tb) * 1000
            ts = time.time()
            c, steps = solver.solve(T, maxc=min(5, c_priv - 1))
            if c is not None and c < c_priv and verify_chain(pool, T, steps, L):
                exp_a_hits += 1
                print(f"  HIT d<=5 {pid} T={T}: {c_priv} -> {c} (nr1={nr1}, nr2={nr2}, build={build_ms:.0f}ms, solve={(time.time()-ts)*1000:.0f}ms)")
                continue
            # Depth 6: T = q*f + r (r in pool -> q in <=4, or r in R1 -> q in <=3)
            hit6 = False
            if c_priv >= 7:
                for f in pool:
                    if f <= 1 or f >= T: continue
                    q, r = T // f, T % f
                    if r > 0:
                        w_r = solver.where(r)
                        if w_r == 0 and q > 1:
                            cq, sq = solver.solve(q, maxc=4)
                            if cq is not None and cq + 2 < c_priv:
                                steps6 = list(sq) + [(q * f, "*", q, f), (T, "+", q * f, r)]
                                if verify_chain(pool, T, steps6, L):
                                    exp_a_hits += 1; hit6 = True
                                    print(f"  HIT d6(qr) {pid} T={T}: {c_priv} -> {len(steps6)}")
                                    break
            if not hit6 and c_priv >= 7:
                # Also test T_inv = T op b -> 5c (depth 6) for smallest 24 T_inv
                invs = []
                for b in pool:
                    for k in range(6):
                        v = inv_host(T, b, L, k)
                        if v > 0 and v != T:
                            invs.append((v.bit_length(), v, b, k))
                invs.sort()
                for _, A, b, k in invs[:24]:
                    r5 = solver._list_into(A, solver.r2list, solver.nr2, solver.r2k, solver.r2mask)
                    if r5:
                        t_idx, k5, _ = r5
                        y = int(solver.r2list[t_idx].get())
                        X = inv_host(A, y, L, k5)
                        steps6 = []
                        solver.chain_of(X, steps6); solver.chain_of(y, steps6)
                        op5, a5, b5 = step_for(A, X, y, k5); steps6.append((A, op5, a5, b5))
                        op6, a6, b6 = step_for(T, A, b, k); steps6.append((T, op6, a6, b6))
                        if len(steps6) < c_priv and verify_chain(pool, T, steps6, L):
                            exp_a_hits += 1; hit6 = True
                            print(f"  HIT d6(5c+1) {pid} T={T}: {c_priv} -> {len(steps6)}")
                            break
            solve_ms = (time.time() - ts) * 1000
            print(f"  T={T} (priv={c_priv}, nr1={nr1}, nr2={nr2}): build={build_ms:.0f}ms solve={solve_ms:.0f}ms hit={hit6}")
    print(f"Experiment A total hits: {exp_a_hits}")

    print("\n=== EXPERIMENT B: GPU Fresh Constructive Synthesis (4 core 60-bit independent puzzles) ===")
    for pz in puzzles[:4]:
        pid = pz["id"]
        starts = pz["starts"]
        targets = sorted(set(pz["targets"]) - set(starts))
        L = pz["limit"]
        t0 = time.time()
        # Live 48-reg bank + compact palette
        regs = list(starts) + [None] * (pz["regs"] - len(starts))
        prog = []
        seen = set(starts)
        all_defs = {}
        def find_r(v):
            for idx, x in enumerate(regs):
                if x == v: return idx
            return -1
        def emit(op, a, b, lock=()):
            v = apply_host(op, a, b, L)
            if v not in all_defs:
                all_defs[v] = (op, a, b)
            er = find_r(v)
            if er >= 0: return er
            ra, rb = find_r(a), find_r(b)
            if ra < 0 or rb < 0: return -1
            rd = next((i for i, x in enumerate(regs) if x is None), None)
            if rd is None:
                for i in range(len(regs)):
                    if regs[i] not in lock and regs[i] not in starts and regs[i] > 4096:
                        rd = i; break
                if rd is None:
                    rd = next(i for i in range(len(regs)) if regs[i] not in lock and regs[i] != starts[0])
            prog.append([op, ra, rb, rd])
            regs[rd] = v
            seen.add(v)
            return rd
        def ensure_r(v, lock=(), depth=0):
            r = find_r(v)
            if r >= 0: return r
            if v not in all_defs or depth > 12: return -1
            op, a, b = all_defs[v]
            ra = ensure_r(a, lock, depth + 1)
            if ra < 0: return -1
            rb = ensure_r(b, lock + (a,), depth + 1)
            if rb < 0: return -1
            if find_r(a) < 0:
                ra = ensure_r(a, lock + (b,), depth + 1)
                if ra < 0: return -1
            return emit(op, a, b, lock=lock + (a, b))
        # Palette
        if 1 not in seen: emit("/", starts[0], starts[0])
        for k in [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]:
            val = 1 << k
            if val > L or val in seen: continue
            if k == 1: emit("+", 1, 1)
            elif k in (2, 3): emit("+", 1 << (k - 1), 1 << (k - 1))
            else:
                half = k // 2
                emit("*", 1 << half, 1 << (k - half))
        for odd in [3, 5, 7, 9, 15]:
            if odd <= L and odd not in seen:
                if odd == 3: emit("+", 2, 1)
                elif odd == 5: emit("+", 4, 1)
                elif odd == 7: emit("-", 8, 1)
                elif odd == 9: emit("+", 8, 1)
                elif odd == 15: emit("-", 16, 1)

        # Solve each target with GPU R1/R2 + beam
        for T in targets:
            if T in seen: continue
            pool = [x for x in regs if x is not None]
            nr1, nr2 = solver.build(pool, L)
            c, steps = solver.solve(T, maxc=5)
            if c is None:
                # Reduce T by best q = T // f (f in pool) until GPU depth-5 hits!
                cur_v = T
                chain = []
                for _ in range(12):
                    c_sub, s_sub = solver.solve(cur_v, maxc=4 if cur_v.bit_length() > 36 else 5)
                    if c_sub is not None:
                        steps = list(s_sub)
                        for par, f, r, sgn in reversed(chain):
                            if r > 0:
                                cr, sr = solver.solve(r, maxc=2)
                                if sr is None: sr = []
                                else: steps.extend(sr)
                            prod = (par - r) if sgn == "+" else (par + r)
                            steps.append((prod, "*", (prod // f), f))
                            if r > 0:
                                steps.append((par, sgn, prod, r))
                        break
                    # Pick factor f in pool giving small r in pool/R1 or largest reduction
                    best_q = None
                    for f in pool:
                        if f <= 1 or f >= cur_v: continue
                        q, r = cur_v // f, cur_v % f
                        if r == 0 or solver.where(r) >= 0:
                            best_q = (q.bit_length(), q, f, r, "+")
                            break
                    if best_q is None:
                        f = max(x for x in pool if x < cur_v)
                        q, r = cur_v // f, cur_v % f
                        # Make r via binary/pool? Simple fallback: pick largest f <= cur_v with r in pool, else 2
                        f = 2 if 2 in pool else max(x for x in pool if x <= 16)
                        q, r = cur_v // f, cur_v % f
                        best_q = (q.bit_length(), q, f, r, "+")
                    _, nq, nf, nr, nsgn = best_q
                    chain.append((cur_v, nf, nr, nsgn))
                    cur_v = nq
                else:
                    steps = None
            if steps:
                for v, op, a, b in steps:
                    if v not in all_defs:
                        all_defs[v] = (op, a, b)
                for v, op, a, b in steps:
                    if find_r(v) < 0:
                        ensure_r(a, lock=(b,))
                        ensure_r(b, lock=(a,))
                        emit(op, a, b, lock=(a, b))
            if T not in seen:
                # binary fallback
                for b in range(T.bit_length() - 2, -1, -1):
                    pass
                cur = 1
                for b in range(T.bit_length() - 2, -1, -1):
                    emit("*", cur, 2, lock=(cur, 2))
                    cur *= 2
                    if (T >> b) & 1:
                        emit("+", cur, 1, lock=(cur, 1))
                        cur += 1
        ok, info = validate_program(starts, pz["targets"], L, pz["regs"], prog)
        print(f"  [{pid}] dt={time.time()-t0:.1f}s ok={ok} len={info} (vs k17={pz['k17_len']}, m20={len(pz['m20_prog'])})")
