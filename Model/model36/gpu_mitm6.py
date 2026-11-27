"""
gpu_mitm6.py — exact meet-in-the-middle chain search on GPU up to depth 6 (shapes 6a/6b).
Extends gpu_mitm2.GPUMITM2 with:
  - shape6_r1_r1_r2: T = a * B +/- r   (a in R1, r in R1, B in R2)
  - shape6_p_r2_r2:  T = p * A +/- B   (p in V, A in R2, B in R2)
"""
from pathlib import Path
import numpy as np

# When executed standalone or via exec() with gpu_mitm2 in globals, reuse GPUMITM2 if present.
if "GPUMITM2" not in globals():
    from gpu_mitm2 import CUDA_SRC, GPUMITM2, verify_chain  # noqa: F401

CUDA_SRC6 = CUDA_SRC + r'''
extern "C" __global__ void shape6_r1_r1_r2(
    u64 T, const u64* __restrict__ r1list, int nr1_sub, u64 L,
    const u64* __restrict__ r2k, u64 r2mask, int* flag, long long* w
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (long long)nr1_sub * nr1_sub || *flag) return;
    int ia = (int)(tid / nr1_sub);
    int ir = (int)(tid % nr1_sub);
    u64 a = r1list[ia], r = r1list[ir];
    if (a <= 1ULL || r == 0ULL) return;
    if (T > r && (T - r) % a == 0ULL) {
        u64 B = (T - r) / a;
        if (B > 0ULL && ht_find(r2k, r2mask, B) >= 0) { report(flag, w, ia, ir, 0); return; }
    }
    if (T + r >= T && T + r <= L && (T + r) % a == 0ULL) {
        u64 B = (T + r) / a;
        if (B > 0ULL && ht_find(r2k, r2mask, B) >= 0) { report(flag, w, ia, ir, 1); return; }
    }
    if (r > T && (r - T) % a == 0ULL) {
        u64 B = (r - T) / a;
        if (B > 0ULL && ht_find(r2k, r2mask, B) >= 0) { report(flag, w, ia, ir, 2); return; }
    }
}

extern "C" __global__ void shape6_p_r2_r2(
    u64 T, const u64* __restrict__ pool, int m_sub,
    const u64* __restrict__ r2list, int nr2_sub, u64 L,
    const u64* __restrict__ r2k, u64 r2mask, int* flag, long long* w
) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (long long)m_sub * nr2_sub || *flag) return;
    int ip = (int)(tid / nr2_sub);
    int ib = (int)(tid % nr2_sub);
    u64 p = pool[ip], B = r2list[ib];
    if (p <= 1ULL || B == 0ULL) return;
    if (T > B && (T - B) % p == 0ULL) {
        u64 A = (T - B) / p;
        if (A > 0ULL && ht_find(r2k, r2mask, A) >= 0) { report(flag, w, ip, ib, 0); return; }
    }
    if (T + B >= T && T + B <= L && (T + B) % p == 0ULL) {
        u64 A = (T + B) / p;
        if (A > 0ULL && ht_find(r2k, r2mask, A) >= 0) { report(flag, w, ip, ib, 1); return; }
    }
    if (B > T && (B - T) % p == 0ULL) {
        u64 A = (B - T) / p;
        if (A > 0ULL && ht_find(r2k, r2mask, A) >= 0) { report(flag, w, ip, ib, 2); return; }
    }
}
'''


class GPUMITM6(GPUMITM2):
    def __init__(self, device=0):
        import cupy as cp
        self.cp = cp
        self.device = device
        with cp.cuda.Device(device):
            self.mod = cp.RawModule(code=CUDA_SRC6, options=('-std=c++14',))
            names = [
                'build_pool', 'build_r1', 'build_r2', 'compact_keys', 'lookup',
                'pool_into', 'list_into', 'list_into_batch', 'expand_pool',
                'shape6_r1_r1_r2', 'shape6_p_r2_r2',
            ]
            self.k = {n: self.mod.get_function(n) for n in names}
            self.flag = cp.zeros(1, dtype=cp.int32)
            self.w = cp.zeros(3, dtype=cp.int64)
        self.d6_hits = 0

    def _finalize6(self, T, steps, maxc):
        have = set(int(x) for x in self.pool_h)
        out = []
        for v, op, a, b in steps:
            if v in have:
                continue
            have.add(v)
            out.append((v, op, a, b))
        if len(out) <= maxc and verify_chain(self.pool_h, T, out, self.L):
            self.d6_hits += 1
            return len(out), out
        return None, None

    def solve(self, T, maxc=6):
        c, steps = super().solve(T, maxc=min(int(maxc), 5))
        if c is not None or int(maxc) < 6:
            return c, steps
        cp = self.cp
        T = int(T)
        L = self.L
        with cp.cuda.Device(self.device):
            # Shape 6a: T = a * B +/- r  (a in R1, r in R1, B in R2)
            nr1_sub = min(int(self.nr1), 6000)
            if nr1_sub > 0 and self.nr2 > 0:
                self._flag_reset()
                self._go(
                    'shape6_r1_r1_r2',
                    nr1_sub * nr1_sub,
                    (
                        np.uint64(T), self.r1list, np.int32(nr1_sub), self.Lu,
                        self.r2k, self.r2mask, self.flag, self.w,
                    ),
                )
                if int(self.flag.get()[0]):
                    ia, ir, mode = [int(x) for x in self.w.get()]
                    a = int(self.r1list[ia].get())
                    r = int(self.r1list[ir].get())
                    B = (T - r) // a if mode == 0 else ((T + r) // a if mode == 1 else (r - T) // a)
                    prod = a * B
                    steps = []
                    self.chain_of(a, steps)
                    self.chain_of(B, steps)
                    self.chain_of(r, steps)
                    steps.append((prod, '*', a, B))
                    if mode == 0:
                        steps.append((T, '+', prod, r))
                    elif mode == 1:
                        steps.append((T, '-', prod, r))
                    else:
                        steps.append((T, '-', r, prod))
                    res = self._finalize6(T, steps, maxc)
                    if res[0] is not None:
                        return res

            # Shape 6b: T = p * A +/- B  (p in V, A in R2, B in R2)
            m_sub = min(int(self.m), 128)
            nr2_sub = min(int(self.nr2), 4_000_000)
            if m_sub > 0 and nr2_sub > 0:
                self._flag_reset()
                self._go(
                    'shape6_p_r2_r2',
                    m_sub * nr2_sub,
                    (
                        np.uint64(T), self.pool, np.int32(m_sub),
                        self.r2list, np.int32(nr2_sub), self.Lu,
                        self.r2k, self.r2mask, self.flag, self.w,
                    ),
                )
                if int(self.flag.get()[0]):
                    ip, ib, mode = [int(x) for x in self.w.get()]
                    p = int(self.pool_h[ip])
                    B = int(self.r2list[ib].get())
                    A = (T - B) // p if mode == 0 else ((T + B) // p if mode == 1 else (B - T) // p)
                    prod = p * A
                    steps = []
                    self.chain_of(A, steps)
                    self.chain_of(B, steps)
                    steps.append((prod, '*', p, A))
                    if mode == 0:
                        steps.append((T, '+', prod, B))
                    elif mode == 1:
                        steps.append((T, '-', prod, B))
                    else:
                        steps.append((T, '-', B, prod))
                    res = self._finalize6(T, steps, maxc)
                    if res[0] is not None:
                        return res
        return None, None
