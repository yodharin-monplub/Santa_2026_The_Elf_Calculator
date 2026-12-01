import collections
import csv
import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import pandas as pd

WALL_BUDGET = 14400.0  # 4 hours

BEAM_CPP = r"""
#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <iostream>
#include <unordered_map>
#include <vector>
using namespace std;
typedef unsigned long long u64;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    int ns, N, maxPeak;
    while (cin >> ns >> N >> maxPeak) {
        int n = ns + N;
        vector<int> op(n, 0), pa(n, -1), pb(n, -1), users(n, 0);
        for (int i = 0; i < N; i++) {
            string o;
            int a, b;
            cin >> o >> a >> b;
            int c = ns + i;
            op[c] = o[0];
            pa[c] = a;
            pb[c] = b;
            users[a]++;
            if (b != a) users[b]++;
        }
        int initLive = 0;
        for (int i = 0; i < ns; i++) if (users[i] > 0) initLive++;
        const int NW = (N + 63) / 64;
        if (initLive > maxPeak || NW > 16) { cout << "FAIL\n"; continue; }

        vector<u64> zob(N);
        for (int i = 0; i < N; i++) {
            u64 z = (u64)(i + 1) * 0x9E3779B97F4A7C15ULL;
            z ^= z >> 30; z *= 0xBF58476D1CE4E5B9ULL;
            z ^= z >> 27; z *= 0x94D049BB133111EBULL;
            z ^= z >> 31;
            zob[i] = z;
        }

        auto run_beam = [&](int beamW, int& bestPkOut) -> vector<int> {
            struct State {
                array<u64, 16> done{};
                u64 zhash = 0;
                vector<uint16_t> rem;
                int curLive = 0, peakLive = 0;
            };
            struct Link { int prevIdx, node; };
            State s0;
            s0.rem.resize(n);
            for (int i = 0; i < n; i++) s0.rem[i] = (uint16_t)users[i];
            s0.curLive = initLive;
            s0.peakLive = initLive;
            vector<State> beam;
            beam.push_back(std::move(s0));
            vector<vector<Link>> layers(N);

            for (int step = 0; step < N; step++) {
                struct Cand {
                    int bi, ci, nextLive, newPeak;
                    u64 zhash;
                    uint64_t key;
                };
                vector<Cand> cands;
                cands.reserve(beam.size() * 16);
                for (int bi = 0; bi < (int)beam.size(); bi++) {
                    const State& st = beam[bi];
                    for (int ci = 0; ci < N; ci++) {
                        if ((st.done[ci >> 6] >> (ci & 63)) & 1ULL) continue;
                        int c = ns + ci;
                        int a = pa[c], b = pb[c];
                        if (a >= ns && !((st.done[(a - ns) >> 6] >> ((a - ns) & 63)) & 1ULL)) continue;
                        if (b >= ns && !((st.done[(b - ns) >> 6] >> ((b - ns) & 63)) & 1ULL)) continue;
                        int freed = (st.rem[a] == 1 ? 1 : 0) + (b != a && st.rem[b] == 1 ? 1 : 0);
                        int needNow = st.curLive - freed + 1;
                        int newPeak = max(st.peakLive, needNow);
                        if (newPeak > maxPeak + 4) continue;
                        int nextLive = st.curLive - freed + (users[c] > 0 ? 1 : 0);
                        uint64_t kscore = ((uint64_t)newPeak << 42) | ((uint64_t)nextLive << 26) |
                                          ((uint64_t)(2 - freed) << 20) | (uint64_t)ci;
                        cands.push_back({bi, ci, nextLive, newPeak, st.zhash ^ zob[ci], kscore});
                    }
                }
                if (cands.empty()) return {};
                sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) { return x.key < y.key; });

                vector<State> nextBeam;
                nextBeam.reserve(beamW);
                layers[step].clear();
                unordered_map<u64, vector<int>> dedup;
                dedup.reserve(beamW * 3 + 16);
                for (const auto& cd : cands) {
                    if (cd.newPeak > maxPeak && !nextBeam.empty() && nextBeam.back().peakLive <= maxPeak) break;
                    array<u64, 16> ndone = beam[cd.bi].done;
                    ndone[cd.ci >> 6] |= 1ULL << (cd.ci & 63);
                    bool dup = false;
                    auto it = dedup.find(cd.zhash);
                    if (it != dedup.end()) {
                        for (int idx : it->second) {
                            bool eq = true;
                            for (int w = 0; w < NW; w++) if (nextBeam[idx].done[w] != ndone[w]) { eq = false; break; }
                            if (eq) { dup = true; break; }
                        }
                    }
                    if (dup) continue;
                    State nst;
                    nst.done = ndone;
                    nst.zhash = cd.zhash;
                    nst.rem = beam[cd.bi].rem;
                    nst.rem[pa[ns + cd.ci]]--;
                    if (pb[ns + cd.ci] != pa[ns + cd.ci]) nst.rem[pb[ns + cd.ci]]--;
                    nst.curLive = cd.nextLive;
                    nst.peakLive = cd.newPeak;
                    dedup[cd.zhash].push_back((int)nextBeam.size());
                    nextBeam.push_back(std::move(nst));
                    layers[step].push_back({cd.bi, ns + cd.ci});
                    if ((int)nextBeam.size() >= beamW) break;
                }
                beam.swap(nextBeam);
            }
            int bestIdx = -1, minPk = INT_MAX;
            for (int i = 0; i < (int)beam.size(); i++) {
                if (beam[i].peakLive < minPk) { minPk = beam[i].peakLive; bestIdx = i; }
            }
            bestPkOut = minPk;
            if (bestIdx < 0 || minPk > maxPeak) return {};
            vector<int> order(N);
            int cur = bestIdx;
            for (int step = N - 1; step >= 0; step--) {
                order[step] = layers[step][cur].node;
                cur = layers[step][cur].prevIdx;
            }
            return order;
        };

        int pk = INT_MAX;
        auto order = run_beam(48, pk);
        if (order.empty() && pk <= maxPeak + 2) order = run_beam(320, pk);
        if (order.empty()) { cout << "FAIL\n"; continue; }
        cout << "OK";
        for (int idx : order) cout << " " << idx;
        cout << "\n";
        cout.flush();
    }
    return 0;
}
"""


def find_file(name):
    hits = sorted(Path("/kaggle/input").rglob(name))
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def main():
    t0 = time.time()
    Path("/tmp/beam_sched.cpp").write_text(BEAM_CPP, encoding="utf-8")
    subprocess.run(["g++", "-O3", "-std=c++20", "-march=native", "/tmp/beam_sched.cpp", "-o", "/tmp/beam_sched"], check=True)
    print("Compiled /tmp/beam_sched", flush=True)

    gpu_mitm_path = find_file("gpu_mitm2.py")
    lns_gpu_path = find_file("lns_gpu.py")
    _g, _l = {}, {}
    exec(gpu_mitm_path.read_text(encoding="utf-8"), _g)
    exec(find_file("gpu_mitm6.py").read_text(encoding="utf-8"), _g)
    exec(lns_gpu_path.read_text(encoding="utf-8"), _l)
    GPUMITM6 = _g["GPUMITM6"]
    to_nodes = _l["to_nodes"]
    schedule = _l["schedule"]
    allocate = _l["allocate"]
    replay = _l["replay"]
    lns_iteration = _l["lns_iteration"]

    import cupy as cp
    ngpu = cp.cuda.runtime.getDeviceCount()
    print(f"Detected {ngpu} GPU(s)", flush=True)

    beam_lock = threading.Lock()

    def beam_compile_nodes(P, nodes):
        prog = allocate(P, nodes)
        if prog is None:
            prog = allocate(P, schedule(nodes))
        if prog is not None:
            try:
                replay(P, prog)
                return prog
            except ValueError:
                prog = None
        # 48/320 topological beam fallback
        starts = [x for x in nodes if x[1] is None]
        comps = [x for x in nodes if x[1] is not None]
        ns = len(starts)
        lines = [f"{ns} {len(comps)} {P['regs']}"]
        for _, op, a, b in comps:
            lines.append(f"{op} {a} {b}")
        with beam_lock:
            r = subprocess.run(["/tmp/beam_sched"], input="\n".join(lines) + "\n", capture_output=True, text=True, timeout=30)
        toks = r.stdout.strip().split()
        if not toks or toks[0] != "OK":
            return None
        order = [int(x) for x in toks[1:]]
        pos = {i: i for i in range(ns)}
        for i, orig in enumerate(order):
            pos[orig] = ns + i
        reordered = [(nodes[i][0], None, -1, -1) for i in range(ns)]
        for orig in order:
            v, op, a, b = nodes[orig]
            reordered.append((v, op, pos[a], pos[b]))
        prog = allocate(P, reordered)
        if prog is None:
            return None
        try:
            replay(P, prog)
            return prog
        except ValueError:
            return None

    # Monkey-patch lns_gpu.compile_nodes so lns_iteration uses 48/320 beam fallback automatically
    _l["compile_nodes"] = beam_compile_nodes

    puz_df = pd.read_csv(find_file("puzzles.csv"))
    best_df = pd.read_csv(find_file("best.csv")).set_index("id")
    families = json.loads(find_file("families.json").read_text())

    PUZ = {}
    BEST = {}
    for row in puz_df.itertuples():
        pid = row.id
        PUZ[pid] = {
            "id": pid,
            "starts": json.loads(row.starting_values),
            "targets": json.loads(row.targets),
            "limit": int(row.value_limit),
            "regs": int(row.registers),
        }
        BEST[pid] = json.loads(best_df.loc[pid, "program"])

    # Target ALL families >= 50 ops (independent, mixed, shared, multiplicative), sharded across 4 worker accounts
    targets_order = [
        pid for pid in PUZ
        if len(BEST[pid]) >= 50
    ]
    fam_prio = {"mixed": 0, "independent": 1, "shared": 2, "multiplicative": 3, "small": 4}
    targets_order.sort(key=lambda k: (fam_prio.get(families.get(k), 5), -len(BEST[k]) / max(1, len(PUZ[k]["targets"])), -len(BEST[k]), k))
    targets_order = targets_order[0::4]
    print(f"GPU LNS v2 targeting {len(targets_order)} independent/mixed puzzles", flush=True)

    wins_path = Path("/kaggle/working/gpu_lns_wins.jsonl")
    lock = threading.Lock()
    stats = collections.Counter()

    def worker(dev, pids):
        eng = GPUMITM6(dev)
        rng = random.Random(42000 + 0 * 10 + dev)
        for pid in pids:
            if time.time() - t0 > WALL_BUDGET:
                break
            p = PUZ[pid]
            start_prog = BEST[pid]
            nodes = to_nodes(p, start_prog)
            start_len = sum(1 for x in nodes if x[1] is not None)
            best_len = start_len
            best_nodes = nodes
            t_slice = time.time() + 240.0
            while time.time() < t_slice and time.time() - t0 < WALL_BUDGET:
                nn, d = lns_iteration(p, nodes, eng, rng, kmax=5, maxshare=12, p_plateau=0.45, maxc=6)
                if nn is not None:
                    nodes = nn
                    L_ = sum(1 for x in nodes if x[1] is not None)
                    if L_ < best_len:
                        best_len = L_
                        best_nodes = nodes
            with lock:
                stats["runs"] += 1
                if best_len < len(BEST[pid]):
                    prog = beam_compile_nodes(p, best_nodes)
                    if prog is not None and len(prog) < len(BEST[pid]):
                        gain = len(BEST[pid]) - len(prog)
                        BEST[pid] = prog
                        stats["wins"] += 1
                        stats["gain"] += gain
                        rec = {"id": pid, "family": families.get(pid), "len": len(prog), "gain": gain, "program": prog}
                        with open(wins_path, "a", encoding="utf-8") as fw:
                            fw.write(json.dumps(rec, separators=(",", ":")) + "\n")
                        print(f"[{time.time()-t0:6.1f}s] GPU_WIN {pid} ({families.get(pid)}): -{gain} -> {len(prog)}", flush=True)
                if stats["runs"] % 8 == 0:
                    print(f"[{time.time()-t0:6.1f}s] GPU runs={stats['runs']}/{len(targets_order)} wins={stats['wins']} gain={stats['gain']}", flush=True)

    th = [threading.Thread(target=worker, args=(d, targets_order[d::ngpu])) for d in range(ngpu)]
    for x in th: x.start()
    for x in th: x.join()
    print(f"GPU_DONE elapsed={time.time()-t0:.1f}s {dict(stats)}", flush=True)


if __name__ == "__main__":
    main()
