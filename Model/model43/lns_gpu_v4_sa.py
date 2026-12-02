import collections
import json
import os
import random
import subprocess
import threading
import time
from pathlib import Path

import pandas as pd

SHARD_ID = 0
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


def lns_v4_iteration(P, nodes, solver, rng, cur_len, best_len, to_nodes, cones, compile_nodes, maxc=6):
    tn, cs = cones(P, nodes)
    nt = len(tn)
    if nt < 1:
        return None, 0
    use = {}
    for c in cs:
        for k in c:
            use[k] = use.get(k, 0) + 1

    # Compute private cost of each target cone to bias toward GPUMITM6 sweet spot (4..7 ops)
    priv = [sum(1 for k in cs[t] if use[k] == 1) for t in range(nt)]
    weights = [4.0 if 4 <= pr <= 7 else (2.0 if 2 <= pr <= 3 else 1.0) for pr in priv]
    t1 = rng.choices(range(nt), weights=weights, k=1)[0]
    D = {t1}

    # 35% chance: destroy 2 INDEPENDENT targets to let GPUMITM6 invent a NEW shared intermediate!
    # 65% chance: destroy 1..4 targets sharing ancestors (classic cone cluster)
    r_mode = rng.random()
    if r_mode < 0.35 and nt >= 2:
        cands = [t for t in range(nt) if t != t1 and priv[t] <= 6]
        if cands:
            D.add(rng.choice(cands))
    else:
        want = 1 + rng.randrange(4)
        c1 = {k for k in cs[t1] if use[k] <= 12}
        cand = [t for t in range(nt) if t != t1 and (c1 & cs[t])]
        rng.shuffle(cand)
        for t in cand[:want - 1]:
            D.add(t)

    keep = set(k for k, x in enumerate(nodes) if x[1] is None)
    for t in range(nt):
        if t not in D:
            keep |= cs[t]
    kept_len = sum(1 for k in keep if nodes[k][1] is not None)
    removed = cur_len - kept_len
    if removed <= 1 or removed > 16:
        return None, 0

    todo = [nodes[tn[t]][0] for t in D if tn[t] not in keep]
    if not todo:
        return None, 0

    order = sorted(keep)
    pos = {k: i for i, k in enumerate(order)}
    newn = []
    for k in order:
        v, op, a, b = nodes[k]
        newn.append((v, op, pos[a], pos[b]) if op is not None else (v, op, -1, -1))
    vidx = {x[0]: i for i, x in enumerate(newn)}

    # Simulated Annealing acceptance:
    # - Always accept strict improvements
    # - 50% plateau moves (allowed == removed)
    # - 8% uphill moves (allowed == removed + 1) when cur_len <= best_len + 2 to escape local minima!
    u = rng.random()
    if u < 0.08 and cur_len <= best_len + 2:
        allowed = removed + 1
    elif u < 0.58:
        allowed = removed
    else:
        allowed = removed - 1

    added = 0
    while todo:
        solver.build([x[0] for x in newn], P["limit"])
        best = None
        rng.shuffle(todo)
        budget = min(maxc, allowed - added - (len(todo) - 1))
        if budget < 1:
            return None, 0
        for T in todo:
            c, steps = solver.solve(T, maxc=budget)
            if c is not None and (best is None or c < best[0]):
                best = (c, T, steps)
                if c <= 1:
                    break
        if best is None:
            return None, 0
        c, T, steps = best
        for v, op, a, b in steps:
            if v in vidx:
                continue
            newn.append((v, op, vidx[a], vidx[b]))
            vidx[v] = len(newn) - 1
            added += 1
        todo = [t for t in todo if t not in vidx]
        if added > allowed:
            return None, 0

    if added > allowed:
        return None, 0
    prog = compile_nodes(P, newn)
    if prog is None:
        return None, 0
    return to_nodes(P, prog), removed - added


def main():
    t0 = time.time()
    Path("/tmp/beam_sched.cpp").write_text(BEAM_CPP, encoding="utf-8")
    subprocess.run(["g++", "-O3", "-std=c++20", "-march=native", "/tmp/beam_sched.cpp", "-o", "/tmp/beam_sched"], check=True)
    print(f"GPU MITM6-SA v4 Shard {SHARD_ID}: compiled /tmp/beam_sched", flush=True)

    _g, _l = {}, {}
    exec(find_file("gpu_mitm2.py").read_text(encoding="utf-8"), _g)
    exec(find_file("gpu_mitm6.py").read_text(encoding="utf-8"), _g)
    exec(find_file("lns_gpu.py").read_text(encoding="utf-8"), _l)
    GPUMITM6 = _g["GPUMITM6"]
    to_nodes = _l["to_nodes"]
    schedule = _l["schedule"]
    allocate = _l["allocate"]
    replay = _l["replay"]
    cones = _l["cones"]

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

    ALTS = collections.defaultdict(list)
    for ln in open(find_file("lineage_bank.jsonl"), "r", encoding="utf-8"):
        if not ln.strip():
            continue
        obj = json.loads(ln)
        pid = obj["id"]
        for lin in obj["lineages"]:
            if lin["program"] != BEST[pid] and len(lin["program"]) <= len(BEST[pid]) + 2:
                ALTS[pid].append(lin["program"])

    # Prioritize independent & mixed >= 80 ops, then shared/multiplicative >= 60 ops
    targets_order = [pid for pid in PUZ if len(BEST[pid]) >= 60]
    fam_prio = {"independent": 0, "mixed": 1, "shared": 2, "multiplicative": 3, "small": 4}
    targets_order.sort(key=lambda k: (fam_prio.get(families.get(k), 5), -len(BEST[k]) / max(1, len(PUZ[k]["targets"])), -len(BEST[k]), k))
    targets_order = targets_order[SHARD_ID::4]
    print(f"GPU MITM6-SA v4 targeting {len(targets_order)} puzzles on shard {SHARD_ID}", flush=True)

    wins_path = Path("/kaggle/working/gpu_v4_wins.jsonl")
    lock = threading.Lock()
    stats = collections.Counter()

    def worker(dev, pids):
        eng = GPUMITM6(dev)
        rng = random.Random(43000 + SHARD_ID * 100 + dev)
        for pid in pids:
            if time.time() - t0 > WALL_BUDGET:
                break
            p = PUZ[pid]
            starts_progs = [BEST[pid]] + ALTS[pid][:1]
            best_len = len(BEST[pid])
            best_nodes = None

            for sp in starts_progs:
                if time.time() - t0 > WALL_BUDGET:
                    break
                nodes = to_nodes(p, sp)
                cur_len = sum(1 for x in nodes if x[1] is not None)
                t_slice = time.time() + (180.0 if sp == BEST[pid] else 90.0)
                while time.time() < t_slice and time.time() - t0 < WALL_BUDGET:
                    nn, d = lns_v4_iteration(p, nodes, eng, rng, cur_len, best_len, to_nodes, cones, beam_compile_nodes, maxc=6)
                    if nn is not None:
                        nodes = nn
                        cur_len = sum(1 for x in nodes if x[1] is not None)
                        if cur_len < best_len:
                            best_len = cur_len
                            best_nodes = nodes
            with lock:
                stats["runs"] += 1
                if best_nodes is not None and best_len < len(BEST[pid]):
                    prog = beam_compile_nodes(p, best_nodes)
                    if prog is not None and len(prog) < len(BEST[pid]):
                        gain = len(BEST[pid]) - len(prog)
                        BEST[pid] = prog
                        stats["wins"] += 1
                        stats["gain"] += gain
                        rec = {"id": pid, "family": families.get(pid), "len": len(prog), "gain": gain, "program": prog}
                        with open(wins_path, "a", encoding="utf-8") as fw:
                            fw.write(json.dumps(rec, separators=(",", ":")) + "\n")
                        print(f"[{time.time()-t0:6.1f}s] GPU_V4_WIN {pid} ({families.get(pid)}): -{gain} -> {len(prog)} | d6_hits={eng.d6_hits}", flush=True)
                if stats["runs"] % 6 == 0:
                    print(f"[{time.time()-t0:6.1f}s] GPU_V4 runs={stats['runs']}/{len(targets_order)} wins={stats['wins']} gain={stats['gain']} d6_hits={eng.d6_hits}", flush=True)

    th = [threading.Thread(target=worker, args=(d, targets_order[d::ngpu])) for d in range(ngpu)]
    for x in th: x.start()
    for x in th: x.join()
    print(f"GPU_V4_DONE elapsed={time.time()-t0:.1f}s {dict(stats)}", flush=True)


if __name__ == "__main__":
    main()
