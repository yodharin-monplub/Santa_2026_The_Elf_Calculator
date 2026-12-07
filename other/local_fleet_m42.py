import collections
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, "Other")
from validator import validate_program

WALL_BUDGET = 7200.0  # 2 hours


def encode_block(pid, pz, prog, alts=None):
    s = ["P", pid, str(len(pz["starts"]))] + [str(x) for x in pz["starts"]]
    s += [str(len(pz["targets"]))] + [str(x) for x in pz["targets"]]
    s += [str(pz["limit"]), str(pz["regs"]), str(len(prog))]
    lines = [" ".join(s)] + [f"{op} {i} {j} {d}" for op, i, j, d in prog]
    if alts:
        for ap in alts[:8]:
            lines.append(f"A {pid} {len(ap)}")
            lines.extend(f"{op} {i} {j} {d}" for op, i, j, d in ap)
    return "\n".join(lines) + "\n"


def parse_results(text):
    res = {}
    lines = text.splitlines()
    k = 0
    while k < len(lines):
        ln = lines[k].split()
        if ln and ln[0] in ("R", "V"):
            pid, n = ln[1], int(ln[3])
            prog = []
            for t in range(n):
                op, i, j, d = lines[k + 1 + t].split()
                prog.append([op, int(i), int(j), int(d)])
            res[pid] = prog
            k += n + 1
        else:
            k += 1
    return res


def main():
    t0 = time.time()
    puz_df = pd.read_csv("Data/competition/puzzles.csv")
    best_path = Path("Model/model41/submission.csv")
    best_df = pd.read_csv(best_path).set_index("id")
    fams = json.loads(Path("Data/external/rosswade/families.json").read_text())

    best_map = {pid: json.loads(best_df.loc[pid, "program"]) for pid in best_df.index}
    puz_map = {}
    for row in puz_df.itertuples():
        puz_map[row.id] = {
            "id": row.id,
            "family": fams.get(row.id, "unknown"),
            "starts": json.loads(row.starting_values),
            "targets": json.loads(row.targets),
            "limit": int(row.value_limit),
            "regs": int(row.registers),
        }

    alts = collections.defaultdict(list)
    for ln in open("Other/lineage_bank.jsonl", "r", encoding="utf-8"):
        if not ln.strip():
            continue
        obj = json.loads(ln)
        pid = obj["id"]
        for lin in obj["lineages"]:
            if lin["program"] != best_map[pid]:
                alts[pid].append(lin["program"])

    hard_ids = sorted(
        [pid for pid in puz_map if len(best_map[pid]) >= 60],
        key=lambda k: (-len(best_map[k]) / max(1, len(puz_map[k]["targets"])), -len(best_map[k]), k),
    )
    jobs = []
    for i, pid in enumerate(hard_ids):
        jobs.append((pid, "lns_p34" if i % 2 == 0 else "triwalk_hot"))

    print(f"Local 6-core M42 fleet starting from {best_path}: {len(jobs)} jobs (lns_p34 hot + triwalk_v7 hot), budget={WALL_BUDGET}s", flush=True)

    lock = threading.Lock()
    stats = collections.Counter()
    wins_path = Path("Other/local_m42_wins.jsonl")

    def run_one(idx_job):
        job_idx, (pid, solver) = idx_job
        if time.time() - t0 > WALL_BUDGET:
            return
        pz = puz_map[pid]
        with lock:
            cur_prog = best_map[pid]
            cur_alts = list(alts[pid])
        inp = encode_block(pid, pz, cur_prog, cur_alts)
        seed = 4280000 + job_idx
        if solver == "lns_p34":
            cmd = ["Other/bin/lns_p34", "--time", "120", "--slack", "3", "--pup", "0.04", "--seed", str(seed)]
        else:
            cmd = [
                "Other/bin/triwalk_v7", "--time", "150", "--seed", str(seed),
                "--spare", "36", "--spare-frac", "0.45", "--shrink-every", "256", "--shrink-trials", "2",
                "--pu0", "0.035", "--pu1", "0.00004", "--xover-every", "0", "--cycles", "2",
                "--rb", "0.85", "--deep", "0.45", "--hot", "0.35",
            ]
        try:
            r = subprocess.run(cmd, input=inp, capture_output=True, text=True, timeout=420)
        except Exception:
            with lock:
                stats["err"] += 1
            return
        parsed = parse_results(r.stdout)
        with lock:
            stats["runs"] += 1
            if pid in parsed:
                prog = parsed[pid]
                ok, info = validate_program(pz["starts"], pz["targets"], pz["limit"], pz["regs"], prog)
                if ok and info < len(best_map[pid]):
                    gain = len(best_map[pid]) - info
                    best_map[pid] = prog
                    stats["wins"] += 1
                    stats["gain"] += gain
                    with open(wins_path, "a", encoding="utf-8") as fw:
                        fw.write(json.dumps({"id": pid, "solver": solver, "len": info, "gain": gain, "program": prog}, separators=(",", ":")) + "\n")
                    print(f"[{time.time()-t0:6.1f}s] LOCAL_M42_WIN({solver}) {pid} ({pz['family']}): {info+gain}->{info} (-{gain}) | tot_gain={stats['gain']}", flush=True)
            if stats["runs"] % 12 == 0:
                print(f"[{time.time()-t0:6.1f}s] runs={stats['runs']}/{len(jobs)} wins={stats['wins']} gain={stats['gain']} err={stats['err']}", flush=True)

    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(run_one, enumerate(jobs)))
    print(f"LOCAL_M42_DONE elapsed={time.time()-t0:.1f}s {dict(stats)}", flush=True)


if __name__ == "__main__":
    main()
