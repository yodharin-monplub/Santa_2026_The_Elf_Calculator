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

WALL_BUDGET = 5400.0


def encode_block(pid, starts, targets, limit, regs, prog, alts):
    s = ["P", pid, str(len(starts))] + [str(x) for x in starts]
    s += [str(len(targets))] + [str(x) for x in targets]
    s += [str(limit), str(regs), str(len(prog))]
    lines = [" ".join(s)] + [f"{op} {i} {j} {d}" for op, i, j, d in prog]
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
    puz_df = pd.read_csv("Data/competition/puzzles.csv").set_index("id")
    best_path = Path("Model/model38/submission.csv") if Path("Model/model38/submission.csv").exists() else Path("Model/model37/submission.csv")
    best_df = pd.read_csv(best_path).set_index("id")
    families = json.loads(Path("Data/external/rosswade/families.json").read_text())
    triage_df = pd.read_csv(
        "Data/external/kernels_p17/b05204047elias__santa-2026-where-3-000-steps-hide-127-345/triage_priorities.csv"
    )
    triage_rank = {r.id: r.rank for r in triage_df.itertuples()}

    best_map = {pid: json.loads(best_df.loc[pid, "program"]) for pid in puz_df.index}
    alts_map = collections.defaultdict(list)
    for ln in open("Other/lineage_bank.jsonl", "r", encoding="utf-8"):
        if not ln.strip():
            continue
        obj = json.loads(ln)
        pid = obj["id"]
        for lin in obj["lineages"]:
            if lin["program"] != best_map[pid]:
                alts_map[pid].append(lin["program"])

    puz_meta = {}
    targets_order = []
    for pid, row in puz_df.iterrows():
        fam = families.get(pid, "unknown")
        bl = len(best_map[pid])
        puz_meta[pid] = {
            "id": pid,
            "family": fam,
            "starts": json.loads(row["starting_values"]),
            "targets": json.loads(row["targets"]),
            "limit": int(row["value_limit"]),
            "regs": int(row["registers"]),
        }
        if bl >= 30:
            targets_order.append((triage_rank.get(pid, 9999), -bl, pid))
    targets_order.sort()

    jobs = []
    for idx, (_, _, pid) in enumerate(targets_order):
        jobs.append((idx, pid, "triwalk"))
        jobs.append((idx, pid, "lns"))

    print(f"Local 6-core M38 fleet starting from {best_path}: {len(jobs)} jobs (triwalk_v7 + lns_p34), budget={WALL_BUDGET}s", flush=True)
    lock = threading.Lock()
    stats = collections.Counter()
    wins_path = Path("Other/local_m38_wins.jsonl")

    def run_job(job_idx, tup):
        _, pid, mode = tup
        if time.time() - t0 > WALL_BUDGET:
            return
        m = puz_meta[pid]
        with lock:
            cur_prog = best_map[pid]
            alts = list(alts_map[pid])
        inp = encode_block(pid, m["starts"], m["targets"], m["limit"], m["regs"], cur_prog, alts)
        seed = 3880000 + job_idx
        if mode == "triwalk":
            cmd = [
                "Other/bin/triwalk_v7", "--time", "150", "--seed", str(seed),
                "--spare", "24", "--spare-frac", "0.35", "--shrink-every", "256", "--shrink-trials", "2",
                "--pu0", "0.015", "--pu1", "0.00004", "--xover-every", "0", "--cycles", "2", "--rb", "0.85", "--deep", "0.45", "--hot", "0.35",
            ]
        else:
            cmd = ["Other/bin/lns_p34", "--time", "90", "--seed", str(seed)]
        try:
            r = subprocess.run(cmd, input=inp, capture_output=True, text=True, timeout=300)
        except Exception:
            with lock:
                stats["err"] += 1
            return
        parsed = parse_results(r.stdout)
        with lock:
            stats["runs"] += 1
            if pid in parsed:
                prog = parsed[pid]
                ok, info = validate_program(m["starts"], m["targets"], m["limit"], m["regs"], prog)
                if ok and info < len(best_map[pid]):
                    gain = len(best_map[pid]) - info
                    best_map[pid] = prog
                    stats["wins"] += 1
                    stats["gain"] += gain
                    rec = {"id": pid, "family": m["family"], "mode": mode, "len": info, "gain": gain, "program": prog}
                    with open(wins_path, "a", encoding="utf-8") as fw:
                        fw.write(json.dumps(rec, separators=(",", ":")) + "\n")
                    print(f"[{time.time()-t0:6.1f}s] LOCAL_M38_WIN({mode}) {pid} ({m['family']}): {info+gain}->{info} (-{gain}) | tot_gain={stats['gain']}", flush=True)
            if stats["runs"] % 12 == 0:
                print(f"[{time.time()-t0:6.1f}s] runs={stats['runs']}/{len(jobs)} wins={stats['wins']} gain={stats['gain']} err={stats['err']}", flush=True)

    with ThreadPoolExecutor(max_workers=6) as ex:
        for i, j in enumerate(jobs):
            ex.submit(run_job, i, j)

    print(f"LOCAL_M38_DONE elapsed={time.time()-t0:.1f}s {dict(stats)}", flush=True)


if __name__ == "__main__":
    main()
