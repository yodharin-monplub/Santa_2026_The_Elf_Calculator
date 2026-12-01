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

# Diverse Rudolph cold-start configs (WIDTH ALPHA N_DONE N_RECENT SMALL_BITS SMALL_N HEAD RR_ROUNDS PAIR_ROUNDS PROD_K GROW SLACK)
CONFIGS = [
    ("24", "0.18", "60", "80", "16", "40", "0", "3", "3", "0", "4", "3"),
    ("24", "0.18", "60", "80", "16", "40", "1", "3", "3", "0", "4", "3"),
    ("24", "0.18", "60", "80", "16", "40", "2", "3", "3", "0", "4", "3"),
    ("24", "0.18", "60", "80", "16", "40", "4", "3", "3", "0", "4", "3"),
    ("24", "0.14", "72", "88", "16", "40", "0", "3", "3", "0", "4", "3"),
    ("24", "0.22", "72", "88", "18", "48", "1", "3", "3", "0", "4", "3"),
    ("32", "0.18", "72", "96", "16", "48", "0", "3", "3", "0", "4", "3"),
    ("20", "0.26", "60", "80", "14", "36", "3", "3", "3", "0", "4", "3"),
]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-puzzles", type=int, default=80)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--budget", type=float, default=2400.0)
    args = ap.parse_args()

    t0 = time.time()
    puz_df = pd.read_csv("Data/competition/puzzles.csv").set_index("id")
    m40_df = pd.read_csv("Model/model40/submission.csv").set_index("id")
    m39_df = pd.read_csv("Model/model39/submission.csv").set_index("id")
    fams = json.loads(Path("Data/external/rosswade/families.json").read_text())

    # Sitting-duck priority: unchanged from M39 in mixed/independent/shared first, then highest ops/tgt
    cands = []
    for pid in puz_df.index:
        fam = fams.get(pid, "unknown")
        p40 = json.loads(m40_df.loc[pid, "program"])
        p39 = json.loads(m39_df.loc[pid, "program"])
        unchanged = 1 if len(p40) == len(p39) else 0
        tcnt = len(json.loads(puz_df.loc[pid, "targets"]))
        if fam in ("mixed", "independent", "shared") and len(p40) >= 80:
            prio = 0 if (unchanged and fam in ("mixed", "independent")) else (1 if unchanged else 2)
            cands.append((prio, -len(p40) / max(1, tcnt), -len(p40), pid))
    cands.sort()
    target_pids = [x[3] for x in cands[:args.limit_puzzles]]

    best_len = {pid: len(json.loads(m40_df.loc[pid, "program"])) for pid in target_pids}
    puz_map = {}
    for pid in target_pids:
        row = puz_df.loc[pid]
        starts = json.loads(row.starting_values)
        targets = sorted(json.loads(row.targets))
        puz_map[pid] = {
            "starts": starts,
            "targets": targets,
            "limit": int(row.value_limit),
            "regs": int(row.registers),
            "family": fams.get(pid, "unknown"),
        }

    jobs = [(pid, ci, cfg) for pid in target_pids for ci, cfg in enumerate(CONFIGS)]
    print(f"Rudolph cold-start sweep: {len(target_pids)} puzzles x {len(CONFIGS)} configs = {len(jobs)} jobs, workers={args.workers}", flush=True)

    lock = threading.Lock()
    stats = collections.Counter()
    wins_path = Path("Other/rudolph_m41_wins.jsonl")
    basins_path = Path("Other/rudolph_m41_basins.jsonl")

    def run_one(job):
        pid, ci, cfg = job
        if time.time() - t0 > args.budget:
            return
        p = puz_map[pid]
        line = f"{pid} {p['limit']} {len(p['starts'])} {len(p['targets'])} " + \
               " ".join(str(x) for x in p["starts"]) + " " + " ".join(str(x) for x in p["targets"]) + "\n"
        try:
            r = subprocess.run(["Other/bin/rudolph"] + list(cfg), input=line, capture_output=True, text=True, timeout=180)
        except Exception:
            with lock:
                stats["err"] += 1
            return
        out = r.stdout.strip()
        if not out:
            return
        parts = out.split(" ", 1)
        if len(parts) != 2:
            return
        try:
            prog = json.loads(parts[1])
        except Exception:
            return
        ok, info = validate_program(p["starts"], p["targets"], p["limit"], p["regs"], prog)
        with lock:
            stats["runs"] += 1
            if ok:
                cur = best_len[pid]
                if info < cur:
                    gain = cur - info
                    best_len[pid] = info
                    stats["wins"] += 1
                    stats["gain"] += gain
                    with open(wins_path, "a", encoding="utf-8") as fw:
                        fw.write(json.dumps({"id": pid, "family": p["family"], "cfg": ci, "old_len": cur, "len": info, "gain": gain, "program": prog}, separators=(",", ":")) + "\n")
                    print(f"[{time.time()-t0:6.1f}s] RUDOLPH_WIN {pid} ({p['family']}): {cur}->{info} (-{gain}) cfg={ci} | tot_gain={stats['gain']}", flush=True)
                if info <= cur + 12:
                    stats["basins"] += 1
                    with open(basins_path, "a", encoding="utf-8") as fb:
                        fb.write(json.dumps({"id": pid, "cfg": ci, "len": info, "program": prog}, separators=(",", ":")) + "\n")
            if stats["runs"] % 20 == 0:
                print(f"[{time.time()-t0:6.1f}s] runs={stats['runs']}/{len(jobs)} wins={stats['wins']} gain={stats['gain']} basins={stats['basins']} err={stats['err']}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(run_one, jobs))
    print(f"RUDOLPH_DONE elapsed={time.time()-t0:.1f}s {dict(stats)}", flush=True)


if __name__ == "__main__":
    main()
