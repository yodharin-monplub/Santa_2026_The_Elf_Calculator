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

# Fast & wide Rudolph configs (WIDTH ALPHA N_DONE N_RECENT SMALL_BITS SMALL_N HEAD RR_ROUNDS PAIR_ROUNDS PROD_K GROW SLACK)
CONFIGS = [
    ("20", "0.18", "64", "84", "16", "40", "0", "2", "2", "0", "4", "2"),
    ("24", "0.16", "72", "90", "16", "44", "1", "3", "2", "0", "4", "3"),
    ("24", "0.22", "72", "90", "18", "48", "0", "2", "2", "0", "4", "2"),
]


def encode_lns(pid, p, prog):
    s = ["P", pid, str(len(p["starts"]))] + [str(x) for x in p["starts"]]
    s += [str(len(p["targets"]))] + [str(x) for x in p["targets"]]
    s += [str(p["limit"]), str(p["regs"]), str(len(prog))]
    return "\n".join([" ".join(s)] + [f"{op} {i} {j} {d}" for op, i, j, d in prog]) + "\n"


def parse_lns(text):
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
            return prog
        k += 1
    return None


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit-puzzles", type=int, default=286)
    ap.add_argument("--budget", type=float, default=1800.0)
    args = ap.parse_args()

    t0 = time.time()
    puz_df = pd.read_csv("Data/competition/puzzles.csv").set_index("id")
    m40_df = pd.read_csv("Model/model40/submission.csv").set_index("id")
    cf_hubs = json.loads(Path("Other/cf_hubs.json").read_text())

    # Collect puzzles with strictly missing CF hubs (in_m40 == False, n_targets >= 4)
    cands = []
    for pid, info in cf_hubs.items():
        if pid not in puz_df.index:
            continue
        missing = [h for h in info.get("hubs", []) if not h.get("in_m40", True) and h.get("n_targets", 0) >= 4]
        if not missing:
            continue
        missing.sort(key=lambda h: (-h["n_targets"], h.get("max_abs_res", 10**18)))
        fam = info.get("family", "unknown")
        m40_len = len(json.loads(m40_df.loc[pid, "program"]))
        # Prioritize mixed & shared with highest missing hub coverage and length
        fam_prio = 0 if fam in ("mixed", "shared") else (1 if fam == "multiplicative" else 2)
        cands.append((fam_prio, -missing[0]["n_targets"], -m40_len, pid, fam, m40_len, missing[:3]))

    cands.sort()
    cands = cands[:args.limit_puzzles]
    print(f"CF-Hub-Seeded Rudolph targeting {len(cands)} puzzles with missing CF hubs, workers={args.workers}", flush=True)

    best_len = {x[3]: x[5] for x in cands}
    lock = threading.Lock()
    stats = collections.Counter()
    wins_path = Path("Other/cf_hub_m41_wins.jsonl")
    basins_path = Path("Other/cf_hub_m41_basins.jsonl")

    def run_puzzle(item):
        _, _, _, pid, fam, _, missing = item
        if time.time() - t0 > args.budget:
            return
        row = puz_df.loc[pid]
        starts = json.loads(row.starting_values)
        real_targets = json.loads(row.targets)
        limit = int(row.value_limit)
        regs = int(row.registers)
        p = {"starts": starts, "targets": real_targets, "limit": limit, "regs": regs}

        # Build hub-injection variants: [H0], [H0, H1], and [H0] with different configs
        hub_sets = [[int(missing[0]["H"])]]
        if len(missing) >= 2 and int(missing[1]["H"]) != int(missing[0]["H"]):
            hub_sets.append([int(missing[0]["H"]), int(missing[1]["H"])])

        best_local = None
        for hs in hub_sets:
            aug_targets = sorted(set(real_targets) | {h for h in hs if 1 <= h <= limit})
            line = f"{pid} {limit} {len(starts)} {len(aug_targets)} " + \
                   " ".join(str(x) for x in starts) + " " + " ".join(str(x) for x in aug_targets) + "\n"
            for ci, cfg in enumerate(CONFIGS[:2] if len(hs) == 1 else CONFIGS[:1]):
                if time.time() - t0 > args.budget:
                    break
                try:
                    r = subprocess.run(["Other/bin/rudolph"] + list(cfg), input=line, capture_output=True, text=True, timeout=90)
                except Exception:
                    with lock:
                        stats["err"] += 1
                    continue
                out = r.stdout.strip()
                if not out or " " not in out:
                    continue
                try:
                    prog = json.loads(out.split(" ", 1)[1])
                except Exception:
                    continue
                ok, plen = validate_program(starts, real_targets, limit, regs, prog)
                if not ok:
                    continue
                if best_local is None or plen < len(best_local):
                    best_local = prog

        if best_local is not None:
            # Quick 12s prv_lns polish on the hub-seeded basin (removes unused pseudo-target overhead!)
            cur = best_len[pid]
            if len(best_local) <= cur + 8:
                try:
                    rl = subprocess.run(
                        ["Other/bin/prv_lns", "--time", "12", "--deep", "1", "--eq", "0.35", "--seed", str(41000 + abs(hash(pid)) % 10000)],
                        input=encode_lns(pid, p, best_local),
                        capture_output=True,
                        text=True,
                        timeout=45,
                    )
                    pol = parse_lns(rl.stdout)
                    if pol is not None:
                        ok2, plen2 = validate_program(starts, real_targets, limit, regs, pol)
                        if ok2 and plen2 < len(best_local):
                            best_local = pol
                except Exception:
                    pass

            with lock:
                stats["runs"] += 1
                plen = len(best_local)
                cur = best_len[pid]
                if plen < cur:
                    gain = cur - plen
                    best_len[pid] = plen
                    stats["wins"] += 1
                    stats["gain"] += gain
                    with open(wins_path, "a", encoding="utf-8") as fw:
                        fw.write(json.dumps({"id": pid, "family": fam, "old_len": cur, "len": plen, "gain": gain, "hubs": [h["H"] for h in missing[:2]], "program": best_local}, separators=(",", ":")) + "\n")
                    print(f"[{time.time()-t0:6.1f}s] CF_HUB_WIN {pid} ({fam}): {cur}->{plen} (-{gain}) H={missing[0]['H']} | tot_gain={stats['gain']}", flush=True)
                if plen <= cur + 10:
                    stats["basins"] += 1
                    with open(basins_path, "a", encoding="utf-8") as fb:
                        fb.write(json.dumps({"id": pid, "len": plen, "program": best_local}, separators=(",", ":")) + "\n")
                if stats["runs"] % 15 == 0:
                    print(f"[{time.time()-t0:6.1f}s] cf_runs={stats['runs']}/{len(cands)} wins={stats['wins']} gain={stats['gain']} basins={stats['basins']}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(run_puzzle, cands))
    print(f"CF_HUB_DONE elapsed={time.time()-t0:.1f}s {dict(stats)}", flush=True)


if __name__ == "__main__":
    main()
