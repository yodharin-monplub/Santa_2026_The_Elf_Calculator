import argparse
import collections
import csv
import json
import random
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, "Other")
from validator import validate_program, validate_submission

CFGS = [
    "--pu0 0.025 --pu1 0.0005 --cycles 2 --rb 0.85 --deep 0.45 --hot 0.35",
    "--pu0 0.015 --pu1 0.0002 --cycles 3 --rb 0.85 --deep 0.50 --hot 0.50",
    "--pu0 0.030 --pu1 0.0008 --cycles 2 --rb 0.80 --deep 0.35 --hot 0.25 --big 0.15",
    "--T 0.22 --cap 2 --reset 15 --rb 0.85 --deep 0.45 --hot 0.40",
]


def encode_block(pid, starts, targets, limit, regs, prog, alts=None):
    s = ["P", pid, str(len(starts))] + [str(x) for x in starts]
    s += [str(len(targets))] + [str(x) for x in targets]
    s += [str(limit), str(regs), str(len(prog))]
    lines = [" ".join(s)] + [f"{op} {i} {j} {d}" for op, i, j, d in prog]
    if alts:
        for ap in alts[:6]:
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
            res[pid] = (ln[0], prog)
            k += n + 1
        else:
            k += 1
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Model/model19/submission.csv")
    ap.add_argument("--extra-wins", nargs="*", default=["Other/ab_wins.jsonl", "Model/model21/wins.jsonl"])
    ap.add_argument("--out", default="Model/model20/submission.csv")
    ap.add_argument("--lineages", default="Other/lineage_bank.jsonl")
    ap.add_argument("--archive", default="Other/variant_archive.jsonl")
    ap.add_argument("--secs", type=float, default=60.0)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--budget", type=float, default=1400.0)
    ap.add_argument("--families", default="mixed,multiplicative,independent,shared")
    ap.add_argument("--min-len", type=int, default=25)
    ap.add_argument("--max-len", type=int, default=9999)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    puz_df = pd.read_csv("Data/competition/puzzles.csv")
    sub_df = pd.read_csv(args.base)
    families = json.loads(Path("Data/external/rosswade/families.json").read_text())

    best_map = {row.id: json.loads(row.program) for row in sub_df.itertuples()}
    puz_map = {}
    for row in puz_df.itertuples():
        puz_map[row.id] = {
            "id": row.id,
            "family": families.get(row.id, "unknown"),
            "starts": json.loads(row.starting_values),
            "targets": json.loads(row.targets),
            "limit": int(row.value_limit),
            "regs": int(row.registers),
        }

    # Merge any extra wins safely
    for wp in args.extra_wins:
        p = Path(wp)
        if not p.exists():
            continue
        for line in open(p, "r", encoding="utf-8"):
            obj = json.loads(line)
            pid = obj["id"]
            prog = obj["program"]
            pz = puz_map[pid]
            ok, info = validate_program(pz["starts"], pz["targets"], pz["limit"], pz["regs"], prog)
            if ok and info < len(best_map[pid]):
                best_map[pid] = prog

    alts = collections.defaultdict(list)
    if Path(args.lineages).exists():
        for line in open(args.lineages, "r", encoding="utf-8"):
            obj = json.loads(line)
            pid = obj["id"]
            for lin in obj["lineages"]:
                if lin["program"] != best_map[pid]:
                    alts[pid].append(lin["program"])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def write_sub():
        tmp = str(out_path) + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "program"])
            for row in puz_df.itertuples():
                cell = json.dumps(best_map[row.id], separators=(",", ":"))
                w.writerow([row.id, cell])
        Path(tmp).replace(out_path)

    write_sub()
    start_total = sum(len(v) for v in best_map.values())
    print(f"Initial total: {start_total}", flush=True)

    allowed_fams = set(args.families.split(","))
    roi_rank = {"mixed": 0, "multiplicative": 1, "shared": 2, "independent": 3, "small": 4}
    queue = []
    for pid, pz in puz_map.items():
        L = len(best_map[pid])
        if pz["family"] in allowed_fams and args.min_len <= L <= args.max_len:
            queue.append((roi_rank.get(pz["family"], 5), -len(alts[pid]), random.Random(args.seed ^ hash(pid)).random(), pid))
    queue.sort()
    job_ids = [x[3] for x in queue]
    print(f"Queued {len(job_ids)} puzzles (budget={args.budget}s, secs={args.secs}s, jobs={args.jobs})", flush=True)

    lock = threading.Lock()
    t0 = time.time()
    stats = collections.Counter()
    fam_gains = collections.Counter()

    def worker(pid):
        if time.time() - t0 > args.budget:
            return
        pz = puz_map[pid]
        with lock:
            cur_prog = best_map[pid]
            cur_alts = list(alts[pid])
        cfg = random.choice(CFGS)
        seed = random.randrange(1, 10**9)
        inp = encode_block(pid, pz["starts"], pz["targets"], pz["limit"], pz["regs"], cur_prog, cur_alts)
        cmd = ["Other/bin/triwalk_pp", "--time", str(args.secs), "--seed", str(seed)] + cfg.split()
        try:
            res = subprocess.run(cmd, input=inp, capture_output=True, text=True, timeout=args.secs * 3 + 60)
        except Exception:
            with lock:
                stats["errors"] += 1
            return
        parsed = parse_results(res.stdout)
        with lock:
            stats["runs"] += 1
            if pid in parsed:
                tag, prog = parsed[pid]
                ok, info = validate_program(pz["starts"], pz["targets"], pz["limit"], pz["regs"], prog)
                if ok:
                    if info < len(best_map[pid]):
                        gain = len(best_map[pid]) - info
                        best_map[pid] = prog
                        stats["improved"] += 1
                        stats["gain"] += gain
                        fam_gains[pz["family"]] += gain
                        write_sub()
                        tot = sum(len(v) for v in best_map.values())
                        print(f"[{time.time()-t0:6.1f}s] WIN {pid} ({pz['family']}): {len(cur_prog)}->{info} (-{gain}) | total={tot}", flush=True)
                    elif info == len(best_map[pid]) and prog != best_map[pid]:
                        alts[pid].append(prog)
                        if len(alts[pid]) > 8:
                            alts[pid] = alts[pid][-8:]
                        with open(args.archive, "a", encoding="utf-8") as fa:
                            fa.write(json.dumps({"id": pid, "len": info, "program": prog}, separators=(",", ":")) + "\n")
                else:
                    stats["invalid"] += 1
            if stats["runs"] % 24 == 0:
                tot = sum(len(v) for v in best_map.values())
                print(f"[{time.time()-t0:6.1f}s] progress runs={stats['runs']}/{len(job_ids)} improved={stats['improved']} gain={stats['gain']} total={tot}", flush=True)

    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        list(ex.map(worker, job_ids))

    write_sub()
    end_total = sum(len(v) for v in best_map.values())
    print(f"\nSweep finished in {time.time()-t0:.1f}s: {start_total} -> {end_total} (saved {start_total - end_total})")
    print(f"Stats: {dict(stats)}, Family gains: {dict(fam_gains)}")
    ok, msg, val_score = validate_submission("Data/competition/puzzles.csv", str(out_path))
    print(f"Final validator check: ok={ok}, msg={msg}, score={val_score}")


if __name__ == "__main__":
    main()
