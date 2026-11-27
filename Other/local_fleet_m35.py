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

WALL_BUDGET = 5400.0  # 90 minutes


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
    best_df = pd.read_csv("Model/model35/submission.csv").set_index("id")
    families = json.loads(Path("Data/external/rosswade/families.json").read_text())
    fresh_obj = json.loads(Path("Other/m35_fresh_ids.json").read_text())
    m34_n = fresh_obj.get("m35_changed_count", fresh_obj.get("m34_changed_count", 0))
    fresh_rank = {pid: i for i, pid in enumerate(fresh_obj["ids"])}

    best_map = {pid: json.loads(best_df.loc[pid, "program"]) for pid in puz_df.index}
    alts_map = collections.defaultdict(list)
    for ln in open("Other/lineages_m35_diverse.jsonl", "r", encoding="utf-8"):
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
        frank = fresh_rank.get(pid, 9999)
        if frank < m34_n or fam in ("multiplicative", "mixed"):
            if bl >= 45:
                targets_order.append((0 if frank < m34_n else (1 if frank < 9999 else 2), fam != "multiplicative", bl, pid))
    targets_order.sort()

    jobs = []
    for idx, (_, _, _, pid) in enumerate(targets_order):
        jobs.append((pid, "v6", 150, 3570000 + idx * 2))
        jobs.append((pid, "lns", 90, 3570001 + idx * 2))

    wins_path = Path("Other/local_m35_wins.jsonl")
    vars_path = Path("Other/local_m35_variants.jsonl")
    lock = threading.Lock()
    stats = collections.Counter()

    print(f"Local 4-core M35 fleet starting: {len(jobs)} jobs (triwalk_v6 + lns_p34), budget={WALL_BUDGET}s", flush=True)

    def run_one(job):
        pid, kind, secs, seed = job
        if time.time() - t0 > WALL_BUDGET:
            return
        pm = puz_meta[pid]
        with lock:
            cur_prog = best_map[pid]
            cur_alts = list(alts_map[pid])
        inp = encode_block(pid, pm["starts"], pm["targets"], pm["limit"], pm["regs"], cur_prog, cur_alts)
        if kind == "v6":
            cmd = ["Other/bin/triwalk_v6", "--time", str(secs), "--seed", str(seed),
                   "--spare", "28", "--spare-frac", "0.40", "--shrink-every", "256", "--shrink-trials", "2",
                   "--pu0", "0.018", "--pu1", "0.00004", "--xover-every", "0", "--cycles", "2",
                   "--rb", "0.85", "--deep", "0.45", "--hot", "0.35"]
        else:
            cmd = ["Other/bin/lns_p34", "--time", str(secs), "--seed", str(seed), "--slack", "2", "--pup", "0.02"]
        try:
            r = subprocess.run(cmd, input=inp, capture_output=True, text=True, timeout=secs * 3 + 90)
        except Exception:
            with lock:
                stats["err"] += 1
            return
        parsed = parse_results(r.stdout)
        with lock:
            stats["runs"] += 1
            if pid in parsed:
                prog = parsed[pid]
                ok, info = validate_program(pm["starts"], pm["targets"], pm["limit"], pm["regs"], prog)
                if ok:
                    old_len = len(best_map[pid])
                    if info < old_len:
                        gain = old_len - info
                        best_map[pid] = prog
                        stats["wins"] += 1
                        stats["gain"] += gain
                        rec = {"id": pid, "engine": kind, "family": pm["family"], "old_len": old_len, "len": info, "gain": gain, "program": prog}
                        with open(wins_path, "a", encoding="utf-8") as fw:
                            fw.write(json.dumps(rec, separators=(",", ":")) + "\n")
                        print(f"[{time.time()-t0:6.1f}s] LOCAL_M35_WIN({kind}) {pid} ({pm['family']}): {old_len}->{info} (-{gain}) | tot_gain={stats['gain']}", flush=True)
                    elif info == old_len and prog != best_map[pid]:
                        alts_map[pid].append(prog)
                        rec = {"id": pid, "engine": kind, "len": info, "program": prog}
                        with open(vars_path, "a", encoding="utf-8") as fv:
                            fv.write(json.dumps(rec, separators=(",", ":")) + "\n")
            if stats["runs"] % 8 == 0:
                print(f"[{time.time()-t0:6.1f}s] runs={stats['runs']}/{len(jobs)} wins={stats['wins']} gain={stats['gain']} err={stats['err']}", flush=True)

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(run_one, jobs))

    print(f"LOCAL_M35_DONE elapsed={time.time()-t0:.1f}s {dict(stats)}", flush=True)


if __name__ == "__main__":
    main()
