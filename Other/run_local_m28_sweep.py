import collections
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
from validator import validate_program

EXE_PATH = "Other/bin/triwalk_pp"
BANK_PATH = Path("Other/lineage_bank.jsonl")
WINS_PATH = Path("Other/local_m28_wins.jsonl")
VARS_PATH = Path("Other/local_m28_variants.jsonl")


def encode_block(pid, starts, targets, limit, regs, prog, alts=None):
    s = ["P", pid, str(len(starts))] + [str(x) for x in starts]
    s += [str(len(targets))] + [str(x) for x in targets]
    s += [str(limit), str(regs), str(len(prog))]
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
            res[pid] = (ln[0], prog)
            k += n + 1
        else:
            k += 1
    return res


def main():
    t0 = time.time()
    puz_df = pd.read_csv("Data/competition/puzzles.csv")
    best_df = pd.read_csv("Model/model26/submission.csv")
    families = json.loads(Path("Data/external/rosswade/families.json").read_text())

    best_map = {row.id: json.loads(row.program) for row in best_df.itertuples()}
    # Apply any previously discovered local wins if shorter
    if WINS_PATH.exists():
        for line in open(WINS_PATH, "r", encoding="utf-8"):
            obj = json.loads(line)
            if obj["id"] in best_map and obj["len"] < len(best_map[obj["id"]]):
                best_map[obj["id"]] = obj["program"]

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

    alts = collections.defaultdict(list)
    if BANK_PATH.exists():
        for line in open(BANK_PATH, "r", encoding="utf-8"):
            obj = json.loads(line)
            pid = obj["id"]
            bl = len(best_map[pid])
            for lin in obj["lineages"]:
                if len(lin["program"]) <= bl + 8 and lin["program"] != best_map[pid]:
                    alts[pid].append(lin["program"])

    # High-yield target subset: multiplicative, mixed, shared with len in [70, 195]
    # Prioritize puzzles with >=2 lineages first, ordered by length ascending (highest prop/s yield)
    eligible = []
    for pid, pz in puz_map.items():
        bl = len(best_map[pid])
        if pz["family"] in ("multiplicative", "mixed", "shared") and 70 <= bl <= 195:
            has_bank = 1 if len(alts[pid]) >= 1 else 0
            fam_prio = {"multiplicative": 0, "mixed": 1, "shared": 2}[pz["family"]]
            eligible.append((-has_bank, fam_prio, bl, pid))
    eligible.sort()
    target_ids = [x[3] for x in eligible]
    print(f"Local high-yield triwalk_v2 sweep: {len(target_ids)} puzzles (mult/mixed/shared, len 70..195), 6 workers, 90s/puzzle", flush=True)

    lock = threading.Lock()
    stats = collections.Counter()

    def run_one(idx_pid):
        idx, pid = idx_pid
        pz = puz_map[pid]
        with lock:
            cur_prog = best_map[pid]
            cur_alts = list(alts[pid])
        seed = 800000 + idx
        secs = 90
        inp = encode_block(pid, pz["starts"], pz["targets"], pz["limit"], pz["regs"], cur_prog, cur_alts)
        cmd = [
            EXE_PATH,
            "--time", str(secs),
            "--seed", str(seed),
            "--pu0", "0.015",
            "--pu1", "0.0001",
            "--cycles", "1",
            "--max-up", "16",
            "--rb", "0.85",
            "--deep", "0.45",
            "--hot", "0.35",
        ]
        try:
            r = subprocess.run(cmd, input=inp, capture_output=True, text=True, timeout=secs * 3 + 90)
        except Exception as exc:
            with lock:
                stats["err"] += 1
            print(f"[err] {pid}: {exc}", flush=True)
            return
        parsed = parse_results(r.stdout)
        with lock:
            stats["runs"] += 1
            if pid in parsed:
                tag, prog = parsed[pid]
                ok, info = validate_program(pz["starts"], pz["targets"], pz["limit"], pz["regs"], prog)
                cell_bytes = len(json.dumps(prog, separators=(",", ":")).encode("utf-8"))
                if ok and cell_bytes <= 131072:
                    if info < len(best_map[pid]):
                        gain = len(best_map[pid]) - info
                        best_map[pid] = prog
                        stats["wins"] += 1
                        stats["gain"] += gain
                        with open(WINS_PATH, "a", encoding="utf-8") as fw:
                            fw.write(json.dumps({"id": pid, "family": pz["family"], "old_len": info + gain, "len": info, "gain": gain, "program": prog}, separators=(",", ":")) + "\n")
                        print(f"[{time.time()-t0:7.1f}s] WIN {pid} ({pz['family']}): -{gain} -> {info} | wins={stats['wins']} gain={stats['gain']}", flush=True)
                    elif info == len(best_map[pid]) and prog != best_map[pid]:
                        alts[pid].append(prog)
                        if len(alts[pid]) > 10:
                            alts[pid] = alts[pid][-10:]
                        with open(VARS_PATH, "a", encoding="utf-8") as fv:
                            fv.write(json.dumps({"id": pid, "len": info, "program": prog}, separators=(",", ":")) + "\n")
                else:
                    stats["invalid"] += 1
            if stats["runs"] % 24 == 0:
                print(f"[{time.time()-t0:7.1f}s] progress {stats['runs']}/{len(target_ids)} wins={stats['wins']} gain={stats['gain']} err={stats['err']}", flush=True)

    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(run_one, enumerate(target_ids)))

    print(f"Done in {time.time()-t0:.1f}s: runs={stats['runs']} wins={stats['wins']} gain={stats['gain']} err={stats['err']}", flush=True)


if __name__ == "__main__":
    main()
