import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, "Other")
from validator import validate_program


def encode_block(pid, starts, targets, limit, regs, prog):
    s = ["P", pid, str(len(starts))] + [str(x) for x in starts]
    s += [str(len(targets))] + [str(x) for x in targets]
    s += [str(limit), str(regs), str(len(prog))]
    return " ".join(s) + "\n" + "\n".join(f"{op} {i} {j} {d}" for op, i, j, d in prog) + "\n"


def parse_results(text):
    res = {}
    lines = text.splitlines()
    k = 0
    while k < len(lines):
        ln = lines[k].split()
        if ln and ln[0] == "R":
            pid, n = ln[1], int(ln[2])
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
    puz_df = pd.read_csv("Data/competition/puzzles.csv")
    m24_df = pd.read_csv("Model/model24/submission.csv").set_index("id")
    families = json.loads(Path("Data/external/rosswade/families.json").read_text())

    by_fam = {"independent": [], "mixed": [], "shared": [], "multiplicative": []}
    for row in puz_df.itertuples():
        fam = families.get(row.id, "unknown")
        if fam not in by_fam:
            continue
        prog = json.loads(m24_df.loc[row.id, "program"])
        by_fam[fam].append({
            "id": row.id,
            "family": fam,
            "starts": json.loads(row.starting_values),
            "targets": json.loads(row.targets),
            "limit": int(row.value_limit),
            "regs": int(row.registers),
            "prog": prog,
            "len": len(prog),
        })

    picked = []
    for fam in ["independent", "mixed", "shared", "multiplicative"]:
        arr = sorted(by_fam[fam], key=lambda x: -x["len"])
        picked.extend(arr[:16])

    print(f"Running subdag_opt pilot (45s/puzzle) across {len(picked)} hard puzzles (8 workers)...", flush=True)
    t0 = time.time()

    def run_one(idx_pz):
        idx, pz = idx_pz
        inp = encode_block(pz["id"], pz["starts"], pz["targets"], pz["limit"], pz["regs"], pz["prog"])
        r = subprocess.run(
            ["Other/bin/subdag_opt", "--time", "45", "--seed", str(1000 + idx * 17)],
            input=inp,
            capture_output=True,
            text=True,
            timeout=120,
        )
        parsed = parse_results(r.stdout)
        win = None
        if pz["id"] in parsed:
            cand = parsed[pz["id"]]
            ok, info = validate_program(pz["starts"], pz["targets"], pz["limit"], pz["regs"], cand)
            if ok and info < pz["len"] and len(json.dumps(cand, separators=(",", ":")).encode("utf-8")) <= 131072:
                win = {"id": pz["id"], "family": pz["family"], "old_len": pz["len"], "new_len": info, "program": cand}
        return pz, win, r.stderr.strip()

    wins = []
    stats_by_fam = {f: {"n": 0, "wins": 0, "saved": 0} for f in by_fam}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for pz, win, err in ex.map(run_one, enumerate(picked)):
            stats_by_fam[pz["family"]]["n"] += 1
            if win:
                wins.append(win)
                stats_by_fam[pz["family"]]["wins"] += 1
                stats_by_fam[pz["family"]]["saved"] += win["old_len"] - win["new_len"]
                print(f"  WIN {win['id']} ({win['family']}): {win['old_len']} -> {win['new_len']} (-{win['old_len']-win['new_len']}) | {err}", flush=True)
            else:
                print(f"  {pz['id']} ({pz['family']:14s}): {pz['len']:3d} | {err}", flush=True)

    dt = time.time() - t0
    if wins:
        with open("Other/m25a_wins.jsonl", "w", encoding="utf-8") as f:
            for w in wins:
                f.write(json.dumps(w, separators=(",", ":")) + "\n")
    print(f"\nsubdag_opt 64-puzzle pilot complete in {dt:.1f}s | total wins={len(wins)} saved={sum(w['old_len']-w['new_len'] for w in wins)}", flush=True)
    for fam, d in stats_by_fam.items():
        print(f"  {fam:15s}: n={d['n']} wins={d['wins']} saved={d['saved']}")


if __name__ == "__main__":
    main()
