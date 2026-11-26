import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, "Other")
from validator import validate_program

OPF = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b, "/": lambda a, b: a // b}


def replay_vals(starts, limit, nreg, prog):
    regs = list(starts) + [None] * (nreg - len(starts))
    vals = []
    for op, i, j, d in prog:
        v = OPF[op](regs[i], regs[j])
        regs[d] = v
        vals.append(v)
    return vals


def compile_program_from_dag(starts, nreg, ops_list):
    n_start = len(starts)
    n_nodes = n_start + len(ops_list)
    last_use = [-1] * n_nodes
    for idx, (_, _, a, b) in enumerate(ops_list):
        last_use[a] = max(last_use[a], n_start + idx)
        last_use[b] = max(last_use[b], n_start + idx)
    reg_of = [-1] * n_nodes
    busy = [False] * nreg
    for i in range(n_start):
        reg_of[i] = i
        if last_use[i] >= 0:
            busy[i] = True
    prog = []
    for idx, (_, op, a, b) in enumerate(ops_list):
        step = n_start + idx
        ra, rb = reg_of[a], reg_of[b]
        if ra < 0 or rb < 0:
            return None
        if last_use[a] == step:
            busy[ra] = False
        if last_use[b] == step:
            busy[rb] = False
        dest = next((r for r in range(nreg) if not busy[r]), None)
        if dest is None:
            return None
        prog.append([op, ra, rb, dest])
        reg_of[step] = dest
        if last_use[step] > step:
            busy[dest] = True
    return prog


def main():
    puz_df = pd.read_csv("Data/competition/puzzles.csv")
    m26_df = pd.read_csv("Model/model26/submission.csv").set_index("id")
    families = json.loads(Path("Data/external/rosswade/families.json").read_text())

    cands = []
    prio_rank = {"mixed": 0, "shared": 1, "multiplicative": 2, "independent": 3, "small": 4}
    for row in puz_df.itertuples():
        pid = row.id
        fam = families.get(pid, "unknown")
        prog = json.loads(m26_df.loc[pid, "program"])
        if 80 <= len(prog) <= 165:
            cands.append({
                "id": pid,
                "family": fam,
                "starts": json.loads(row.starting_values),
                "targets": json.loads(row.targets),
                "limit": int(row.value_limit),
                "regs": int(row.registers),
                "prog": prog,
                "len": len(prog),
            })

    cands.sort(key=lambda x: (prio_rank.get(x["family"], 5), -x["len"], x["id"]))
    picked = cands[:64]
    print(f"Piloting hboyang cone_lns (30s/puzzle) across {len(picked)} medium/hard puzzles (80..165 steps, 8 workers)...", flush=True)
    t0 = time.time()

    def run_one(idx_pz):
        idx, pz = idx_pz
        vals = replay_vals(pz["starts"], pz["limit"], pz["regs"], pz["prog"])
        inp = (
            f"{pz['id']} {len(pz['starts'])} " + " ".join(map(str, pz["starts"]))
            + f" {len(pz['targets'])} " + " ".join(map(str, pz["targets"]))
            + f" {pz['limit']} {len(vals)} " + " ".join(map(str, vals)) + "\n"
        )
        r = subprocess.run(
            ["Other/bin/cone_lns", "30", str(500 + idx * 13)],
            input=inp,
            capture_output=True,
            text=True,
            timeout=90,
        )
        win = None
        for line in r.stdout.strip().splitlines():
            toks = line.split()
            if not toks or toks[0] != pz["id"]:
                continue
            count = int(toks[1])
            ops_list = [(int(toks[2 + 4 * k]), toks[3 + 4 * k], int(toks[4 + 4 * k]), int(toks[5 + 4 * k])) for k in range(count)]
            cand = compile_program_from_dag(pz["starts"], pz["regs"], ops_list)
            if cand is not None:
                ok, info = validate_program(pz["starts"], pz["targets"], pz["limit"], pz["regs"], cand)
                if ok and info < pz["len"] and len(json.dumps(cand, separators=(",", ":")).encode("utf-8")) <= 131072:
                    win = {"id": pz["id"], "family": pz["family"], "old_len": pz["len"], "new_len": info, "program": cand}
        return pz, win, r.stderr.strip().splitlines()[-1] if r.stderr.strip() else ""

    wins = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for pz, win, err in ex.map(run_one, enumerate(picked)):
            if win:
                wins.append(win)
                print(f"  WIN {win['id']} ({win['family']}): {win['old_len']} -> {win['new_len']} (-{win['old_len']-win['new_len']}) | {err}", flush=True)
            else:
                print(f"  {pz['id']} ({pz['family']:14s}): {pz['len']:3d} | {err}", flush=True)

    dt = time.time() - t0
    if wins:
        with open("Other/cone_lns_wins.jsonl", "w", encoding="utf-8") as f:
            for w in wins:
                f.write(json.dumps(w, separators=(",", ":")) + "\n")
    print(f"\ncone_lns 64-puzzle pilot complete in {dt:.1f}s | wins={len(wins)}, saved={sum(w['old_len']-w['new_len'] for w in wins)}", flush=True)


if __name__ == "__main__":
    main()
