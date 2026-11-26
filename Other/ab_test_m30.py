import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, "Other")
from validator import validate_program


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
            res[pid] = prog
            k += n + 1
        else:
            k += 1
    return res


def run_ab(bin_path, jobs, extra_flags):
    def one(pz):
        inp = encode_block(pz["id"], pz["starts"], pz["targets"], pz["limit"], pz["regs"], pz["prog"], pz["alts"])
        cmd = [bin_path, "--time", "30", "--seed", "777", "--verbose"] + extra_flags
        r = subprocess.run(cmd, input=inp, capture_output=True, text=True, timeout=90)
        parsed = parse_results(r.stdout)
        new_len = pz["len"]
        if pz["id"] in parsed:
            ok, info = validate_program(pz["starts"], pz["targets"], pz["limit"], pz["regs"], parsed[pz["id"]])
            if ok and info < new_len:
                new_len = info
        err_last = [ln for ln in r.stderr.splitlines() if "prop/s" in ln or "->" in ln]
        return pz["id"], pz["family"], pz["len"], new_len, " | ".join(err_last)

    with ThreadPoolExecutor(max_workers=6) as ex:
        return list(ex.map(one, jobs))


def main():
    puz_df = pd.read_csv("Data/competition/puzzles.csv").set_index("id")
    best_df = pd.read_csv("Other/best_p10.csv").set_index("id")
    fams = json.loads(Path("Data/external/rosswade/families.json").read_text())

    alts_map = {}
    for ln in open("Other/lineage_bank.jsonl", "r", encoding="utf-8"):
        if not ln.strip():
            continue
        obj = json.loads(ln)
        alts_map[obj["id"]] = [lin["program"] for lin in obj["lineages"]]

    by_fam = {"mixed": [], "independent": []}
    for pid, row in puz_df.iterrows():
        fam = fams.get(pid, "unknown")
        if fam not in by_fam:
            continue
        prog = json.loads(best_df.loc[pid, "program"])
        alts = [ap for ap in alts_map.get(pid, []) if ap != prog and len(ap) <= len(prog) + 8]
        if not alts:
            continue
        by_fam[fam].append({
            "id": pid,
            "family": fam,
            "starts": json.loads(row["starting_values"]),
            "targets": json.loads(row["targets"]),
            "limit": int(row["value_limit"]),
            "regs": int(row["registers"]),
            "prog": prog,
            "len": len(prog),
            "alts": alts,
        })

    for fam in by_fam:
        by_fam[fam].sort(key=lambda x: (x["len"], x["id"]))

    # Pick 6 medium-hard mixed (120..180) and 6 independent (160..215) with >=2 lineages
    mix = [x for x in by_fam["mixed"] if x["len"] >= 120][:6]
    ind = [x for x in by_fam["independent"] if x["len"] >= 160][:6]
    jobs = mix + ind
    print(f"A/B test across {len(jobs)} puzzles (6 mixed + 6 independent, 30s each):", flush=True)

    flags_v2 = ["--pu0", "0.015", "--pu1", "0.0001", "--cycles", "1", "--max-up", "16", "--rb", "0.85", "--deep", "0.45", "--hot", "0.35"]
    flags_v3 = ["--pu0", "0.015", "--pu1", "0.0001", "--cycles", "4", "--xover-every", "12", "--max-up", "16", "--rb", "0.85", "--deep", "0.45", "--hot", "0.35"]

    t0 = time.time()
    r2 = run_ab("Other/bin/triwalk_pp", jobs, flags_v2)
    t1 = time.time()
    r3 = run_ab("Other/bin/triwalk_v3", jobs, flags_v3)
    t2 = time.time()

    print(f"\n=== triwalk_pp (v2, {t1-t0:.1f}s) ===", flush=True)
    for pid, fam, ol, nl, msg in r2:
        print(f"  {pid} ({fam}): {ol}->{nl} | {msg}", flush=True)
    print(f"\n=== triwalk_v3 ({t2-t1:.1f}s) ===", flush=True)
    for pid, fam, ol, nl, msg in r3:
        print(f"  {pid} ({fam}): {ol}->{nl} | {msg}", flush=True)


if __name__ == "__main__":
    main()
