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


def run_ab(bin_path, jobs, flags):
    def one(pz):
        inp = encode_block(pz["id"], pz["starts"], pz["targets"], pz["limit"], pz["regs"], pz["prog"], pz["alts"])
        cmd = [bin_path, "--time", "30", "--seed", "555", "--verbose"] + flags
        r = subprocess.run(cmd, input=inp, capture_output=True, text=True, timeout=90)
        parsed = parse_results(r.stdout)
        new_len = pz["len"]
        if pz["id"] in parsed:
            ok, info = validate_program(pz["starts"], pz["targets"], pz["limit"], pz["regs"], parsed[pz["id"]])
            assert ok, f"Invalid program on {pz['id']}: {info}"
            if info < new_len:
                new_len = info
        err_last = [ln for ln in r.stderr.splitlines() if "prop/s" in ln or "->" in ln]
        return pz["id"], pz["family"], pz["len"], new_len, " | ".join(err_last)

    with ThreadPoolExecutor(max_workers=4) as ex:
        return list(ex.map(one, jobs))


def main():
    puz_df = pd.read_csv("Data/competition/puzzles.csv").set_index("id")
    m31_df = pd.read_csv("Model/model31/submission.csv").set_index("id")
    fams = json.loads(Path("Data/external/rosswade/families.json").read_text())

    alts_map = {}
    for ln in open("Other/lineage_bank.jsonl", "r", encoding="utf-8"):
        if ln.strip():
            obj = json.loads(ln)
            alts_map[obj["id"]] = [lin["program"] for lin in obj["lineages"]]

    by_fam = {"independent": [], "mixed": []}
    for pid, row in puz_df.iterrows():
        fam = fams.get(pid, "unknown")
        if fam not in by_fam:
            continue
        prog = json.loads(m31_df.loc[pid, "program"])
        alts = [ap for ap in alts_map.get(pid, []) if ap != prog and len(ap) <= len(prog) + 8]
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

    ind = [x for x in by_fam["independent"] if 160 <= x["len"] <= 240][:6]
    mix = [x for x in by_fam["mixed"] if 140 <= x["len"] <= 200][:6]
    jobs = ind + mix
    print(f"A/B test (30s/puz, 4 workers) across {len(jobs)} puzzles (6 ind + 6 mixed):", flush=True)

    flags = ["--cycles", "2", "--xover-every", "0", "--max-up", "16", "--pu0", "0.015", "--pu1", "0.00008", "--rb", "0.85", "--deep", "0.35", "--hot", "0.35"]
    t0 = time.time()
    r3 = run_ab("Other/bin/triwalk_v3", jobs, flags)
    t1 = time.time()
    rf = run_ab("Other/bin/triwalk_fast", jobs, flags)
    t2 = time.time()

    print(f"\n=== triwalk_v3 ({t1-t0:.1f}s) ===", flush=True)
    for pid, fam, ol, nl, msg in r3:
        print(f"  {pid} ({fam}): {ol}->{nl} | {msg}", flush=True)
    print(f"\n=== triwalk_fast ({t2-t1:.1f}s) ===", flush=True)
    for pid, fam, ol, nl, msg in rf:
        print(f"  {pid} ({fam}): {ol}->{nl} | {msg}", flush=True)


if __name__ == "__main__":
    main()
