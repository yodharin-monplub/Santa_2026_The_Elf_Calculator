import json
import re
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
        for ap in alts:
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


def parse_metric(stderr, key):
    m = re.search(rf"\b{key}\s+([0-9]+(?:/[0-9]+)*)", stderr)
    return m.group(1) if m else "-"


def main():
    puz_df = pd.read_csv("Data/competition/puzzles.csv")
    sub_df = pd.read_csv("Model/model19/submission.csv")
    families = json.loads(Path("Data/external/rosswade/families.json").read_text())

    bank = {}
    with open("Other/lineage_bank.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            bank[obj["id"]] = obj["lineages"]

    merged = puz_df.merge(sub_df, on="id")
    by_fam = {f: [] for f in ["independent", "mixed", "multiplicative", "shared"]}
    for row in merged.itertuples():
        fam = families.get(row.id, "unknown")
        if fam not in by_fam:
            continue
        lins = bank.get(row.id, [])
        if len(lins) < 2:
            continue
        prog = json.loads(row.program)
        by_fam[fam].append(
            {
                "id": row.id,
                "family": fam,
                "starts": json.loads(row.starting_values),
                "targets": json.loads(row.targets),
                "limit": int(row.value_limit),
                "regs": int(row.registers),
                "prog": prog,
                "len": len(prog),
                "alts": [l["program"] for l in lins[1:]],
            }
        )

    picked = []
    for fam in ["independent", "mixed", "multiplicative", "shared"]:
        arr = sorted(by_fam[fam], key=lambda x: x["len"])
        # Pick 8 spread across the upper half
        half = arr[len(arr) // 2 :]
        step = max(1, len(half) // 8)
        sel = half[::step][:8]
        picked.extend(sel)

    print(f"Selected {len(picked)} puzzles (8 per family, >=2 lineages):")
    for r in picked[:8]:
        print(f"  sample {r['id']} ({r['family']}): len={r['len']} alts={len(r['alts'])}")

    def run_engine(exe, use_alts, extra_args):
        def one(r):
            inp = encode_block(
                r["id"],
                r["starts"],
                r["targets"],
                r["limit"],
                r["regs"],
                r["prog"],
                r["alts"] if use_alts else None,
            )
            cmd = [
                exe,
                "--time",
                "45",
                "--seed",
                "101",
                "--rb",
                "0.85",
                "--deep",
                "0.4",
                "--pu0",
                "0.02",
                "--pu1",
                "0.0005",
                "--cycles",
                "2",
                "--verbose",
            ] + extra_args
            res = subprocess.run(cmd, input=inp, capture_output=True, text=True, timeout=150)
            parsed = parse_results(res.stdout)
            new_len = r["len"]
            tag = "same"
            valid_prog = None
            if r["id"] in parsed:
                t_tag, prog = parsed[r["id"]]
                ok, info = validate_program(r["starts"], r["targets"], r["limit"], r["regs"], prog)
                if ok:
                    new_len = info
                    tag = t_tag
                    if info < r["len"]:
                        valid_prog = prog
                else:
                    tag = f"INVALID:{info}"
            return {
                "id": r["id"],
                "family": r["family"],
                "old_len": r["len"],
                "new_len": new_len,
                "saved": r["len"] - new_len,
                "tag": tag,
                "prog": valid_prog,
                "stderr": res.stderr.strip(),
            }

        t0 = time.time()
        with ThreadPoolExecutor(max_workers=8) as ex:
            outs = list(ex.map(one, picked))
        return outs, time.time() - t0

    print("\nRunning A: vanilla triwalk (32 puzzles x 45s on 8 cores)...")
    res_a, dt_a = run_engine("Other/bin/triwalk", False, [])
    print(f"Vanilla triwalk finished in {dt_a:.1f}s")

    print("\nRunning B: triwalk_pp (32 puzzles x 45s on 8 cores)...")
    res_b, dt_b = run_engine("Other/bin/triwalk_pp", True, ["--hot", "0.35"])
    print(f"triwalk_pp finished in {dt_b:.1f}s")

    # Summary tables
    wins = {}
    for label, res in [("triwalk", res_a), ("triwalk_pp", res_b)]:
        print(f"\n=== {label} Summary ===")
        by_f = {}
        tot_saved = 0
        inv_cnt = 0
        for r in res:
            by_f.setdefault(r["family"], []).append(r)
            tot_saved += r["saved"]
            if str(r["tag"]).startswith("INVALID"):
                inv_cnt += 1
            if r["saved"] > 0 and r["prog"] is not None:
                cur = wins.get(r["id"])
                if cur is None or r["new_len"] < len(cur["program"]):
                    wins[r["id"]] = {"id": r["id"], "old_len": r["old_len"], "new_len": r["new_len"], "program": r["prog"], "source": label}
        for fam in ["independent", "mixed", "multiplicative", "shared"]:
            arr = by_f[fam]
            saved = sum(x["saved"] for x in arr)
            props = [int(parse_metric(x["stderr"], "prop/s")) for x in arr if parse_metric(x["stderr"], "prop/s").isdigit()]
            swaps = [int(parse_metric(x["stderr"], "swap/s")) for x in arr if parse_metric(x["stderr"], "swap/s").isdigit()]
            fails = [int(parse_metric(x["stderr"], "fail")) for x in arr if parse_metric(x["stderr"], "fail").isdigit()]
            print(
                f"  {fam:14s}: saved={saved:3d}  avg_prop/s={sum(props)/max(1,len(props)):7.0f}  "
                f"avg_swap/s={sum(swaps)/max(1,len(swaps)):5.0f}  schedFail={sum(fails)}"
            )
        print(f"  TOTAL saved: {tot_saved}, INVALID: {inv_cnt}")

    print("\n=== Detailed triwalk_pp Extra Stats (first 8 & any wins) ===")
    for r in res_b:
        if r["saved"] > 0 or r in res_b[:4]:
            print(
                f"  {r['id']} ({r['family']}): {r['old_len']}->{r['new_len']} [{r['tag']}] "
                f"rematWin={parse_metric(r['stderr'],'rematWin')} xover={parse_metric(r['stderr'],'xover')} "
                f"hlp={parse_metric(r['stderr'],'hlp')} quot={parse_metric(r['stderr'],'quot')} rb={parse_metric(r['stderr'],'rb')}"
            )

    if wins:
        with open("Other/ab_wins.jsonl", "w", encoding="utf-8") as f:
            for obj in wins.values():
                f.write(json.dumps(obj, separators=(",", ":")) + "\n")
        print(f"\nSaved {len(wins)} strict improvements to Other/ab_wins.jsonl")


if __name__ == "__main__":
    main()
