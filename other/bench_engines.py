import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, "Other")
from validator import validate_program


def encode_triwalk(pid, starts, targets, limit, regs, prog):
    s = ["P", pid, str(len(starts))] + [str(x) for x in starts]
    s += [str(len(targets))] + [str(x) for x in targets]
    s += [str(limit), str(regs), str(len(prog))]
    lines = [" ".join(s)] + [f"{op} {i} {j} {d}" for op, i, j, d in prog]
    return "\n".join(lines) + "\n"


def encode_setwalk_bank(rows):
    OP_MAP = {"+": 0, "-": 1, "*": 2, "/": 3}
    out = []
    for r in rows:
        out.append(f"P {r['id']} {r['limit']} {r['regs']}")
        out.append("S " + str(len(r["starts"])) + " " + " ".join(str(x) for x in r["starts"]))
        out.append("T " + str(len(r["targets"])) + " " + " ".join(str(x) for x in r["targets"]))
        out.append(
            "G "
            + str(len(r["prog"]))
            + " "
            + " ".join(f"{OP_MAP[op]} {i} {j} {d}" for op, i, j, d in r["prog"])
        )
    return "\n".join(out) + "\n"


def parse_triwalk_results(text):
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
    puz_df = pd.read_csv("Data/competition/puzzles.csv")
    sub_df = pd.read_csv("Model/model19/submission.csv")
    families = json.loads(Path("Data/external/rosswade/families.json").read_text())

    merged = puz_df.merge(sub_df, on="id")
    by_fam = {}
    for row in merged.itertuples():
        fam = families.get(row.id, "unknown")
        prog = json.loads(row.program)
        by_fam.setdefault(fam, []).append(
            {
                "id": row.id,
                "family": fam,
                "starts": json.loads(row.starting_values),
                "targets": json.loads(row.targets),
                "limit": int(row.value_limit),
                "regs": int(row.registers),
                "prog": prog,
                "len": len(prog),
            }
        )

    # Pick 8 diverse puzzles: 2 independent, 2 mixed, 2 multiplicative, 2 shared (median & upper-quartile lengths)
    picked = []
    for fam in ["independent", "mixed", "multiplicative", "shared"]:
        arr = sorted(by_fam[fam], key=lambda x: x["len"])
        picked.append(arr[len(arr) // 2])
        picked.append(arr[(3 * len(arr)) // 4])

    print("Selected 8 benchmark puzzles:")
    for r in picked:
        print(f"  {r['id']} ({r['family']}): len={r['len']} starts={len(r['starts'])} targets={len(r['targets'])}")

    print("\n=== Benchmark 1: triwalk (8 workers in parallel, 30s each) ===")
    t0 = time.time()

    def run_tri(r):
        inp = encode_triwalk(r["id"], r["starts"], r["targets"], r["limit"], r["regs"], r["prog"])
        cmd = [
            "Other/bin/triwalk",
            "--time",
            "30",
            "--seed",
            "42",
            "--rb",
            "0.85",
            "--deep",
            "0.4",
            "--pu0",
            "0.02",
            "--pu1",
            "0.0005",
            "--verbose",
        ]
        res = subprocess.run(cmd, input=inp, capture_output=True, text=True, timeout=90)
        parsed = parse_triwalk_results(res.stdout)
        status = "same"
        new_len = r["len"]
        if r["id"] in parsed:
            tag, prog = parsed[r["id"]]
            ok, info = validate_program(r["starts"], r["targets"], r["limit"], r["regs"], prog)
            if ok:
                new_len = info
                status = f"{tag}({info})"
            else:
                status = f"INVALID({info})"
        return r["id"], r["family"], r["len"], new_len, status, res.stderr.strip()

    with ThreadPoolExecutor(max_workers=8) as ex:
        tri_res = list(ex.map(run_tri, picked))
    print(f"Wall time: {time.time() - t0:.1f}s")
    for pid, fam, old_l, new_l, st, err in tri_res:
        print(f"  [{pid} {fam:14s}] {old_l}->{new_l} ({st})")
        for line in err.splitlines():
            print(f"    {line}")

    print("\n=== Benchmark 2: setwalk (8 workers in parallel, 30s each) ===")
    with tempfile.TemporaryDirectory(prefix="sw_bench_") as td:
        bank_path = Path(td) / "bank.txt"
        bank_path.write_text(encode_setwalk_bank(picked))
        t1 = time.time()

        def run_sw(w):
            out_path = Path(td) / f"out_{w}.txt"
            res = subprocess.run(
                ["Other/bin/setwalk", str(bank_path), str(out_path), "30", str(w), "8"],
                capture_output=True,
                text=True,
                timeout=90,
            )
            out_txt = out_path.read_text() if out_path.exists() else ""
            return w, res.stdout.strip(), out_txt

        with ThreadPoolExecutor(max_workers=8) as ex:
            sw_res = list(ex.map(run_sw, range(8)))
        print(f"Wall time: {time.time() - t1:.1f}s")
        for w, stdout, out_txt in sw_res:
            print(f"  worker {w}: {stdout}")
            if out_txt:
                print(f"    IMPROVED OUTPUT: {out_txt[:120]}...")


if __name__ == "__main__":
    main()
