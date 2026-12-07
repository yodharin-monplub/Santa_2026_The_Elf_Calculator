import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, "Other")
from validator import validate_program


def encode_block(pid, starts, targets, limit, regs, prog=None, alts=None):
    prog = prog or []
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


def main():
    puz_df = pd.read_csv("Data/competition/puzzles.csv")
    m20_df = pd.read_csv("Model/model20/submission.csv").set_index("id")
    k17_df = pd.read_csv("Data/external/konbu17/submission.csv").set_index("id")
    families = json.loads(Path("Data/external/rosswade/families.json").read_text())

    by_fam = {"independent": [], "mixed": []}
    for row in puz_df.itertuples():
        fam = families.get(row.id, "unknown")
        if fam not in by_fam:
            continue
        m20_p = json.loads(m20_df.loc[row.id].program)
        k17_p = json.loads(k17_df.loc[row.id].program)
        by_fam[fam].append(
            {
                "id": row.id,
                "family": fam,
                "starts": json.loads(row.starting_values),
                "targets": json.loads(row.targets),
                "limit": int(row.value_limit),
                "regs": int(row.registers),
                "m20_prog": m20_p,
                "m20_len": len(m20_p),
                "k17_len": len(k17_p),
            }
        )

    picked = []
    for fam in ["independent", "mixed"]:
        arr = sorted(by_fam[fam], key=lambda x: x["m20_len"])
        half = arr[len(arr) // 2 :]
        step = max(1, len(half) // 8)
        picked.extend(half[::step][:8])

    print(f"Piloting synth22 on {len(picked)} hard puzzles (8 independent, 8 mixed)...")
    configs = [
        (0, 0.18, 20, 64, 96, 0),
        (0, 0.16, 20, 64, 112, 0),
        (0, 0.18, 30, 72, 112, 0),
        (1, 0.16, 20, 64, 96, 0),
        (0, 0.18, 20, 64, 96, 2),
        (0, 0.16, 20, 64, 96, 3),
    ]

    def run_puzzle_synth(pz):
        inp = encode_block(pz["id"], pz["starts"], pz["targets"], pz["limit"], pz["regs"])
        best_len = 999999
        best_prog = None
        best_cfg = None
        t0 = time.time()
        for pm, al, w, nd, nr, om in configs:
            r = subprocess.run(
                [
                    "Other/bin/synth22",
                    "--width", str(w),
                    "--alpha", str(al),
                    "--palette-mode", str(pm),
                    "--ndone", str(nd),
                    "--nrecent", str(nr),
                    "--order", str(om),
                ],
                input=inp,
                capture_output=True,
                text=True,
                timeout=120,
            )
            parsed = parse_results(r.stdout)
            if pz["id"] in parsed:
                _, prog = parsed[pz["id"]]
                ok, info = validate_program(pz["starts"], pz["targets"], pz["limit"], pz["regs"], prog)
                if ok and info < best_len:
                    best_len = info
                    best_prog = prog
                    best_cfg = (pm, al, w, nd, nr, om)
        dt = time.time() - t0
        return pz, best_len, best_prog, best_cfg, dt

    t_start = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        synth_res = list(ex.map(run_puzzle_synth, picked))
    print(f"synth22 6-config portfolio finished in {time.time() - t_start:.1f}s")

    print("\n=== Fresh synth22 vs konbu17 vs model20 ===")
    sum_k17 = sum_m20 = sum_s22 = 0
    for pz, bl, bp, cfg, dt in synth_res:
        tot_bits = sum(t.bit_length() for t in pz["targets"] if t not in pz["starts"])
        bpi = tot_bits / max(1, bl)
        sum_k17 += pz["k17_len"]
        sum_m20 += pz["m20_len"]
        sum_s22 += bl
        print(
            f"  {pz['id']} ({pz['family']:11s}): k17={pz['k17_len']:3d} m20={pz['m20_len']:3d} "
            f"s22={bl:3d} (diff_k17={bl-pz['k17_len']:+4d}, diff_m20={bl-pz['m20_len']:+4d}) "
            f"bpi={bpi:4.2f} cfg={cfg} t={dt:.1f}s"
        )
    print(f"  TOTALS: k17={sum_k17}, m20={sum_m20}, s22={sum_s22} (s22 vs k17: {sum_s22-sum_k17:+d})")

    # Now polish: run 60s triwalk_v2 on m20 seeded with s22 fresh program as A-block
    print("\n=== Running 60s triwalk_v2 crossover (m20 + s22 A-block) on all 16 puzzles ===")
    wins = []

    def run_xover(item):
        pz, bl, bp, cfg, _ = item
        alts = [bp] if bp is not None else []
        # Also test polishing directly from s22 if it was close!
        inp = encode_block(pz["id"], pz["starts"], pz["targets"], pz["limit"], pz["regs"], pz["m20_prog"], alts)
        r = subprocess.run(
            [
                "Other/bin/triwalk_pp",
                "--time",
                "60",
                "--seed",
                "777",
                "--pu0",
                "0.015",
                "--pu1",
                "0.0001",
                "--cycles",
                "2",
                "--max-up",
                "10",
                "--rb",
                "0.85",
                "--deep",
                "0.45",
                "--hot",
                "0.35",
                "--verbose",
            ],
            input=inp,
            capture_output=True,
            text=True,
            timeout=150,
        )
        parsed = parse_results(r.stdout)
        new_len = pz["m20_len"]
        new_prog = None
        if pz["id"] in parsed:
            _, prog = parsed[pz["id"]]
            ok, info = validate_program(pz["starts"], pz["targets"], pz["limit"], pz["regs"], prog)
            if ok and info < new_len:
                new_len = info
                new_prog = prog
        if bl < new_len:
            new_len = bl
            new_prog = bp
        return pz, new_len, new_prog, r.stderr.strip()

    t2 = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        xres = list(ex.map(run_xover, synth_res))
    print(f"Crossover polish finished in {time.time() - t2:.1f}s")
    for pz, nl, np_prog, err in xres:
        if nl < pz["m20_len"] and np_prog is not None:
            wins.append({"id": pz["id"], "old_len": pz["m20_len"], "new_len": nl, "program": np_prog})
            print(f"  WIN {pz['id']} ({pz['family']}): {pz['m20_len']} -> {nl}")
        else:
            print(f"  {pz['id']} ({pz['family']}): {pz['m20_len']} -> {nl} | {err.splitlines()[-1] if err else ''}")

    if wins:
        with open("Other/m22_pilot_wins.jsonl", "w", encoding="utf-8") as f:
            for w in wins:
                f.write(json.dumps(w, separators=(",", ":")) + "\n")
    print(f"Pilot total wins vs m20: {len(wins)}, saved={sum(w['old_len']-w['new_len'] for w in wins)}")


if __name__ == "__main__":
    main()
