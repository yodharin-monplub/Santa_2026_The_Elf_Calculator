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
    alts = alts or []
    s = ["P", pid, str(len(starts))] + [str(x) for x in starts]
    s += [str(len(targets))] + [str(x) for x in targets]
    s += [str(limit), str(regs), str(len(prog))]
    lines = [" ".join(s)] + [f"{op} {i} {j} {d}" for op, i, j, d in prog]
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
            res[pid] = prog
            k += n + 1
        else:
            k += 1
    return res


def main():
    log_path = Path("/tmp/m27_gpu.log")
    if not log_path.exists():
        print("No /tmp/m27_gpu.log found")
        return

    fresh_records = {}
    for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("FRESH_JSON:"):
            rec = json.loads(ln[len("FRESH_JSON:"):])
            pid = rec["id"]
            if pid not in fresh_records or rec["fresh_len"] < fresh_records[pid]["fresh_len"]:
                fresh_records[pid] = rec

    puz_df = pd.read_csv("Data/competition/puzzles.csv").set_index("id")
    m26_df = pd.read_csv("Model/model26/submission.csv").set_index("id")

    valid_fresh = []
    for pid, rec in fresh_records.items():
        row = puz_df.loc[pid]
        starts = json.loads(row["starting_values"])
        targets = json.loads(row["targets"])
        limit = int(row["value_limit"])
        regs = int(row["registers"])
        ok, info = validate_program(starts, targets, limit, regs, rec["program"])
        assert ok and info == rec["fresh_len"], f"Invalid fresh program on {pid}: ok={ok}, info={info}"
        m26_prog = json.loads(m26_df.loc[pid, "program"])
        rec["starts"] = starts
        rec["targets"] = targets
        rec["limit"] = limit
        rec["regs"] = regs
        rec["m26_prog"] = m26_prog
        rec["m26_len"] = len(m26_prog)
        rec["ratio"] = info / len(m26_prog)
        valid_fresh.append(rec)

    with open("Other/m27_fresh.jsonl", "w", encoding="utf-8") as f:
        for rec in valid_fresh:
            f.write(json.dumps({k: rec[k] for k in ["id", "family", "m26_len", "fresh_len", "dag_ops", "cfg", "program"]}, separators=(",", ":")) + "\n")

    print(f"Validated {len(valid_fresh)} fresh Model 27 programs -> Other/m27_fresh.jsonl", flush=True)
    if not valid_fresh:
        return

    # Top 8 closest puzzles by ratio
    top8 = sorted(valid_fresh, key=lambda r: (r["ratio"], r["fresh_len"] - r["m26_len"]))[:8]
    print(f"Running 45s triwalk_v2 polish on top 8 closest m27_fresh puzzles (direct + m26 crossover)...", flush=True)

    def run_polish(rec):
        pid = rec["id"]
        # 1) Direct polish starting from m27_fresh
        inp_dir = encode_block(pid, rec["starts"], rec["targets"], rec["limit"], rec["regs"], rec["program"], [rec["m26_prog"]])
        r1 = subprocess.run(
            ["Other/bin/triwalk_pp", "--time", "45", "--seed", "101", "--pu0", "0.015", "--pu1", "0.0001", "--cycles", "2", "--max-up", "14", "--rb", "0.85", "--deep", "0.45", "--hot", "0.35"],
            input=inp_dir, capture_output=True, text=True, timeout=120
        )
        best_dir = rec["fresh_len"]
        best_dir_prog = rec["program"]
        p1 = parse_results(r1.stdout)
        if pid in p1:
            ok, info = validate_program(rec["starts"], rec["targets"], rec["limit"], rec["regs"], p1[pid])
            if ok and info < best_dir:
                best_dir, best_dir_prog = info, p1[pid]

        # 2) Crossover polish starting from m26 seeded with m27_fresh A-block
        inp_xo = encode_block(pid, rec["starts"], rec["targets"], rec["limit"], rec["regs"], rec["m26_prog"], [rec["program"]])
        r2 = subprocess.run(
            ["Other/bin/triwalk_pp", "--time", "45", "--seed", "202", "--pu0", "0.015", "--pu1", "0.0001", "--cycles", "2", "--max-up", "12", "--rb", "0.85", "--deep", "0.45", "--hot", "0.35"],
            input=inp_xo, capture_output=True, text=True, timeout=120
        )
        best_xo = rec["m26_len"]
        best_xo_prog = None
        p2 = parse_results(r2.stdout)
        if pid in p2:
            ok, info = validate_program(rec["starts"], rec["targets"], rec["limit"], rec["regs"], p2[pid])
            if ok and info < best_xo:
                best_xo, best_xo_prog = info, p2[pid]

        best_overall = min(best_dir, best_xo)
        best_prog = best_dir_prog if best_dir <= best_xo else best_xo_prog
        return rec, best_dir, best_xo, best_overall, best_prog

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(run_polish, top8))

    wins = []
    for rec, b_dir, b_xo, b_ov, b_prog in results:
        print(f"  {rec['id']} ({rec['family']:11s}): m26={rec['m26_len']:3d} fresh={rec['fresh_len']:3d} -> dir_pol={b_dir:3d} xo_pol={b_xo:3d}", flush=True)
        if b_ov < rec["m26_len"] and b_prog is not None:
            if len(json.dumps(b_prog, separators=(",", ":")).encode("utf-8")) <= 131072:
                wins.append({"id": rec["id"], "family": rec["family"], "old_len": rec["m26_len"], "new_len": b_ov, "program": b_prog})

    if wins:
        with open("Other/m27_wins.jsonl", "w", encoding="utf-8") as fw:
            for w in wins:
                fw.write(json.dumps(w, separators=(",", ":")) + "\n")
    print(f"m27 polish complete | wins vs m26={len(wins)}, saved={sum(w['old_len']-w['new_len'] for w in wins)}", flush=True)


if __name__ == "__main__":
    main()
