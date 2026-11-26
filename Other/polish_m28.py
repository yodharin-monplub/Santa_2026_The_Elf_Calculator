import base64
import json
import subprocess
import sys
import zlib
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
    log_path = Path("/tmp/m28_colab.log")
    if not log_path.exists():
        print("No /tmp/m28_colab.log found")
        return

    b64_line = None
    for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("M28_RESULTS_B64:"):
            b64_line = ln[len("M28_RESULTS_B64:"):].strip()
    if not b64_line:
        print("No M28_RESULTS_B64 payload found in /tmp/m28_colab.log")
        return

    rows = json.loads(zlib.decompress(base64.b64decode(b64_line)).decode("utf-8"))
    puz_df = pd.read_csv("Data/competition/puzzles.csv").set_index("id")
    m26_df = pd.read_csv("Model/model26/submission.csv").set_index("id")

    valid_fresh = []
    for rec in rows:
        pid = rec["id"]
        if not rec.get("prog"):
            continue
        r = puz_df.loc[pid]
        starts = json.loads(r["starting_values"])
        targets = json.loads(r["targets"])
        limit = int(r["value_limit"])
        regs = int(r["registers"])
        ok, info = validate_program(starts, targets, limit, regs, rec["prog"])
        assert ok and info == rec["fresh_len"], f"Invalid fresh program on {pid}: ok={ok}, info={info}"
        m26_prog = json.loads(m26_df.loc[pid, "program"])
        valid_fresh.append({
            "id": pid,
            "family": rec["family"],
            "starts": starts,
            "targets": targets,
            "limit": limit,
            "regs": regs,
            "m26_prog": m26_prog,
            "m26_len": len(m26_prog),
            "fresh_len": info,
            "ratio": info / len(m26_prog),
            "cfg": rec["cfg"],
            "program": rec["prog"],
        })

    Path("Other/m28_fresh.jsonl").write_text(
        "\n".join(json.dumps({k: v for k, v in x.items() if k in ("id", "family", "m26_len", "fresh_len", "cfg", "program")}, separators=(",", ":")) for x in valid_fresh) + ("\n" if valid_fresh else ""),
        encoding="utf-8",
    )
    print(f"Validated {len(valid_fresh)} fresh Model 28 programs -> Other/m28_fresh.jsonl", flush=True)

    cands = [x for x in valid_fresh if x["ratio"] <= 1.25]
    if not cands:
        cands = sorted(valid_fresh, key=lambda r: r["ratio"])[:4]
    print(f"Running 60s triwalk_v2 polish (direct + m26 crossover) on {len(cands)} programs...", flush=True)

    def run_polish(rec):
        pid = rec["id"]
        inp_dir = encode_block(pid, rec["starts"], rec["targets"], rec["limit"], rec["regs"], rec["program"], [rec["m26_prog"]])
        r1 = subprocess.run(
            ["Other/bin/triwalk_pp", "--time", "60", "--seed", "301", "--pu0", "0.015", "--pu1", "0.0001", "--cycles", "2", "--max-up", "14", "--rb", "0.85", "--deep", "0.45", "--hot", "0.35"],
            input=inp_dir, capture_output=True, text=True, timeout=180,
        )
        best_dir, best_dir_prog = rec["fresh_len"], rec["program"]
        p1 = parse_results(r1.stdout)
        if pid in p1:
            ok, info = validate_program(rec["starts"], rec["targets"], rec["limit"], rec["regs"], p1[pid])
            if ok and info < best_dir:
                best_dir, best_dir_prog = info, p1[pid]

        inp_xo = encode_block(pid, rec["starts"], rec["targets"], rec["limit"], rec["regs"], rec["m26_prog"], [rec["program"]])
        r2 = subprocess.run(
            ["Other/bin/triwalk_pp", "--time", "60", "--seed", "401", "--pu0", "0.015", "--pu1", "0.0001", "--cycles", "2", "--max-up", "14", "--rb", "0.85", "--deep", "0.45", "--hot", "0.35"],
            input=inp_xo, capture_output=True, text=True, timeout=180,
        )
        best_xo, best_xo_prog = rec["m26_len"], None
        p2 = parse_results(r2.stdout)
        if pid in p2:
            ok, info = validate_program(rec["starts"], rec["targets"], rec["limit"], rec["regs"], p2[pid])
            if ok and info < best_xo:
                best_xo, best_xo_prog = info, p2[pid]

        return rec, best_dir, best_dir_prog, best_xo, best_xo_prog

    wins = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for rec, bd, bdp, bx, bxp in ex.map(run_polish, cands):
            print(f"  {rec['id']} ({rec['family']}): m26={rec['m26_len']} fresh={rec['fresh_len']} -> dir_polish={bd}, xo_polish={bx}", flush=True)
            win_prog = None
            win_len = rec["m26_len"]
            if bd < win_len:
                win_len, win_prog = bd, bdp
            if bx < win_len and bxp is not None:
                win_len, win_prog = bx, bxp
            if win_prog is not None:
                cell_bytes = len(json.dumps(win_prog, separators=(",", ":")).encode("utf-8"))
                if cell_bytes <= 131072:
                    wins.append({"id": rec["id"], "family": rec["family"], "old_len": rec["m26_len"], "len": win_len, "gain": rec["m26_len"] - win_len, "program": win_prog})

    if wins:
        with open("Other/m28_gpu_wins.jsonl", "w", encoding="utf-8") as fw:
            for w in wins:
                fw.write(json.dumps(w, separators=(",", ":")) + "\n")
        print(f"FOUND {len(wins)} WINS (saved -{sum(w['gain'] for w in wins)} steps) -> Other/m28_gpu_wins.jsonl!", flush=True)
    else:
        print("No strict wins over m26 yet after 60s triwalk_v2 polish.", flush=True)


if __name__ == "__main__":
    main()
