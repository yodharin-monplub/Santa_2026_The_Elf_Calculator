import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, "other")
from validator import validate_program


def main():
    nb_path = Path(
        "data/external/kernels_p30/viktorbarbarich__two-free-points-fit-it-into-48-registers/two-free-points-fit-it-into-48-registers.ipynb"
    )
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    src = "".join(nb["cells"][8]["source"])
    s = src.split('r"""', 1)[1].split('"""', 1)[0]
    ch = json.loads(s)

    puz_df = pd.read_csv("data/competition/puzzles.csv").set_index("id")
    m47_df = pd.read_csv("model/model_47/submission.csv").set_index("id")

    time_per_puzzle = float(sys.argv[1]) if len(sys.argv) > 1 else 15.0
    threads = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    beam_w = int(sys.argv[3]) if len(sys.argv) > 3 else 2048

    lines = []
    meta = {}
    for pid, obj in ch.items():
        row = puz_df.loc[pid]
        starts = json.loads(row["starting_values"])
        targets = json.loads(row["targets"])
        limit = int(row["value_limit"])
        regs = int(row["registers"])
        old_len = len(json.loads(m47_df.loc[pid, "program"]))
        assert starts == obj["start"], f"starts mismatch for {pid}"
        vals = [int(st[0]) for st in obj["steps"]]
        meta[pid] = (starts, targets, limit, regs, old_len)
        lines.append(
            json.dumps(
                {
                    "id": pid,
                    "starts": starts,
                    "targets": targets,
                    "limit": limit,
                    "regs": regs,
                    "cur_best": old_len,
                    "values": vals,
                },
                separators=(",", ":"),
            )
        )

    t0 = time.time()
    proc = subprocess.run(
        ["other/bin/sched_v2", "--threads", str(threads), "--time", str(time_per_puzzle), "--beam", str(beam_w)],
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    elapsed = time.time() - t0
    print(f"sched_v2 finished in {elapsed:.2f}s (threads={threads}, time_per_puzzle={time_per_puzzle}s, beam={beam_w})")

    out_path = Path("other/local_m48_sched_wins.jsonl")
    existing = {}
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                existing[o["id"]] = o

    for ln in proc.stdout.splitlines():
        if not ln.strip():
            continue
        res = json.loads(ln)
        pid = res["id"]
        starts, targets, limit, regs, old_len = meta[pid]
        if res["status"] == "OK":
            prog = res["program"]
            ok, info = validate_program(starts, targets, limit, regs, prog)
            print(
                f"  {pid}: status={res['status']} stage={res['stage']} old_len={old_len} len={len(prog)} peak_live={res['peak_live']} elapsed={res['elapsed']}s validate=({ok}, {info})"
            )
            if ok and len(prog) <= 258 and len(prog) < old_len:
                rec = {
                    "id": pid,
                    "old_len": old_len,
                    "len": len(prog),
                    "gain": old_len - len(prog),
                    "source": "sched_v2",
                    "stage": res["stage"],
                    "program": prog,
                }
                if pid not in existing or rec["len"] < existing[pid]["len"]:
                    existing[pid] = rec
        else:
            print(
                f"  {pid}: status={res['status']} len={res['len']} peak_live={res['peak_live']} elapsed={res['elapsed']}s"
            )

    if existing:
        with open(out_path, "w", encoding="utf-8") as fw:
            for pid in sorted(existing):
                fw.write(json.dumps(existing[pid], separators=(",", ":")) + "\n")
        print(f"Saved {len(existing)} wins to {out_path}")


if __name__ == "__main__":
    main()
