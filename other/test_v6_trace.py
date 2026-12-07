import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

sys.path.insert(0, "Other")
from validator import validate_program


def encode_block(pid, row, prog):
    starts = json.loads(row["starting_values"])
    targets = json.loads(row["targets"])
    s = ["P", pid, str(len(starts))] + list(map(str, starts))
    s += [str(len(targets))] + list(map(str, targets))
    s += [str(row["value_limit"]), str(row["registers"]), str(len(prog))]
    return " ".join(s) + "\n" + "\n".join(f"{o} {i} {j} {d}" for o, i, j, d in prog) + "\n"


def parse_results(text):
    res = {}
    lines = text.splitlines()
    k = 0
    while k < len(lines):
        ln = lines[k].split()
        if ln and ln[0] in ("R", "V"):
            tag, pid, n = ln[0], ln[1], int(ln[3])
            prog = []
            for t in range(n):
                op, i, j, d = lines[k + 1 + t].split()
                prog.append([op, int(i), int(j), int(d)])
            res[pid] = (tag, prog)
            k += n + 1
        else:
            k += 1
    return res


def main():
    puz_df = pd.read_csv("Data/competition/puzzles.csv").set_index("id")
    m32_df = pd.read_csv("Model/model32/submission.csv").set_index("id")
    m34_df = pd.read_csv("Model/model34/submission.csv").set_index("id")
    fams = json.loads(open("Data/external/rosswade/families.json").read())

    flags = [
        "--time", "20", "--seed", "1", "--spare", "28", "--spare-frac", "0.40",
        "--pu0", "0.018", "--pu1", "0.00004", "--max-up", "18", "--cycles", "2",
        "--shrink-every", "256", "--shrink-trials", "2",
        "--rb", "0.85", "--deep", "0.45", "--hot", "0.35", "--trace", "10", "--verbose",
    ]
    print("=== PART 1: 20s Trace on scored_0704 (m32=117) & scored_0591 (m32=120) ===", flush=True)
    for pid in ["scored_0704", "scored_0591"]:
        row = puz_df.loc[pid]
        prog = json.loads(m32_df.loc[pid, "program"])
        r = subprocess.run(["Other/bin/triwalk_v6"] + flags, input=encode_block(pid, row, prog), capture_output=True, text=True)
        print(f"--- {pid} rc={r.returncode} (m32={len(prog)}) ---", flush=True)
        print(r.stderr.strip(), flush=True)
        assert r.returncode == 0, f"Crash on {pid}"
        parsed = parse_results(r.stdout)
        if pid in parsed:
            _, np = parsed[pid]
            ok, info = validate_program(json.loads(row["starting_values"]), json.loads(row["targets"]), int(row["value_limit"]), int(row["registers"]), np)
            print(f"  emitted validated: ok={ok}, info={info}", flush=True)
            assert ok

    print("\n=== PART 2: 6 Model 34 puzzles (2 mult, 2 mixed, 2 indep) 15s validity & speed check ===", flush=True)
    picks = []
    for fam in ["multiplicative", "mixed", "independent"]:
        cands = [pid for pid in puz_df.index if fams.get(pid) == fam]
        cands.sort(key=lambda k: -len(json.loads(m34_df.loc[k, "program"])))
        picks.extend(cands[:2])

    def run_m34(pid):
        row = puz_df.loc[pid]
        prog = json.loads(m34_df.loc[pid, "program"])
        f2 = [
            "--time", "15", "--seed", "77", "--spare", "28", "--spare-frac", "0.40",
            "--pu0", "0.018", "--pu1", "0.00004", "--max-up", "18", "--cycles", "2",
            "--shrink-every", "256", "--shrink-trials", "2",
            "--rb", "0.85", "--deep", "0.45", "--hot", "0.35", "--verbose",
        ]
        r = subprocess.run(["Other/bin/triwalk_v6"] + f2, input=encode_block(pid, row, prog), capture_output=True, text=True)
        parsed = parse_results(r.stdout)
        ok = r.returncode == 0
        new_len = len(prog)
        if pid in parsed:
            _, np = parsed[pid]
            ok2, info = validate_program(json.loads(row["starting_values"]), json.loads(row["targets"]), int(row["value_limit"]), int(row["registers"]), np)
            ok = ok and ok2
            new_len = info if ok2 else -1
        return pid, fams.get(pid), len(prog), new_len, ok, r.stderr.strip()

    with ThreadPoolExecutor(max_workers=6) as ex:
        for pid, fam, ol, nl, ok, err in ex.map(run_m34, picks):
            print(f"  {pid} ({fam[:4]}): {ol}->{nl} ok={ok} | {err}", flush=True)
            assert ok, f"Failed on {pid}"


if __name__ == "__main__":
    main()
