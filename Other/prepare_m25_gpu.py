import base64
import json
import zlib
from collections import Counter
from pathlib import Path

import pandas as pd

OPF = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b, "/": lambda a, b: a // b}


def get_priv_info(starts, targets, limit, regs_cnt, prog):
    regs = list(starts) + [None] * (regs_cnt - len(starts))
    rec = {}
    for op, i, j, d in prog:
        v = OPF[op](regs[i], regs[j])
        regs[d] = v
        if v not in rec:
            rec[v] = (op, regs[i], regs[j])
    tset = set(targets) - set(starts)
    cones = {}
    use = Counter()
    for t in tset:
        seen = set(); st = [t]
        while st:
            x = st.pop()
            if x in seen or x in starts or x not in rec:
                continue
            seen.add(x); st.extend(rec[x][1:])
        cones[t] = seen
        for x in seen:
            use[x] += 1
    privs = [sum(1 for x in cones[t] if use[x] == 1) for t in tset]
    return max(privs) if privs else 0, sum(1 for p in privs if p >= 7)


def main():
    puz = pd.read_csv("Data/competition/puzzles.csv").set_index("id")
    m24 = pd.read_csv("Model/model24/submission.csv").set_index("id")
    fams = json.loads(Path("Data/external/rosswade/families.json").read_text())

    records = []
    for pid, row in puz.iterrows():
        fam = fams.get(pid, "unknown")
        if fam not in ("independent", "mixed"):
            continue
        starts = json.loads(row["starting_values"])
        targets = json.loads(row["targets"])
        limit = int(row["value_limit"])
        regs_cnt = int(row["registers"])
        prog = json.loads(m24.loc[pid, "program"])
        mp, ge7 = get_priv_info(starts, targets, limit, regs_cnt, prog)
        records.append({
            "id": pid,
            "family": fam,
            "starts": starts,
            "targets": targets,
            "limit": limit,
            "regs": regs_cnt,
            "prog": prog,
            "max_priv": mp,
            "ge7": ge7,
        })

    # Exp 1: puzzles with highest max_priv (priv == 8 first, then priv >= 7)
    exp1 = sorted([r for r in records if r["ge7"] > 0], key=lambda x: (-x["max_priv"], -x["ge7"], -len(x["prog"])))[:12]
    # Exp 2: 8 hardest independent + 8 hardest mixed
    ind = sorted([r for r in records if r["family"] == "independent"], key=lambda x: -len(x["prog"]))[:8]
    mix = sorted([r for r in records if r["family"] == "mixed"], key=lambda x: -len(x["prog"]))[:8]
    exp2 = ind + mix

    payload = {"exp1": exp1, "exp2": exp2}
    comp = base64.b64encode(zlib.compress(json.dumps(payload, separators=(",", ":")).encode("utf-8"), 9)).decode("ascii")
    gpu_src = Path("Model/model25/gpu_joint_bridge.py").read_text(encoding="utf-8")

    runner = f"""import base64, json, zlib
{gpu_src}
if __name__ == '__main__':
    data = json.loads(zlib.decompress(base64.b64decode({comp!r})).decode('utf-8'))
    run_all(data['exp1'], data['exp2'])
"""
    out = Path("/tmp/run_m25_gpu.py")
    out.write_text(runner, encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size:,} bytes): exp1={len(exp1)} puzzles (max_privs={[r['max_priv'] for r in exp1]}), exp2={len(exp2)} puzzles")


if __name__ == "__main__":
    main()
