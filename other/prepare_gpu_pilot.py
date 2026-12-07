import base64
import json
import zlib
from collections import Counter
from pathlib import Path

import pandas as pd


def analyze_prog(starts, targets, prog):
    regs = list(starts) + [None] * 48
    rec = {}
    for k, (op, i, j, d) in enumerate(prog):
        a, b = regs[i], regs[j]
        v = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        regs[d] = v
        if v not in rec:
            rec[v] = (op, a, b)
    # Cones and private cones per target
    tset = set(targets) - set(starts)
    cones = {}
    use = Counter()
    for t in tset:
        seen = set()
        st = [t]
        while st:
            x = st.pop()
            if x in seen or x in starts or x not in rec:
                continue
            seen.add(x)
            _, a, b = rec[x]
            st.extend([a, b])
        cones[t] = seen
        for x in seen:
            use[x] += 1
    priv = {t: sum(1 for x in cones[t] if use[x] == 1) for t in cones}
    return rec, cones, priv


def main():
    puz_df = pd.read_csv("Data/competition/puzzles.csv").set_index("id")
    m20_df = pd.read_csv("Model/model20/submission.csv").set_index("id")
    k17_df = pd.read_csv("Data/external/konbu17/submission.csv").set_index("id")
    fams = json.loads(Path("Data/external/rosswade/families.json").read_text())

    # Select 4 hard 60-bit independent puzzles + 4 independent puzzles with largest private cones (>=7)
    candidates = []
    for pid, r in puz_df.iterrows():
        if fams.get(pid) != "independent":
            continue
        starts = json.loads(r.starting_values)
        targets = json.loads(r.targets)
        prog = json.loads(m20_df.loc[pid].program)
        _, _, priv = analyze_prog(starts, targets, prog)
        max_priv = max(priv.values()) if priv else 0
        ge6 = sum(1 for v in priv.values() if v >= 6)
        max_b = max(targets).bit_length()
        candidates.append((pid, max_b, len(prog), ge6, max_priv))

    core4 = ["scored_0647", "scored_0446", "scored_0051", "scored_0020"]
    extra4 = [
        pid
        for pid, max_b, plen, ge6, max_priv in sorted(candidates, key=lambda x: (-x[3], -x[4], -x[2]))
        if pid not in core4
    ][:4]
    selected = core4 + extra4

    bundle = []
    for pid in selected:
        r = puz_df.loc[pid]
        bundle.append(
            {
                "id": pid,
                "starts": json.loads(r.starting_values),
                "targets": json.loads(r.targets),
                "limit": int(r.value_limit),
                "regs": int(r.registers),
                "m20_prog": json.loads(m20_df.loc[pid].program),
                "k17_len": len(json.loads(k17_df.loc[pid].program)),
            }
        )
    out_path = Path("Other/gpu_pilot_data.json")
    out_path.write_text(json.dumps(bundle, separators=(",", ":")))
    print(f"Wrote {len(bundle)} puzzles to {out_path} ({out_path.stat().st_size} bytes):")
    for b in bundle:
        print(f"  {b['id']}: m20={len(b['m20_prog'])}, k17={b['k17_len']}, max_bits={max(b['targets']).bit_length()}")


if __name__ == "__main__":
    main()
