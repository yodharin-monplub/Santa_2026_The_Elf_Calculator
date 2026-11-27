import collections
import json
from pathlib import Path

import pandas as pd

OPF = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b, "/": lambda a, b: a // b}


def min_edge_cost(ti, tj):
    best_b = ti.bit_length()
    best_q = 0
    for q in (1, 2, 3, 4):
        d = abs(ti - q * tj)
        b = 0 if d == 0 else d.bit_length()
        if b < best_b:
            best_b = b
            best_q = q
    return best_b, best_q


def main():
    puz_df = pd.read_csv("Data/competition/puzzles.csv").set_index("id")
    m34_df = pd.read_csv("Model/model34/submission.csv").set_index("id")
    fams = json.loads(Path("Data/external/rosswade/families.json").read_text())

    ind_pids = [pid for pid in puz_df.index if fams.get(pid) == "independent"]
    raw_bits_tot = 0
    mst_bits_tot = 0
    tot_targets = 0
    tot_m34_ops = 0
    m34_target_used_edges = 0
    q_hist = collections.Counter()

    for pid in ind_pids:
        row = puz_df.loc[pid]
        starts = set(json.loads(row["starting_values"]))
        targets = sorted(set(json.loads(row["targets"])) - starts)
        prog = json.loads(m34_df.loc[pid, "program"])
        tot_targets += len(targets)
        tot_m34_ops += len(prog)

        # Prim MST starting from virtual root (cost = t.bit_length()) with edges (j -> i): Δ = |T_i - q*T_j|
        n = len(targets)
        raw_b = sum(t.bit_length() for t in targets)
        raw_bits_tot += raw_b

        dist = [t.bit_length() for t in targets]
        best_q = [0] * n
        used = [False] * n
        mst_b = 0
        for _ in range(n):
            u = min((i for i in range(n) if not used[i]), key=lambda i: dist[i])
            used[u] = True
            mst_b += dist[u]
            if best_q[u] > 0:
                q_hist[best_q[u]] += 1
            tu = targets[u]
            for v in range(n):
                if not used[v]:
                    c, q = min_edge_cost(targets[v], tu)
                    if c < dist[v]:
                        dist[v] = c
                        best_q[v] = q
        mst_bits_tot += mst_b

        # Count how often Model 34 actually uses ANY target value as an operand in another value's computation
        st_list = json.loads(row["starting_values"])
        regs = list(st_list) + [None] * (int(row["registers"]) - len(st_list))
        tset = set(targets)
        for op, i, j, d in prog:
            a, b = regs[i], regs[j]
            v = OPF[op](a, b)
            regs[d] = v
            if (a in tset or b in tset) and v in tset:
                m34_target_used_edges += 1

    print(f"=== Independent Family Target-Difference MST Analysis ({len(ind_pids)} puzzles, {tot_targets} targets) ===")
    print(f"Model 34 total instructions : {tot_m34_ops:,} ({tot_m34_ops / tot_targets:.3f} ops/target)")
    print(f"Raw sum of target bit-lengths: {raw_bits_tot:,} ({raw_bits_tot / tot_targets:.2f} bits/target)")
    print(f"Spanning-forest (q=1..4) bits: {mst_bits_tot:,} ({mst_bits_tot / tot_targets:.2f} bits/target)")
    print(f"Mean bit savings per target  : {(raw_bits_tot - mst_bits_tot) / tot_targets:.2f} bits/target ({100.0*(raw_bits_tot-mst_bits_tot)/raw_bits_tot:.1f}%)")
    print(f"MST edge multiplier histogram: {dict(sorted(q_hist.items()))} (tree edges = {sum(q_hist.values())}/{tot_targets})")
    print(f"Model 34 direct T_j->T_i steps: {m34_target_used_edges} across all {len(ind_pids)} puzzles ({m34_target_used_edges/len(ind_pids):.2f}/puzzle)")


if __name__ == "__main__":
    main()
