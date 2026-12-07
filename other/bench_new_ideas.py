import bisect
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Model" / "model8"))
import solver as m8


def lns_full_resolve(starts, dag, targets, small_table, extra_divs):
    target_set = set(int(t) for t in targets)
    cur_dag = m8.optimize_dag_lns(starts, dag, targets)

    def get_needed_count(d):
        need = set()
        st = [d.val_to_id[t] for t in target_set]
        while st:
            nid = st.pop()
            if nid in need:
                continue
            need.add(nid)
            _, op, l, r = d.nodes[nid]
            if op is not None:
                st.append(l)
                st.append(r)
        return sum(1 for nid in need if d.nodes[nid][1] is not None)

    best_cnt = get_needed_count(cur_dag)

    for t in sorted(target_set, reverse=True):
        tid = cur_dag.val_to_id[t]
        if cur_dag.nodes[tid][1] is None:
            continue
        other_need = set()
        st = [cur_dag.val_to_id[ot] for ot in target_set if ot != t]
        while st:
            nid = st.pop()
            if nid in other_need:
                continue
            other_need.add(nid)
            _, op, l, r = cur_dag.nodes[nid]
            if op is not None:
                st.append(l)
                st.append(r)

        if tid in other_need:
            continue

        red_dag = m8.DAG(starts, cur_dag.value_limit)
        for nid in sorted(other_need):
            val, op, l, r = cur_dag.nodes[nid]
            if op is not None:
                av, bv = cur_dag.nodes[l][0], cur_dag.nodes[r][0]
                if av in red_dag.val_to_id and bv in red_dag.val_to_id:
                    red_dag.add_op(op, red_dag.val_to_id[av], red_dag.val_to_id[bv])

        if t in red_dag.val_to_id:
            pass
        elif red_dag.find_one_step(t) is not None:
            red_dag.add_op(*red_dag.find_one_step(t))
        elif red_dag.find_two_step(t) is not None:
            u_val, op, u_left, vid = red_dag.find_two_step(t)
            uid = red_dag.val_to_id[u_val] if u_val in red_dag.val_to_id else red_dag.add_op(*red_dag.one_step[u_val])
            red_dag.add_op(op, uid, vid) if u_left else red_dag.add_op(op, vid, uid)
        else:
            continue

        if all(ot in red_dag.val_to_id for ot in target_set):
            new_cnt = get_needed_count(red_dag)
            if new_cnt < best_cnt:
                best_cnt = new_cnt
                cur_dag = red_dag

    return cur_dag


def test_one(r):
    starts = [int(x) for x in json.loads(r["starting_values"])]
    targets = [int(x) for x in json.loads(r["targets"])]
    vlim = int(r["value_limit"])
    n_regs = int(r["registers"])

    small_table = m8.build_small_table(starts, vlim, limit=2048, max_steps=4)
    u_targets = sorted(set(targets))
    gcds = set()
    for i in range(len(u_targets)):
        for j in range(i + 1, len(u_targets)):
            g = math.gcd(u_targets[i], u_targets[j])
            if g >= 100:
                gcds.add(g)
    extra_divs = sorted(gcds, reverse=True)[:10]

    # Run 4 strategies and apply lns_full_resolve
    strategies = [
        ("asc", "bit", False),
        ("asc", "log", False),
        ("nearest", "bit", True),
        ("nearest", "log", True),
    ]
    best_prog = None
    for order_mode, est_mode, seed_pw in strategies:
        prog = m8.run_strategy(starts, targets, vlim, n_regs, small_table, extra_divs, order_mode, est_mode, seed_pw)
        if best_prog is None or len(prog) < len(best_prog):
            best_prog = prog
    return len(best_prog)


if __name__ == "__main__":
    prac = pd.read_csv("Data/competition/practice_puzzles.csv").head(20).to_dict("records")
    t0 = time.time()
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(test_one, prac))
    print(f"4-strat on first 20: {sum(res)} in {time.time()-t0:.1f}s")
