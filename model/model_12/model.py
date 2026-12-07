import json
import math
import random
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Other"))
from validator import validate_program

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model10"))
import solver as m10

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model11"))
import solver as m11


def find_three_step(dag, target):
    """Check if target = u op v where u is 2-step from dag and v is in dag.val_to_id."""
    vlim = dag.value_limit
    for v, vid in dag.val_to_id.items():
        u = target - v
        if u >= 1:
            m2 = dag.find_two_step(u)
            if m2 is not None:
                return (u, "+", True, vid, m2)
        u = target + v
        if u <= vlim:
            m2 = dag.find_two_step(u)
            if m2 is not None:
                return (u, "-", True, vid, m2)
        if v > target:
            u = v - target
            m2 = dag.find_two_step(u)
            if m2 is not None:
                return (u, "-", False, vid, m2)
        if v >= 2 and target % v == 0:
            u = target // v
            m2 = dag.find_two_step(u)
            if m2 is not None:
                return (u, "*", True, vid, m2)
        if v >= 2 and target <= vlim // v:
            u = target * v
            m2 = dag.find_two_step(u)
            if m2 is not None:
                return (u, "/", True, vid, m2)
    return None


def realize_three_step(dag, m3):
    u, op, u_left, vid, m2 = m3
    u_val, op2, u2_left, vid2 = m2
    uid2 = dag.val_to_id[u_val] if u_val in dag.val_to_id else dag.add_op(*dag.one_step[u_val])
    uid = dag.add_op(op2, uid2, vid2) if u2_left else dag.add_op(op2, vid2, uid2)
    return dag.add_op(op, uid, vid) if u_left else dag.add_op(op, vid, uid)


def lns_multipass(starts, dag, targets, small_table, extra_divs):
    target_set = set(int(t) for t in targets)
    cur_dag = m10.optimize_dag_lns(starts, dag, targets)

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
    for _pass in range(2):
        improved = False
        for t in sorted(target_set, reverse=(_pass == 1)):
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

            red_dag = m10.DAG(starts, cur_dag.value_limit)
            for nid in sorted(other_need):
                val, op, l, r = cur_dag.nodes[nid]
                if op is not None:
                    av, bv = cur_dag.nodes[l][0], cur_dag.nodes[r][0]
                    if av in red_dag.val_to_id and bv in red_dag.val_to_id:
                        red_dag.add_op(op, red_dag.val_to_id[av], red_dag.val_to_id[bv])

            # Check 1, 2, 3-step MITM first, then deep solve
            if t in red_dag.val_to_id:
                pass
            elif red_dag.find_one_step(t) is not None:
                red_dag.add_op(*red_dag.find_one_step(t))
            elif red_dag.find_two_step(t) is not None:
                u_val, op, u_left, vid = red_dag.find_two_step(t)
                uid = red_dag.val_to_id[u_val] if u_val in red_dag.val_to_id else red_dag.add_op(*red_dag.one_step[u_val])
                red_dag.add_op(op, uid, vid) if u_left else red_dag.add_op(op, vid, uid)
            else:
                m3 = find_three_step(red_dag, t)
                if m3 is not None:
                    realize_three_step(red_dag, m3)
                else:
                    m11.solve_target_deep(red_dag, t, small_table, extra_divs, cur_dag.value_limit, est_mode="bit", budget_limit=300, top_k=3)

            if all(ot in red_dag.val_to_id for ot in target_set):
                new_cnt = get_needed_count(red_dag)
                if new_cnt < best_cnt:
                    best_cnt = new_cnt
                    cur_dag = m10.optimize_dag_lns(starts, red_dag, targets)
                    improved = True
        if not improved:
            break
    return cur_dag


def solve_puzzle_v12(args):
    row_dict, warm_prog = args
    starts = [int(x) for x in json.loads(row_dict["starting_values"])]
    targets = [int(x) for x in json.loads(row_dict["targets"])]
    vlim = int(row_dict["value_limit"])
    n_regs = int(row_dict["registers"])

    best_prog = warm_prog
    if len(best_prog) <= len(set(targets)) + 2:
        return row_dict["id"], best_prog, len(best_prog)

    small_table = m10.build_small_table(starts, vlim, limit=4096, max_steps=4)
    u_targets = sorted(set(targets))
    gcds = set()
    for i in range(len(u_targets)):
        for j in range(i + 1, len(u_targets)):
            g = math.gcd(u_targets[i], u_targets[j])
            if g >= 100:
                gcds.add(g)
    extra_divs = sorted(gcds, reverse=True)[:10]

    warm_dag = m11.program_to_dag(starts, vlim, warm_prog)
    lns_dag = lns_multipass(starts, warm_dag, targets, small_table, extra_divs)
    lns_prog = m10.compile_dag_smart(starts, lns_dag, targets, n_regs)
    if len(lns_prog) < len(best_prog):
        ok, _ = validate_program(starts, targets, vlim, n_regs, lns_prog)
        if ok:
            best_prog = lns_prog

    dags = [warm_dag, lns_dag]
    rng = random.Random(42)
    for seed_i, est_mode in enumerate(["bit", "log", "bit", "log"]):
        dag = m10.DAG(starts, vlim)
        dag.ensure_one()
        if 2 not in dag.val_to_id and 2 <= vlim:
            dag.add_op("+", dag.val_to_id[1], dag.val_to_id[1])
        base_ids = [dag.val_to_id[s] for s in set(starts) if s >= 2]
        if base_ids:
            for i in range(len(base_ids)):
                for j in range(i, len(base_ids)):
                    a, b = dag.nodes[base_ids[i]][0], dag.nodes[base_ids[j]][0]
                    if a * b <= vlim:
                        dag.add_op("*", base_ids[i], base_ids[j])
            cur = max(base_ids, key=lambda idx: dag.nodes[idx][0])
            for _ in range(4):
                val = dag.nodes[cur][0]
                if val * val <= vlim:
                    cur = dag.add_op("*", cur, cur)
                else:
                    break
        if 2 in dag.val_to_id:
            for p in (4, 16, 256, 65536):
                if p <= vlim and p not in dag.val_to_id:
                    prev = int(p ** 0.5)
                    if prev in dag.val_to_id:
                        dag.add_op("*", dag.val_to_id[prev], dag.val_to_id[prev])

        remaining = list(set(targets))
        rng.shuffle(remaining)
        while remaining:
            progressed = False
            for i, t in enumerate(remaining):
                if t in dag.val_to_id or dag.find_one_step(t) is not None or dag.find_two_step(t) is not None:
                    m11.solve_target_deep(dag, t, small_table, extra_divs, vlim, est_mode, 350, 4)
                    remaining.pop(i)
                    progressed = True
                    break
            if progressed:
                continue
            t = remaining.pop(0)
            m11.solve_target_deep(dag, t, small_table, extra_divs, vlim, est_mode, 350, 4)

        dag = lns_multipass(starts, dag, targets, small_table, extra_divs)
        dags.append(dag)
        prog = m10.compile_dag_smart(starts, dag, targets, n_regs)
        if len(prog) < len(best_prog):
            ok, _ = validate_program(starts, targets, vlim, n_regs, prog)
            if ok:
                best_prog = prog

    opt_prog = m10.cpsat_optimize_dags(starts, targets, vlim, n_regs, dags, time_limit=0.40)
    if opt_prog is not None and len(opt_prog) < len(best_prog):
        ok, _ = validate_program(starts, targets, vlim, n_regs, opt_prog)
        if ok:
            best_prog = opt_prog

    ok, info = validate_program(starts, targets, vlim, n_regs, best_prog)
    if not ok:
        raise RuntimeError(f"Validation failed on {row_dict['id']}: {info}")
    return row_dict["id"], best_prog, info


if __name__ == "__main__":
    t0 = time.time()
    puz = pd.read_csv("Data/competition/puzzles.csv")
    warm = pd.read_csv("Model/model11/submission.csv")
    tasks = [(r, json.loads(w)) for r, w in zip(puz.to_dict("records"), warm["program"])]

    with ProcessPoolExecutor() as ex:
        results = list(ex.map(solve_puzzle_v12, tasks, chunksize=10))
    total_steps = sum(r[2] for r in results)
    elapsed = time.time() - t0
    print(f"model12 puzzles.csv: solved {len(results)} puzzles in {elapsed:.1f}s | total_steps={total_steps}", flush=True)
    sub = pd.DataFrame([{"id": pid, "program": json.dumps(prog, separators=(",", ":"))} for pid, prog, _ in results])
    sub.to_csv("Model/model12/submission.csv", index=False)
    Path("Model/model12/score.txt").write_text(
        f"puzzles_steps (local_cv): {total_steps} (model11: 219686)\n",
        encoding="utf-8",
    )
