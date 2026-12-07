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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model12"))
import solver as m12


def solve_puzzle_v13(args):
    row_dict, warm_prog = args
    starts = [int(x) for x in json.loads(row_dict["starting_values"])]
    targets = [int(x) for x in json.loads(row_dict["targets"])]
    vlim = int(row_dict["value_limit"])
    n_regs = int(row_dict["registers"])

    best_prog = warm_prog
    if len(best_prog) <= 150 or len(best_prog) <= len(set(targets)) + 3:
        return row_dict["id"], best_prog, len(best_prog)

    small_table = m10.build_small_table(starts, vlim, limit=4096, max_steps=4)
    u_targets = sorted(set(targets))
    gcds = set()
    for i in range(len(u_targets)):
        for j in range(i + 1, len(u_targets)):
            g = math.gcd(u_targets[i], u_targets[j])
            if g >= 100:
                gcds.add(g)
    extra_divs = sorted(gcds, reverse=True)[:12]

    warm_dag = m11.program_to_dag(starts, vlim, warm_prog)
    lns_dag = m12.lns_multipass(starts, warm_dag, targets, small_table, extra_divs)
    lns_prog = m10.compile_dag_smart(starts, lns_dag, targets, n_regs)
    if len(lns_prog) < len(best_prog):
        ok, _ = validate_program(starts, targets, vlim, n_regs, lns_prog)
        if ok:
            best_prog = lns_prog

    dags = [warm_dag, lns_dag]
    rng = random.Random(12345)
    for seed_i in range(10):
        est_mode = "bit" if seed_i % 2 == 0 else "log"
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
        if seed_i == 0:
            remaining.sort()
        elif seed_i == 1:
            remaining.sort(reverse=True)
        else:
            rng.shuffle(remaining)

        while remaining:
            progressed = False
            for i, t in enumerate(remaining):
                if t in dag.val_to_id or dag.find_one_step(t) is not None or dag.find_two_step(t) is not None:
                    m11.solve_target_deep(dag, t, small_table, extra_divs, vlim, est_mode, 650, 5)
                    remaining.pop(i)
                    progressed = True
                    break
            if progressed:
                continue
            t = remaining.pop(0)
            m11.solve_target_deep(dag, t, small_table, extra_divs, vlim, est_mode, 650, 5)

        dag = m12.lns_multipass(starts, dag, targets, small_table, extra_divs)
        dags.append(dag)
        prog = m10.compile_dag_smart(starts, dag, targets, n_regs)
        if len(prog) < len(best_prog):
            ok, _ = validate_program(starts, targets, vlim, n_regs, prog)
            if ok:
                best_prog = prog

    opt_prog = m10.cpsat_optimize_dags(starts, targets, vlim, n_regs, dags, time_limit=0.80)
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
    warm = pd.read_csv("Model/model12/submission.csv")
    tasks = [(r, json.loads(w)) for r, w in zip(puz.to_dict("records"), warm["program"])]

    with ProcessPoolExecutor() as ex:
        results = list(ex.map(solve_puzzle_v13, tasks, chunksize=5))
    total_steps = sum(r[2] for r in results)
    elapsed = time.time() - t0
    print(f"model13 puzzles.csv: solved {len(results)} puzzles in {elapsed:.1f}s | total_steps={total_steps}", flush=True)
    sub = pd.DataFrame([{"id": pid, "program": json.dumps(prog, separators=(",", ":"))} for pid, prog, _ in results])
    sub.to_csv("Model/model13/submission.csv", index=False)
    Path("Model/model13/score.txt").write_text(
        f"puzzles_steps (local_cv): {total_steps} (model12: 215201)\n",
        encoding="utf-8",
    )
