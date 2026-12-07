import bisect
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


def is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def pollard_rho(n):
    if n % 2 == 0:
        return 2
    if is_prime(n):
        return n
    for c in (1, 2, 3, 5, 7):
        x = 2
        y = 2
        d = 1
        steps = 0
        while d == 1 and steps < 400:
            x = (x * x + c) % n
            y = (y * y + c) % n
            y = (y * y + c) % n
            d = math.gcd(abs(x - y), n)
            steps += 1
        if 1 < d < n:
            return d
    return n


def get_good_factors(n):
    """Return a few useful non-trivial factors of n (<= 10^6 or sqrt(n)) using trial div + Pollard rho."""
    factors = set()
    x = n
    for p in m10.SMALL_PRIMES:
        if x % p == 0:
            factors.add(p)
            while x % p == 0:
                x //= p
    if 1 < x < n and not is_prime(x):
        d = pollard_rho(x)
        if 1 < d < n:
            factors.add(d)
            factors.add(x // d)
    elif 1 < x < n:
        factors.add(x)
    return sorted(f for f in factors if 2 <= f <= 10**6)[:6]


def program_to_dag(starts, vlim, prog):
    """Reconstruct a DAG from a valid register program (tracking SSA values)."""
    dag = m10.DAG(starts, vlim)
    regs = [None] * 48
    for i, v in enumerate(starts):
        regs[i] = int(v)
    for op, s1, s2, dst in prog:
        a, b = regs[s1], regs[s2]
        if op == "+":
            res = a + b
        elif op == "-":
            res = a - b
        elif op == "*":
            res = a * b
        elif op == "/":
            res = a // b
        regs[dst] = res
        if res not in dag.val_to_id:
            dag.add_op(op, dag.val_to_id[a], dag.val_to_id[b])
    return dag


def solve_target_deep(dag, target, small_table, extra_divs, vlim, est_mode="bit", budget_limit=450, top_k=4):
    if target in dag.val_to_id:
        return dag.val_to_id[target]
    one = dag.find_one_step(target)
    if one is not None:
        return dag.add_op(*one)
    two = dag.find_two_step(target)
    if two is not None:
        u_val, op, u_left, vid = two
        uid = dag.val_to_id[u_val] if u_val in dag.val_to_id else dag.add_op(*dag.one_step[u_val])
        return dag.add_op(op, uid, vid) if u_left else dag.add_op(op, vid, uid)

    all_vals = sorted(dag.val_to_id.keys())
    divs = [v for v in all_vals if v >= 2]
    if len(divs) > 75:
        step = max(1, len(divs) // 45)
        divs = sorted(set(divs[:20] + divs[::step] + divs[-20:]))
    one_divs = sorted((v for v in dag.one_step if v >= 100), reverse=True)[:15]

    def realize_small(x):
        if x in dag.val_to_id:
            return dag.val_to_id[x]
        if x in small_table:
            _, op, a, b = small_table[x]
            if op is None:
                return dag.val_to_id[x]
            return dag.add_op(op, realize_small(a), realize_small(b))
        return None

    def est_cost(x):
        if x in dag.val_to_id:
            return 0
        if x in small_table:
            return small_table[x][0]
        if est_mode == "bit":
            return x.bit_length() + x.bit_count()
        return max(3, int(x.bit_length() * 0.5))

    memo = {}
    budget = [budget_limit]

    def rec(x, depth):
        if x in dag.val_to_id:
            return 0, ("V", x)
        if x in small_table and small_table[x][0] <= 4:
            return small_table[x][0], ("S", x)
        if x in memo:
            return memo[x]
        one_x = dag.find_one_step(x)
        if one_x is not None:
            return 1, ("1", one_x)
        if depth <= 0 or x <= 8 or budget[0] <= 0:
            return x.bit_length() + x.bit_count(), ("B", x)
        budget[0] -= 1

        best_c = x.bit_length() + x.bit_count() + 1
        best_p = ("B", x)

        cands = []
        pos = bisect.bisect_left(all_vals, x)
        for idx in range(max(0, pos - 3), min(len(all_vals), pos + 3)):
            v = all_vals[idx]
            if v == x:
                continue
            diff = abs(x - v)
            if diff < x // 2:
                cands.append((1 + est_cost(diff), "D", v, "+" if x > v else "-", diff))

        # Pollard-Rho + small prime factors
        for f in get_good_factors(x):
            q = x // f
            fc = 0 if f in dag.val_to_id else (small_table[f][0] if f in small_table else min(f.bit_length() + f.bit_count(), est_cost(f) + 2))
            cands.append((1 + fc + est_cost(q), "MF", q, f))

        for g in extra_divs:
            if 2 <= g < x and x % g == 0:
                q = x // g
                gc = 0 if g in dag.val_to_id else (small_table[g][0] if g in small_table else g.bit_length())
                cands.append((1 + gc + est_cost(q), "MF", q, g))

        for d in divs:
            if d > x * 2:
                continue
            q, r = divmod(x, d)
            if r == 0:
                if q >= 1:
                    cands.append((1 + est_cost(q), "M", q, d))
            else:
                if q >= 1:
                    cands.append((2 + est_cost(q) + est_cost(r), "MR", q, d, "+", r))
                r2 = d - r
                if (q + 1) * d <= vlim:
                    cands.append((2 + est_cost(q + 1) + est_cost(r2), "MR", q + 1, d, "-", r2))

        for d in one_divs:
            if d > x * 2:
                continue
            q, r = divmod(x, d)
            if r == 0 and q >= 1:
                cands.append((2 + est_cost(q), "M1", q, d))
            elif q >= 1:
                cands.append((3 + est_cost(q) + est_cost(r), "MR1", q, d, "+", r))

        cands.sort(key=lambda t: t[0])
        for c in cands[:top_k]:
            kind = c[1]
            if kind == "D":
                _, _, v, op, diff = c
                cd, pd = rec(diff, depth - 1)
                if cd + 1 < best_c:
                    best_c = cd + 1
                    best_p = ("D", v, op, pd)
            elif kind == "MF":
                _, _, q, p = c
                cq, pq = rec(q, depth - 1)
                pc = 0 if p in dag.val_to_id else (small_table[p][0] if p in small_table else p.bit_length() + p.bit_count())
                if cq + pc + 1 < best_c:
                    best_c = cq + pc + 1
                    best_p = ("MF", pq, p)
            elif kind in ("M", "M1"):
                _, _, q, d = c
                if q == x:
                    continue
                cq, pq = rec(q, depth - 1)
                dc = 0 if d in dag.val_to_id else 1
                if cq + 1 + dc < best_c:
                    best_c = cq + 1 + dc
                    best_p = ("M", pq, d)
            elif kind in ("MR", "MR1"):
                _, _, q, d, rop, rv = c
                if q == x:
                    continue
                cq, pq = rec(q, depth - 1)
                cr, pr = rec(rv, depth - 2)
                dc = 0 if d in dag.val_to_id else 1
                if cq + cr + 2 + dc < best_c:
                    best_c = cq + cr + 2 + dc
                    best_p = ("MR", pq, d, rop, pr)

        memo[x] = (best_c, best_p)
        return best_c, best_p

    _, plan = rec(target, 18)

    def realize(node):
        k = node[0]
        if k == "V":
            return dag.val_to_id[node[1]]
        if k == "S":
            rid = realize_small(node[1])
            return rid if rid is not None else dag.ensure_val_binary(node[1])
        if k == "1":
            op, l, r = node[1]
            return dag.add_op(op, l, r)
        if k == "B":
            rid = realize_small(node[1])
            return rid if rid is not None else dag.ensure_val_binary(node[1])
        if k == "D":
            _, v, op, pd = node
            did = realize(pd)
            return dag.add_op(op, dag.val_to_id[v], did)
        if k == "MF":
            _, pq, p = node
            qid = realize(pq)
            pid = realize_small(p)
            if pid is None:
                pid = dag.ensure_val_binary(p)
            return dag.add_op("*", qid, pid)
        if k == "M":
            _, pq, d = node
            qid = realize(pq)
            did = dag.val_to_id[d] if d in dag.val_to_id else dag.add_op(*dag.one_step[d])
            return dag.add_op("*", qid, did)
        if k == "MR":
            _, pq, d, rop, pr = node
            qid = realize(pq)
            did = dag.val_to_id[d] if d in dag.val_to_id else dag.add_op(*dag.one_step[d])
            prod = dag.add_op("*", qid, did)
            rid = realize(pr)
            return dag.add_op(rop, prod, rid)
        raise ValueError(k)

    return realize(plan)


def lns_full_resolve_rec(starts, dag, targets, small_table, extra_divs):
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
    for t in sorted(target_set):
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

        solve_target_deep(red_dag, t, small_table, extra_divs, cur_dag.value_limit, est_mode="bit", budget_limit=300, top_k=3)
        if all(ot in red_dag.val_to_id for ot in target_set):
            new_cnt = get_needed_count(red_dag)
            if new_cnt < best_cnt:
                best_cnt = new_cnt
                cur_dag = red_dag

    return cur_dag


def solve_puzzle_warm(args):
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

    # 1. Full LNS re-solve on warm-started DAG!
    warm_dag = program_to_dag(starts, vlim, warm_prog)
    lns_dag = lns_full_resolve_rec(starts, warm_dag, targets, small_table, extra_divs)
    lns_prog = m10.compile_dag_smart(starts, lns_dag, targets, n_regs)
    if len(lns_prog) < len(best_prog):
        ok, _ = validate_program(starts, targets, vlim, n_regs, lns_prog)
        if ok:
            best_prog = lns_prog

    # 2. Run 2 deep Pollard-Rho + wide-branching strategies
    dags = [warm_dag, lns_dag]
    for est_mode, order_mode in [("bit", "asc"), ("log", "nearest")]:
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

        remaining = sorted(set(targets))
        while remaining:
            progressed = False
            for i, t in enumerate(remaining):
                if t in dag.val_to_id or dag.find_one_step(t) is not None or dag.find_two_step(t) is not None:
                    solve_target_deep(dag, t, small_table, extra_divs, vlim, est_mode, 400, 4)
                    remaining.pop(i)
                    progressed = True
                    break
            if progressed:
                continue
            if order_mode == "nearest" and len(remaining) > 1:
                v_list = list(dag.val_to_id.keys())
                best_i = min(range(len(remaining)), key=lambda idx: min(abs(remaining[idx] - v) for v in v_list))
                t = remaining.pop(best_i)
            else:
                t = remaining.pop(0)
            solve_target_deep(dag, t, small_table, extra_divs, vlim, est_mode, 400, 4)

        dag = lns_full_resolve_rec(starts, dag, targets, small_table, extra_divs)
        dags.append(dag)
        prog = m10.compile_dag_smart(starts, dag, targets, n_regs)
        if len(prog) < len(best_prog):
            ok, _ = validate_program(starts, targets, vlim, n_regs, prog)
            if ok:
                best_prog = prog

    # 3. CP-SAT over warm + deep DAGs
    opt_prog = m10.cpsat_optimize_dags(starts, targets, vlim, n_regs, dags, time_limit=0.35)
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
    warm = pd.read_csv("Model/model10/submission.csv")
    tasks = [(r, json.loads(w)) for r, w in zip(puz.to_dict("records"), warm["program"])]

    with ProcessPoolExecutor() as ex:
        results = list(ex.map(solve_puzzle_warm, tasks, chunksize=10))
    total_steps = sum(r[2] for r in results)
    elapsed = time.time() - t0
    print(f"model11 puzzles.csv: solved {len(results)} puzzles in {elapsed:.1f}s | total_steps={total_steps}", flush=True)
    sub = pd.DataFrame([{"id": pid, "program": json.dumps(prog, separators=(",", ":"))} for pid, prog, _ in results])
    sub.to_csv("Model/model11/submission.csv", index=False)
    Path("Model/model11/score.txt").write_text(
        f"puzzles_steps (local_cv): {total_steps} (model10: 223320)\n",
        encoding="utf-8",
    )
