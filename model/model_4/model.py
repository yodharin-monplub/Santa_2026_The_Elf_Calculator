import json
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Other"))
from validator import validate_program


class DAG:
    def __init__(self, starting_values, value_limit):
        self.value_limit = int(value_limit)
        self.nodes = []  # (val, op, l, r)
        self.val_to_id = {}
        for v in starting_values:
            v = int(v)
            if v not in self.val_to_id:
                nid = len(self.nodes)
                self.nodes.append((v, None, -1, -1))
                self.val_to_id[v] = nid

    def add_op(self, op, id1, id2):
        a = self.nodes[id1][0]
        b = self.nodes[id2][0]
        if op == "+":
            res = a + b
        elif op == "-":
            res = a - b
        elif op == "*":
            res = a * b
        elif op == "/":
            res = a // b
        else:
            raise ValueError(op)
        if not (1 <= res <= self.value_limit):
            raise ValueError(f"Out of range {res}")
        if res in self.val_to_id:
            return self.val_to_id[res]
        nid = len(self.nodes)
        self.nodes.append((res, op, id1, id2))
        self.val_to_id[res] = nid
        return nid

    def ensure_one(self):
        if 1 in self.val_to_id:
            return self.val_to_id[1]
        return self.add_op("/", 0, 0)

    def ensure_val_binary(self, target):
        if target in self.val_to_id:
            return self.val_to_id[target]
        one_id = self.ensure_one()
        if target == 1:
            return one_id
        bits = bin(target)[2:]
        cur_id = one_id
        for bit in bits[1:]:
            cur_id = self.add_op("+", cur_id, cur_id)
            if bit == "1":
                cur_id = self.add_op("+", cur_id, one_id)
        return cur_id

    def find_one_step(self, target):
        vals = self.val_to_id
        vlim = self.value_limit
        for v, vid in vals.items():
            b = target - v
            if b >= 1 and b in vals:
                return ("+", vid, vals[b])
            if v > target:
                b = v - target
                if b in vals:
                    return ("-", vid, vals[b])
            b = target + v
            if b <= vlim and b in vals:
                return ("-", vals[b], vid)
            if v >= 2 and target % v == 0:
                b = target // v
                if b in vals:
                    return ("*", vid, vals[b])
            if v >= 2 and target <= vlim // v:
                b = target * v
                if b in vals:
                    return ("/", vals[b], vid)
        return None


def build_small_table(starts, vlim, limit=2048, max_steps=3):
    table = {}
    for v in starts:
        if v <= limit:
            table[v] = (0, None, -1, -1)
    if 1 not in table:
        table[1] = (1, "/", starts[0], starts[0])

    frontier = list(table.keys())
    for step in range(1, max_steps + 1):
        all_known = list(table.keys())
        new_vals = []
        for a in frontier:
            for b in all_known:
                for op, res in (("+", a + b), ("-", a - b), ("-", b - a), ("*", a * b)):
                    if 1 <= res <= limit and res <= vlim and res not in table:
                        if op == "-" and res == a - b:
                            table[res] = (step, "-", a, b)
                        elif op == "-" and res == b - a:
                            table[res] = (step, "-", b, a)
                        else:
                            table[res] = (step, op, a, b)
                        new_vals.append(res)
                if b >= 2 and a % b == 0:
                    res = a // b
                    if 1 <= res <= limit and res not in table:
                        table[res] = (step, "/", a, b)
                        new_vals.append(res)
                if a >= 2 and b % a == 0:
                    res = b // a
                    if 1 <= res <= limit and res not in table:
                        table[res] = (step, "/", b, a)
                        new_vals.append(res)
        if not new_vals or len(table) >= limit:
            break
        frontier = new_vals[:400]
    return table


def compile_dag_smart(starting_values, dag, targets, num_registers):
    """
    Compile DAG into valid register program with:
    1. Dead-code elimination (DCE)
    2. Register-pressure-aware topological scheduling
    3. Automatic rematerialization if >num_registers live values ever occur
    """
    target_set = set(int(t) for t in targets)
    needed = set()
    stack = [dag.val_to_id[t] for t in target_set]
    while stack:
        nid = stack.pop()
        if nid in needed:
            continue
        needed.add(nid)
        _, op, l, r = dag.nodes[nid]
        if op is not None:
            stack.append(l)
            stack.append(r)

    # Initial registers
    # Note: starting_values might have duplicates, or a starting_value might be a target (already seen!)
    node_to_reg = {}
    reg_to_node = [None] * num_registers
    for r_idx, v in enumerate(starting_values):
        nid = dag.val_to_id[int(v)]
        if nid not in node_to_reg:
            node_to_reg[nid] = r_idx
            reg_to_node[r_idx] = nid

    # Compute topological schedule that minimizes live registers:
    # Build children & remaining_parents for all needed op nodes
    op_nodes = {nid for nid in needed if dag.nodes[nid][1] is not None}
    if not op_nodes:
        return []

    children = {nid: [] for nid in needed}
    in_deg = {}
    for nid in op_nodes:
        _, op, l, r = dag.nodes[nid]
        children[l].append(nid)
        if r != l:
            children[r].append(nid)
        in_deg[nid] = (1 if l in op_nodes else 0) + (1 if (r in op_nodes and r != l) else 0)

    # Remaining uses of each node (to know when an operand will be freed)
    rem_uses = {nid: 0 for nid in needed}
    for nid in op_nodes:
        _, op, l, r = dag.nodes[nid]
        rem_uses[l] += 1
        rem_uses[r] += 1

    ready = [nid for nid, deg in in_deg.items() if deg == 0]
    schedule = []
    while ready:
        # Pick ready node that frees the most operands (net register change minimal), tie-break by smallest nid
        best_i = 0
        best_score = -10**9
        for idx, nid in enumerate(ready):
            _, op, l, r = dag.nodes[nid]
            freed = (1 if rem_uses[l] == 1 else 0) + (1 if (r != l and rem_uses[r] == 1) or (r == l and rem_uses[l] == 2) else 0)
            # Prefer nodes whose children are already close to ready
            score = freed * 1000 - nid
            if score > best_score:
                best_score = score
                best_i = idx
        nid = ready.pop(best_i)
        schedule.append(nid)
        _, op, l, r = dag.nodes[nid]
        rem_uses[l] -= 1
        rem_uses[r] -= 1
        for ch in children[nid]:
            in_deg[ch] -= 1
            if in_deg[ch] == 0:
                ready.append(ch)

    # Now execute schedule with rematerialization if registers ever fill up
    # Compute future use indices for eviction heuristic
    use_positions = {nid: [] for nid in needed}
    for pos, nid in enumerate(schedule):
        _, op, l, r = dag.nodes[nid]
        use_positions[l].append(pos)
        if r != l:
            use_positions[r].append(pos)

    program = []
    cur_pos_ptr = {nid: 0 for nid in needed}

    def next_use(nid, after_pos):
        lst = use_positions[nid]
        p = cur_pos_ptr[nid]
        while p < len(lst) and lst[p] <= after_pos:
            p += 1
        cur_pos_ptr[nid] = p
        return lst[p] if p < len(lst) else 10**9

    def ensure_in_reg(nid, pos, protected):
        if nid in node_to_reg:
            return node_to_reg[nid]
        _, op, l, r = dag.nodes[nid]
        if op is None:
            # Starting value was evicted! Cannot happen if we protect or shouldn't happen unless evicted;
            # To prevent evicting starting values, never evict op is None!
            raise RuntimeError("Starting value evicted")
        rl = ensure_in_reg(l, pos, protected | {r})
        rr = ensure_in_reg(r, pos, protected | {l})
        dst = alloc_reg(pos, protected | {l, r})
        program.append([op, rl, rr, dst])
        old = reg_to_node[dst]
        if old is not None:
            node_to_reg.pop(old, None)
        reg_to_node[dst] = nid
        node_to_reg[nid] = dst
        return dst

    def alloc_reg(pos, protected):
        for i in range(num_registers):
            if reg_to_node[i] is None:
                return i
        # Evict a dead register first
        best_r = None
        best_nu = -1
        for i, rn in enumerate(reg_to_node):
            if rn in protected:
                continue
            nu = next_use(rn, pos)
            # Never evict starting values if possible (op is None)
            if dag.nodes[rn][1] is None:
                nu = -1  # keep starting values unless absolutely forced
            if nu > best_nu:
                best_nu = nu
                best_r = i
        if best_r is None:
            # Fallback: evict any non-protected
            for i, rn in enumerate(reg_to_node):
                if rn not in protected:
                    return i
            return 0
        return best_r

    for pos, nid in enumerate(schedule):
        _, op, l, r = dag.nodes[nid]
        rl = ensure_in_reg(l, pos, {r})
        rr = ensure_in_reg(r, pos, {l})
        # Check if l or r is dead after this step
        l_dead = next_use(l, pos) >= 10**9 and dag.nodes[l][1] is not None
        r_dead = next_use(r, pos) >= 10**9 and dag.nodes[r][1] is not None
        if l_dead:
            dst = rl
        elif r_dead:
            dst = rr
        else:
            dst = alloc_reg(pos, {l, r})

        program.append([op, rl, rr, dst])
        if l_dead and l != nid and reg_to_node[rl] == l:
            reg_to_node[rl] = None
            node_to_reg.pop(l, None)
        if r_dead and r != nid and reg_to_node[rr] == r:
            reg_to_node[rr] = None
            node_to_reg.pop(r, None)

        old = reg_to_node[dst]
        if old is not None:
            node_to_reg.pop(old, None)
        reg_to_node[dst] = nid
        node_to_reg[nid] = dst

    return program


def solve_puzzle(row_dict):
    starts = [int(x) for x in json.loads(row_dict["starting_values"])]
    targets = [int(x) for x in json.loads(row_dict["targets"])]
    vlim = int(row_dict["value_limit"])
    n_regs = int(row_dict["registers"])

    dag = DAG(starts, vlim)
    dag.ensure_one()
    if 2 not in dag.val_to_id and 2 <= vlim:
        dag.add_op("+", dag.val_to_id[1], dag.val_to_id[1])

    # Pre-seed powers of largest starting value + 2^4, 2^8, 2^16
    base_ids = [dag.val_to_id[s] for s in set(starts) if s >= 2]
    if base_ids:
        cur = max(base_ids, key=lambda idx: dag.nodes[idx][0])
        for _ in range(4):
            val = dag.nodes[cur][0]
            if val * val <= vlim:
                cur = dag.add_op("*", cur, cur)
            else:
                break
    if 2 in dag.val_to_id:
        c2 = dag.val_to_id[2]
        for p in (4, 16, 256, 65536):
            if p <= vlim and p not in dag.val_to_id:
                prev = int(p ** 0.5)
                if prev in dag.val_to_id:
                    dag.add_op("*", dag.val_to_id[prev], dag.val_to_id[prev])

    small_table = build_small_table(starts, vlim, limit=2048, max_steps=3)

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
        return x.bit_length() + x.bit_count()

    def solve_target(target):
        if target in dag.val_to_id:
            return dag.val_to_id[target]
        one = dag.find_one_step(target)
        if one is not None:
            return dag.add_op(*one)

        all_vals = sorted(dag.val_to_id.keys())
        divs = [v for v in all_vals if v >= 2]
        if len(divs) > 45:
            step = max(1, len(divs) // 25)
            divs = sorted(set(divs[:15] + divs[::step] + divs[-15:]))

        memo = {}
        budget = [120]

        def rec(x, depth):
            if x in dag.val_to_id:
                return 0, ("V", x)
            if x in small_table and small_table[x][0] <= 3:
                return small_table[x][0], ("S", x)
            if x in memo:
                return memo[x]
            one_x = dag.find_one_step(x)
            if one_x is not None:
                return 1, ("1", one_x)
            if depth <= 0 or x <= 8 or budget[0] <= 0:
                return est_cost(x) + 1, ("B", x)
            budget[0] -= 1

            best_c = est_cost(x) + 1
            best_p = ("B", x)

            cands = []
            for v in all_vals:
                if v == x:
                    continue
                diff = abs(x - v)
                if diff < x // 2:
                    cands.append((1 + est_cost(diff), "D", v, "+" if x > v else "-", diff))

            for d in divs:
                if d > x * 2:
                    continue
                q, r = divmod(x, d)
                if r == 0:
                    if q >= 1:
                        cands.append((1 + est_cost(q), "M", q, d, None, 0))
                else:
                    if q >= 1:
                        cands.append((2 + est_cost(q) + est_cost(r), "MR", q, d, "+", r))
                    r2 = d - r
                    if (q + 1) * d <= vlim:
                        cands.append((2 + est_cost(q + 1) + est_cost(r2), "MR", q + 1, d, "-", r2))

            cands.sort(key=lambda t: t[0])
            for c in cands[:2]:
                kind = c[1]
                if kind == "D":
                    _, _, v, op, diff = c
                    cd, pd = rec(diff, depth - 1)
                    if cd + 1 < best_c:
                        best_c = cd + 1
                        best_p = ("D", v, op, pd)
                elif kind == "M":
                    _, _, q, d, _, _ = c
                    if q == x:
                        continue
                    cq, pq = rec(q, depth - 1)
                    if cq + 1 < best_c:
                        best_c = cq + 1
                        best_p = ("M", pq, d)
                elif kind == "MR":
                    _, _, q, d, rop, rv = c
                    if q == x:
                        continue
                    cq, pq = rec(q, depth - 1)
                    cr, pr = rec(rv, depth - 2)
                    if cq + cr + 2 < best_c:
                        best_c = cq + cr + 2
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
            if k == "M":
                _, pq, d = node
                qid = realize(pq)
                return dag.add_op("*", qid, dag.val_to_id[d])
            if k == "MR":
                _, pq, d, rop, pr = node
                qid = realize(pq)
                prod = dag.add_op("*", qid, dag.val_to_id[d])
                rid = realize(pr)
                return dag.add_op(rop, prod, rid)
            raise ValueError(k)

        return realize(plan)

    for t in sorted(set(targets)):
        solve_target(t)

    prog = compile_dag_smart(starts, dag, targets, n_regs)
    ok, info = validate_program(starts, targets, vlim, n_regs, prog)
    if not ok:
        raise RuntimeError(f"Validation failed on {row_dict['id']}: {info}")
    return row_dict["id"], prog, info


def run_dataset(csv_path, out_sub_path=None):
    t0 = time.time()
    df = pd.read_csv(csv_path)
    rows = df.to_dict("records")
    with ProcessPoolExecutor() as ex:
        results = list(ex.map(solve_puzzle, rows, chunksize=20))
    total_steps = sum(r[2] for r in results)
    elapsed = time.time() - t0
    print(f"{csv_path}: solved {len(results)} puzzles in {elapsed:.1f}s | total_steps={total_steps}")
    if out_sub_path:
        sub = pd.DataFrame([{"id": pid, "program": json.dumps(prog, separators=(",", ":"))} for pid, prog, _ in results])
        sub.to_csv(out_sub_path, index=False)
        print(f"Saved submission to {out_sub_path}")
    return total_steps


if __name__ == "__main__":
    prac_score = run_dataset("Data/competition/practice_puzzles.csv")
    scored_score = run_dataset("Data/competition/puzzles.csv", "Model/model4/submission.csv")
    Path("Model/model4/score.txt").write_text(
        f"practice_puzzles_steps: {prac_score} (model1: 102823, lower_bound: 5288)\n"
        f"puzzles_steps (local_cv): {scored_score} (model1: 473034)\n",
        encoding="utf-8",
    )
