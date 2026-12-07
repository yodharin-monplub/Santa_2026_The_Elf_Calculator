import json
import time
import heapq
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Other"))
from validator import validate_program


class DAG:
    def __init__(self, starting_values, value_limit):
        self.value_limit = int(value_limit)
        self.nodes = []  # list of (val, op, left_id, right_id); op is None for starting_values
        self.val_to_id = {}
        self.start_count = len(starting_values)
        for v in starting_values:
            v = int(v)
            if v not in self.val_to_id:
                nid = len(self.nodes)
                self.nodes.append((v, None, -1, -1))
                self.val_to_id[v] = nid
            else:
                # keep duplicate starting slot in nodes if needed, but val_to_id points to first
                pass

    def has(self, val):
        return val in self.val_to_id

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
            if b == 0 or a % b != 0:
                raise ValueError(f"Bad div {a}/{b}")
            res = a // b
        else:
            raise ValueError(f"Bad op {op}")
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
        """Guaranteed fallback to construct any target >= 1 using 1 and doubling."""
        if target in self.val_to_id:
            return self.val_to_id[target]
        one_id = self.ensure_one()
        if target == 1:
            return one_id
        # Binary double-and-add
        bits = bin(target)[2:]
        cur_id = one_id
        for bit in bits[1:]:
            cur_id = self.add_op("+", cur_id, cur_id)
            if bit == "1":
                cur_id = self.add_op("+", cur_id, one_id)
        return cur_id

    def find_one_step(self, target):
        """Return (op, id1, id2) if target is 1 step from current nodes, else None."""
        vals = self.val_to_id
        for v, vid in vals.items():
            # v + b = target -> b = target - v
            b = target - v
            if b >= 1 and b in vals:
                return ("+", vid, vals[b])
            # v - b = target -> b = v - target
            if v > target:
                b = v - target
                if b in vals:
                    return ("-", vid, vals[b])
            # b - v = target -> b = target + v
            b = target + v
            if b <= self.value_limit and b in vals:
                return ("-", vals[b], vid)
            # v * b = target
            if v >= 2 and target % v == 0:
                b = target // v
                if b in vals:
                    return ("*", vid, vals[b])
            # b / v = target -> b = target * v
            if v >= 2 and target <= self.value_limit // v:
                b = target * v
                if b in vals:
                    return ("/", vals[b], vid)
        return None


def solve_target_beam(dag, target, beam_width=16, max_depth=5):
    """
    Use beam search backward from target to find a low-cost expression tree
    using existing DAG values. Returns a list of new ops or builds directly into dag.
    """
    if dag.has(target):
        return dag.val_to_id[target]
    one_step = dag.find_one_step(target)
    if one_step is not None:
        return dag.add_op(*one_step)

    # Ensure 1 and 2 exist as cheap atoms if needed, or we can build them on demand
    # Collect candidate divisors / multipliers from current DAG
    all_vals = sorted(dag.val_to_id.keys())
    # Good divisors: values >= 2 (prioritize larger ones and small primes/atoms)
    divs = [v for v in all_vals if v >= 2]
    if len(divs) > 40:
        # keep smallest 20 and largest 20
        divs = divs[:20] + divs[-20:]

    # Backward search: state is (est_cost, steps_taken, remaining_val, ops_list)
    # where ops_list is a sequence of (val_to_build_next, op, other_val, is_val_left)
    # Actually, let's do a simple recursive memoized search with depth limit for clean DAG sharing!
    memo = {}
    budget = [100]

    def est_binary_cost(x):
        if x in dag.val_to_id:
            return 0
        return x.bit_length() + x.bit_count()

    def solve_rec(x, depth):
        if x in dag.val_to_id:
            return 0, []
        if x in memo:
            return memo[x]
        one = dag.find_one_step(x)
        if one is not None:
            return 1, [("one", x, one)]
        if depth <= 0 or x <= 32 or budget[0] <= 0:
            # fallback cost
            return est_binary_cost(x) + 1, [("bin", x)]
        budget[0] -= 1

        best_cost = est_binary_cost(x) + 1
        best_plan = [("bin", x)]

        # Try dividing x by divisors d in divs
        # x = q * d + r  (r = x % d)  OR  x = (q + 1) * d - (d - r)
        candidates = []
        for d in divs:
            if d > x * 2:
                continue
            q, r = divmod(x, d)
            if r == 0:
                if q >= 1:
                    candidates.append((1 + est_binary_cost(q), q, "*", d, None, False))
            else:
                if q >= 1:
                    c1 = 2 + est_binary_cost(q) + est_binary_cost(r)
                    candidates.append((c1, q, "*", d, ("+", r), False))
                r2 = d - r
                if (q + 1) * d <= dag.value_limit:
                    c2 = 2 + est_binary_cost(q + 1) + est_binary_cost(r2)
                    candidates.append((c2, q + 1, "*", d, ("-", r2), False))

        # Also try multiplying x by small d: x = (x * d) / d if close to something in dag?
        # Keep top 4 candidates by heuristic cost
        candidates.sort(key=lambda t: t[0])
        for _, q, op1, d, rem_op, _ in candidates[:2]:
            if q == x:
                continue
            cq, pq = solve_rec(q, depth - 1)
            if rem_op is None:
                tot = cq + 1
                if tot < best_cost:
                    best_cost = tot
                    best_plan = [("div_exact", x, q, d, pq)]
            else:
                rop, rv = rem_op
                cr, pr = solve_rec(rv, depth - 2)
                tot = cq + cr + 2
                if tot < best_cost:
                    best_cost = tot
                    best_plan = [("div_rem", x, q, d, pq, rop, rv, pr)]

        memo[x] = (best_cost, best_plan)
        return best_cost, best_plan

    _, plan = solve_rec(target, max_depth)

    def realize(plan_list):
        item = plan_list[0]
        kind = item[0]
        if kind == "one":
            _, x, (op, id1, id2) = item
            return dag.add_op(op, id1, id2)
        elif kind == "bin":
            _, x = item
            return dag.ensure_val_binary(x)
        elif kind == "div_exact":
            _, x, q, d, pq = item
            qid = dag.val_to_id[q] if q in dag.val_to_id else realize(pq)
            did = dag.val_to_id[d]
            return dag.add_op("*", qid, did)
        elif kind == "div_rem":
            _, x, q, d, pq, rop, rv, pr = item
            qid = dag.val_to_id[q] if q in dag.val_to_id else realize(pq)
            did = dag.val_to_id[d]
            prod_id = dag.add_op("*", qid, did)
            rid = dag.val_to_id[rv] if rv in dag.val_to_id else realize(pr)
            return dag.add_op(rop, prod_id, rid)
        raise ValueError(f"Unknown plan {kind}")

    return realize(plan)


def dag_to_program(dag, target_set, num_registers):
    """
    Convert DAG to valid register program with Dead-Code Elimination (DCE)
    and liveness-based register allocation.
    """
    # 1. Mark reachable nodes needed to produce all targets
    needed = set()
    stack = [dag.val_to_id[t] for t in target_set if t in dag.val_to_id]
    while stack:
        nid = stack.pop()
        if nid in needed:
            continue
        needed.add(nid)
        _, op, l, r = dag.nodes[nid]
        if op is not None:
            stack.append(l)
            stack.append(r)

    # Topological order of ops (excluding starting values which are already in regs 0..S-1)
    ops = [nid for nid in range(len(dag.nodes)) if nid in needed and dag.nodes[nid][1] is not None]
    if not ops:
        return []

    # 2. Compute last use of each node in ops
    last_use = {}
    for step_i, nid in enumerate(ops):
        _, op, l, r = dag.nodes[nid]
        last_use[l] = step_i
        last_use[r] = step_i

    # Map starting values to their initial registers
    node_to_reg = {}
    regs_occupied = [False] * num_registers
    for i in range(dag.start_count):
        # find which node id corresponds to starting value i
        # In DAG.__init__, starting values were added first if unique
        pass

    # Rebuild exact starting register map:
    # Note: starting_values might have duplicates, so only unique ones are in dag.nodes[0..U-1]
    # Wait: let's track starting register indices properly!
    return None  # Placeholder, we'll pass starting_values explicitly below


def compile_dag(starting_values, dag, targets, num_registers):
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

    ops = [nid for nid in range(len(dag.nodes)) if nid in needed and dag.nodes[nid][1] is not None]
    if not ops:
        return []

    last_use = {}
    for step_i, nid in enumerate(ops):
        _, op, l, r = dag.nodes[nid]
        last_use[l] = step_i
        last_use[r] = step_i

    # Initialize registers with starting_values
    node_to_reg = {}
    reg_to_node = [None] * num_registers
    for r_idx, v in enumerate(starting_values):
        nid = dag.val_to_id[int(v)]
        if nid not in node_to_reg:
            node_to_reg[nid] = r_idx
            reg_to_node[r_idx] = nid

    program = []
    for step_i, nid in enumerate(ops):
        val, op, l, r = dag.nodes[nid]
        rl = node_to_reg[l]
        rr = node_to_reg[r]

        # Free dead operands AFTER this instruction? Actually dst can overwrite rl or rr if dead!
        free_regs = [i for i in range(num_registers) if reg_to_node[i] is None]
        if not free_regs:
            # Can we overwrite l or r if this is their last use?
            if last_use.get(l, -1) == step_i:
                dst = rl
            elif last_use.get(r, -1) == step_i:
                dst = rr
            else:
                # Evict any register whose node is dead or furthest next use (should rarely happen with 48 regs)
                dead_regs = [i for i, rn in enumerate(reg_to_node) if rn is not None and last_use.get(rn, -1) < step_i]
                if dead_regs:
                    dst = dead_regs[0]
                else:
                    return None  # Register pressure exceeded 48
        else:
            dst = free_regs[0]

        program.append([op, rl, rr, dst])
        # Update liveness: free l/r if dead, and assign dst
        if last_use.get(l, -1) == step_i and l != nid:
            if reg_to_node[rl] == l:
                reg_to_node[rl] = None
            node_to_reg.pop(l, None)
        if last_use.get(r, -1) == step_i and r != nid:
            if reg_to_node[rr] == r:
                reg_to_node[rr] = None
            node_to_reg.pop(r, None)

        old_nid = reg_to_node[dst]
        if old_nid is not None:
            node_to_reg.pop(old_nid, None)
        reg_to_node[dst] = nid
        node_to_reg[nid] = dst

    return program


def solve_puzzle(row_dict):
    starts = json.loads(row_dict["starting_values"])
    targets = json.loads(row_dict["targets"])
    vlim = int(row_dict["value_limit"])
    n_regs = int(row_dict["registers"])

    dag = DAG(starts, vlim)
    dag.ensure_one()
    # Add 2 if cheap
    if 2 not in dag.val_to_id and 2 <= vlim:
        dag.add_op("+", dag.val_to_id[1], dag.val_to_id[1])

    # Sort targets ascending so smaller targets can help larger targets
    sorted_targets = sorted(set(int(t) for t in targets))
    for t in sorted_targets:
        solve_target_beam(dag, t)

    prog = compile_dag(starts, dag, targets, n_regs)
    if prog is None:
        # Fallback: solve targets independently one by one using binary (uses <= 3 registers)
        dag2 = DAG(starts, vlim)
        for t in sorted_targets:
            dag2.ensure_val_binary(t)
        prog = compile_dag(starts, dag2, targets, n_regs)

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
    scored_score = run_dataset("Data/competition/puzzles.csv", "Model/model1/submission.csv")
    Path("Model/model1/score.txt").write_text(
        f"practice_puzzles_steps: {prac_score} (lower_bound: 5288)\n"
        f"puzzles_steps (local_cv): {scored_score} (sample_submission: 1490379)\n",
        encoding="utf-8",
    )
