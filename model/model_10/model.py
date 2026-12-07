import bisect
import json
import math
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from ortools.sat.python import cp_model
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Other"))
from validator import validate_program

SMALL_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97)


class DAG:
    def __init__(self, starting_values, value_limit):
        self.value_limit = int(value_limit)
        self.nodes = []
        self.val_to_id = {}
        self.one_step = {}
        for v in starting_values:
            v = int(v)
            if v not in self.val_to_id:
                nid = len(self.nodes)
                self.nodes.append((v, None, -1, -1))
                self.val_to_id[v] = nid
        for nid in range(len(self.nodes)):
            self._record_one_step(nid)

    def _record_one_step(self, nid):
        if len(self.nodes) > 150:
            return
        a = self.nodes[nid][0]
        vlim = self.value_limit
        one = self.one_step
        v2i = self.val_to_id
        for j in range(nid + 1):
            b = self.nodes[j][0]
            s = a + b
            if s <= vlim and s not in v2i and s not in one:
                one[s] = ("+", nid, j)
            if a > b:
                d = a - b
                if d not in v2i and d not in one:
                    one[d] = ("-", nid, j)
            elif b > a:
                d = b - a
                if d not in v2i and d not in one:
                    one[d] = ("-", j, nid)
            if a >= 2 and b >= 2:
                p = a * b
                if p <= vlim and p not in v2i and p not in one:
                    one[p] = ("*", nid, j)
            if b >= 2 and a % b == 0:
                q = a // b
                if q not in v2i and q not in one:
                    one[q] = ("/", nid, j)
            elif a >= 2 and b % a == 0:
                q = b // a
                if q not in v2i and q not in one:
                    one[q] = ("/", j, nid)
            elif a == b and 1 not in v2i and 1 not in one:
                one[1] = ("/", nid, j)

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
        self.one_step.pop(res, None)
        self._record_one_step(nid)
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
        if target in self.one_step:
            return self.one_step[target]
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

    def find_two_step(self, target):
        one = self.one_step
        vlim = self.value_limit
        for v, vid in self.val_to_id.items():
            u = target - v
            if u >= 1 and u in one:
                return (u, "+", True, vid)
            u = target + v
            if u <= vlim and u in one:
                return (u, "-", True, vid)
            if v > target:
                u = v - target
                if u in one:
                    return (u, "-", False, vid)
            if v >= 2 and target % v == 0:
                u = target // v
                if u in one:
                    return (u, "*", True, vid)
            if v >= 2 and target <= vlim // v:
                u = target * v
                if u in one:
                    return (u, "/", True, vid)
        return None


def build_small_table(starts, vlim, limit=2048, max_steps=4):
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
                s = a + b
                if s <= limit and s <= vlim and s not in table:
                    table[s] = (step, "+", a, b)
                    new_vals.append(s)
                if a > b:
                    d = a - b
                    if d not in table:
                        table[d] = (step, "-", a, b)
                        new_vals.append(d)
                elif b > a:
                    d = b - a
                    if d not in table:
                        table[d] = (step, "-", b, a)
                        new_vals.append(d)
                if a >= 2 and b >= 2:
                    p = a * b
                    if p <= limit and p <= vlim and p not in table:
                        table[p] = (step, "*", a, b)
                        new_vals.append(p)
                if b >= 2 and a % b == 0:
                    q = a // b
                    if q not in table:
                        table[q] = (step, "/", a, b)
                        new_vals.append(q)
                if a >= 2 and b % a == 0:
                    q = b // a
                    if q not in table:
                        table[q] = (step, "/", b, a)
                        new_vals.append(q)
            if len(table) >= limit:
                break
        if not new_vals or len(table) >= limit:
            break
        frontier = new_vals[:250]
    return table


def optimize_dag_lns(starting_values, dag, targets):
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

    old_to_new = {}
    nodes = []
    for nid in sorted(needed):
        val, op, l, r = dag.nodes[nid]
        old_to_new[nid] = len(nodes)
        if op is None:
            nodes.append([val, None, -1, -1])
        else:
            nodes.append([val, op, old_to_new[l], old_to_new[r]])

    N = len(nodes)
    if N <= len(starting_values) + 2:
        return dag

    children = [[] for _ in range(N)]
    for i, (val, op, l, r) in enumerate(nodes):
        if op is not None:
            children[l].append(i)
            if r != l:
                children[r].append(i)

    val_to_idx = {nodes[i][0]: i for i in range(N)}
    vlim = dag.value_limit
    changed = True
    passes = 0
    while changed and passes < 2:
        changed = False
        passes += 1
        for i in range(N):
            val, op, l, r = nodes[i]
            if op is None:
                continue
            l_excl = (nodes[l][1] is not None and len(children[l]) == 1)
            r_excl = (nodes[r][1] is not None and len(children[r]) == 1)
            if not (l_excl or r_excl):
                continue

            desc = {i}
            q = [i]
            while q:
                u = q.pop()
                for ch in children[u]:
                    if ch not in desc:
                        desc.add(ch)
                        q.append(ch)

            found = None
            for j in range(N):
                if j in desc:
                    continue
                a = nodes[j][0]
                b = val - a
                if b >= 1 and b in val_to_idx and val_to_idx[b] not in desc:
                    found = ("+", j, val_to_idx[b])
                    break
                if a > val:
                    b = a - val
                    if b in val_to_idx and val_to_idx[b] not in desc:
                        found = ("-", j, val_to_idx[b])
                        break
                b = val + a
                if b <= vlim and b in val_to_idx and val_to_idx[b] not in desc:
                    found = ("-", val_to_idx[b], j)
                    break
                if a >= 2 and val % a == 0:
                    b = val // a
                    if b in val_to_idx and val_to_idx[b] not in desc:
                        found = ("*", j, val_to_idx[b])
                        break
                if a >= 2 and val <= vlim // a:
                    b = val * a
                    if b in val_to_idx and val_to_idx[b] not in desc:
                        found = ("/", val_to_idx[b], j)
                        break

            if found is not None:
                nop, nl, nr = found
                if nl == l and nr == r and nop == op:
                    continue
                if i in children[l]:
                    children[l].remove(i)
                if r != l and i in children[r]:
                    children[r].remove(i)
                nodes[i] = [val, nop, nl, nr]
                children[nl].append(i)
                if nr != nl:
                    children[nr].append(i)
                changed = True

    in_deg = [0 if nodes[i][1] is None else (1 if nodes[i][2] == nodes[i][3] else 2) for i in range(N)]
    ready = [i for i in range(N) if in_deg[i] == 0]
    new_dag = DAG(starting_values, vlim)
    done = set()
    for i in range(N):
        if nodes[i][1] is None:
            done.add(i)
            for ch in children[i]:
                in_deg[ch] -= 1
                if in_deg[ch] == 0:
                    ready.append(ch)
    while ready:
        i = ready.pop(0)
        if i in done:
            continue
        val, op, l, r = nodes[i]
        if op is not None:
            av, bv = nodes[l][0], nodes[r][0]
            new_dag.add_op(op, new_dag.val_to_id[av], new_dag.val_to_id[bv])
        done.add(i)
        for ch in children[i]:
            in_deg[ch] -= 1
            if in_deg[ch] == 0:
                ready.append(ch)
    return new_dag


def lns_target_resolve(starts, dag, targets):
    target_set = set(int(t) for t in targets)
    cur_dag = optimize_dag_lns(starts, dag, targets)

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

        red_dag = DAG(starts, cur_dag.value_limit)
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


def compile_dag_smart(starting_values, dag, targets, num_registers):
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

    node_to_reg = {}
    reg_to_node = [None] * num_registers
    for r_idx, v in enumerate(starting_values):
        nid = dag.val_to_id[int(v)]
        if nid not in node_to_reg:
            node_to_reg[nid] = r_idx
            reg_to_node[r_idx] = nid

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

    rem_uses = {nid: 0 for nid in needed}
    for nid in op_nodes:
        _, op, l, r = dag.nodes[nid]
        rem_uses[l] += 1
        rem_uses[r] += 1

    ready = [nid for nid, deg in in_deg.items() if deg == 0]
    schedule = []
    while ready:
        best_i = 0
        best_score = -10**9
        for idx, nid in enumerate(ready):
            _, op, l, r = dag.nodes[nid]
            freed = (1 if rem_uses[l] == 1 else 0) + (1 if (r != l and rem_uses[r] == 1) or (r == l and rem_uses[l] == 2) else 0)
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
        best_r = None
        best_nu = -1
        for i, rn in enumerate(reg_to_node):
            if rn in protected:
                continue
            nu = next_use(rn, pos)
            if dag.nodes[rn][1] is None:
                nu = -1
            if nu > best_nu:
                best_nu = nu
                best_r = i
        if best_r is None:
            for i, rn in enumerate(reg_to_node):
                if rn not in protected:
                    return i
            return 0
        return best_r

    for pos, nid in enumerate(schedule):
        _, op, l, r = dag.nodes[nid]
        rl = ensure_in_reg(l, pos, {r})
        rr = ensure_in_reg(r, pos, {l})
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


def run_strategy_dag(starts, targets, vlim, small_table, extra_divs, order_mode, est_mode, seed_pairwise):
    dag = DAG(starts, vlim)
    dag.ensure_one()
    if 2 not in dag.val_to_id and 2 <= vlim:
        dag.add_op("+", dag.val_to_id[1], dag.val_to_id[1])

    base_ids = [dag.val_to_id[s] for s in set(starts) if s >= 2]
    if base_ids:
        if seed_pairwise and len(base_ids) <= 5:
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

    def solve_target(target):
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
        if len(divs) > 70:
            step = max(1, len(divs) // 40)
            divs = sorted(set(divs[:20] + divs[::step] + divs[-20:]))
        # Also include top 12 1-step products >= 100
        one_divs = sorted((v for v in dag.one_step if v >= 100), reverse=True)[:12]

        memo = {}
        budget = [280]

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

            for p in SMALL_PRIMES:
                if p < x and x % p == 0:
                    q = x // p
                    pc = 0 if p in dag.val_to_id else (small_table[p][0] if p in small_table else p.bit_length())
                    cands.append((1 + pc + est_cost(q), "MF", q, p))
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
            for c in cands[:3]:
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

    remaining = sorted(set(targets), reverse=(order_mode == "desc"))
    while remaining:
        progressed = False
        for i, t in enumerate(remaining):
            if t in dag.val_to_id or dag.find_one_step(t) is not None or dag.find_two_step(t) is not None:
                solve_target(t)
                remaining.pop(i)
                progressed = True
                break
        if progressed:
            continue
        if order_mode == "nearest" and len(remaining) > 1:
            v_list = list(dag.val_to_id.keys())
            best_i = min(range(len(remaining)), key=lambda idx: min(abs(remaining[idx] - v) for v in v_list))
            t = remaining.pop(best_i)
        elif order_mode == "largest_first":
            t = remaining.pop(-1)
        else:
            t = remaining.pop(0)
        solve_target(t)

    return lns_target_resolve(starts, dag, targets)


def cpsat_optimize_dags(starts, targets, vlim, n_regs, dags, time_limit=0.30):
    start_set = set(int(s) for s in starts)
    target_set = set(int(t) for t in targets)

    recipes = set()
    all_vals = set(start_set)
    for dag in dags:
        for nid in range(len(dag.nodes)):
            val, op, l, r = dag.nodes[nid]
            all_vals.add(val)
            if op is not None:
                recipes.add((val, op, dag.nodes[l][0], dag.nodes[r][0]))

    if len(all_vals) > 850:
        return None

    sorted_vals = sorted(all_vals)
    val_set = all_vals
    for v in sorted_vals:
        if v in start_set:
            continue
        for a in sorted_vals:
            if a < v:
                b = v - a
                if b in val_set:
                    recipes.add((v, "+", a, b))
            if a > v:
                b = a - v
                if b in val_set:
                    recipes.add((v, "-", a, b))
            if a >= 2 and v % a == 0:
                b = v // a
                if b in val_set:
                    recipes.add((v, "*", a, b))
            if a >= 2 and v <= vlim // a:
                b = v * a
                if b in val_set:
                    recipes.add((v, "/", b, a))

    val_list = sorted_vals
    val_idx = {v: i for i, v in enumerate(val_list)}
    N = len(val_list)

    recipes_by_res = {i: [] for i in range(N)}
    recipe_list = list(recipes)
    for r_i, (res, op, a, b) in enumerate(recipe_list):
        recipes_by_res[val_idx[res]].append(r_i)

    model = cp_model.CpModel()
    use = [model.NewBoolVar(f"u_{i}") for i in range(N)]
    rank = [model.NewIntVar(0, N, f"rk_{i}") for i in range(N)]
    pick = [model.NewBoolVar(f"p_{i}") for i in range(len(recipe_list))]

    for i, v in enumerate(val_list):
        if v in start_set:
            model.Add(use[i] == 1)
            model.Add(rank[i] == 0)
        elif v in target_set:
            model.Add(use[i] == 1)

    for i, v in enumerate(val_list):
        if v in start_set:
            continue
        r_ids = recipes_by_res[i]
        if not r_ids:
            model.Add(use[i] == 0)
        else:
            model.Add(sum(pick[r_i] for r_i in r_ids) >= use[i])

    for r_i, (res, op, a, b) in enumerate(recipe_list):
        iv = val_idx[res]
        ia = val_idx[a]
        ib = val_idx[b]
        model.AddImplication(pick[r_i], use[ia])
        model.AddImplication(pick[r_i], use[ib])
        model.Add(rank[iv] >= rank[ia] + 1).OnlyEnforceIf(pick[r_i])
        model.Add(rank[iv] >= rank[ib] + 1).OnlyEnforceIf(pick[r_i])

    model.Minimize(sum(use[i] for i, v in enumerate(val_list) if v not in start_set))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = 1
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None

    chosen_nodes = []
    for i, v in enumerate(val_list):
        if v not in start_set and solver.BooleanValue(use[i]):
            rk = solver.Value(rank[i])
            chosen_rec = None
            for r_i in recipes_by_res[i]:
                if solver.BooleanValue(pick[r_i]):
                    chosen_rec = recipe_list[r_i]
                    break
            if chosen_rec is None:
                return None
            chosen_nodes.append((rk, v, chosen_rec))
    chosen_nodes.sort(key=lambda x: x[0])

    opt_dag = DAG(starts, vlim)
    for _, v, (res, op, a, b) in chosen_nodes:
        if a not in opt_dag.val_to_id or b not in opt_dag.val_to_id:
            return None
        opt_dag.add_op(op, opt_dag.val_to_id[a], opt_dag.val_to_id[b])

    if not all(t in opt_dag.val_to_id for t in target_set):
        return None
    opt_dag = lns_target_resolve(starts, opt_dag, targets)
    return compile_dag_smart(starts, opt_dag, targets, n_regs)


def solve_puzzle(row_dict):
    starts = [int(x) for x in json.loads(row_dict["starting_values"])]
    targets = [int(x) for x in json.loads(row_dict["targets"])]
    vlim = int(row_dict["value_limit"])
    n_regs = int(row_dict["registers"])

    small_table = build_small_table(starts, vlim, limit=2048, max_steps=4)

    u_targets = sorted(set(targets))
    gcds = set()
    for i in range(len(u_targets)):
        for j in range(i + 1, len(u_targets)):
            g = math.gcd(u_targets[i], u_targets[j])
            if g >= 100:
                gcds.add(g)
    extra_divs = sorted(gcds, reverse=True)[:10]

    strategies = [
        ("asc", "bit", False),
        ("asc", "log", False),
        ("asc", "bit", True),
        ("asc", "log", True),
        ("nearest", "bit", True),
        ("nearest", "log", True),
        ("desc", "bit", True),
        ("largest_first", "log", False),
    ]
    dags = []
    best_prog = None
    for order_mode, est_mode, seed_pw in strategies:
        dag = run_strategy_dag(starts, targets, vlim, small_table, extra_divs, order_mode, est_mode, seed_pw)
        dags.append(dag)
        prog = compile_dag_smart(starts, dag, targets, n_regs)
        if best_prog is None or len(prog) < len(best_prog):
            best_prog = prog

    opt_prog = cpsat_optimize_dags(starts, targets, vlim, n_regs, dags, time_limit=0.30)
    if opt_prog is not None and len(opt_prog) < len(best_prog):
        ok, _ = validate_program(starts, targets, vlim, n_regs, opt_prog)
        if ok:
            best_prog = opt_prog

    ok, info = validate_program(starts, targets, vlim, n_regs, best_prog)
    if not ok:
        raise RuntimeError(f"Validation failed on {row_dict['id']}: {info}")
    return row_dict["id"], best_prog, info


def run_dataset(csv_path, out_sub_path=None):
    t0 = time.time()
    df = pd.read_csv(csv_path)
    rows = df.to_dict("records")
    with ProcessPoolExecutor() as ex:
        results = list(ex.map(solve_puzzle, rows, chunksize=10))
    total_steps = sum(r[2] for r in results)
    elapsed = time.time() - t0
    print(f"{csv_path}: solved {len(results)} puzzles in {elapsed:.1f}s | total_steps={total_steps}", flush=True)
    if out_sub_path:
        sub = pd.DataFrame([{"id": pid, "program": json.dumps(prog, separators=(",", ":"))} for pid, prog, _ in results])
        sub.to_csv(out_sub_path, index=False)
        print(f"Saved submission to {out_sub_path}", flush=True)
    return total_steps


if __name__ == "__main__":
    prac_score = run_dataset("Data/competition/practice_puzzles.csv")
    scored_score = run_dataset("Data/competition/puzzles.csv", "Model/model10/submission.csv")
    Path("Model/model10/score.txt").write_text(
        f"practice_puzzles_steps: {prac_score} (model8: 50065, lower_bound: 5288)\n"
        f"puzzles_steps (local_cv): {scored_score} (model8: 236448)\n",
        encoding="utf-8",
    )
