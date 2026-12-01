import argparse
import collections
import json
import sys
import time
from pathlib import Path

import pandas as pd
from ortools.sat.python import cp_model

sys.path.insert(0, "Other")
from validator import validate_program

OPF = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b, "/": lambda a, b: a // b}


def extract_recipes(starts, num_regs, prog):
    regs = [None] * num_regs
    for i, v in enumerate(starts):
        regs[i] = int(v)
    recipes = []
    vals = set(int(v) for v in starts)
    for op, s1, s2, dst in prog:
        a, b = regs[s1], regs[s2]
        v = OPF[op](a, b)
        regs[dst] = v
        vals.add(v)
        if op in ("+", "*") and a > b:
            a, b = b, a
        recipes.append((v, op, a, b))
    return vals, recipes


def add_cross_bridges(vals, recipes_set, starts_set, limit):
    vlist = sorted(vals)
    vset = set(vlist)
    n = len(vlist)
    if n > 1400:
        return recipes_set, 0
    before = len(recipes_set)
    new_rec = set(recipes_set)
    for i in range(n):
        a = vlist[i]
        for j in range(i, n):
            b = vlist[j]
            s = a + b
            if s <= limit and s in vset and s not in starts_set:
                new_rec.add((s, "+", a, b))
            d = b - a
            if d > 0 and d in vset and d not in starts_set:
                new_rec.add((d, "-", b, a))
            if a > 1 and b > 1:
                p = a * b
                if p <= limit and p in vset and p not in starts_set:
                    new_rec.add((p, "*", a, b))
            if a > 1 and b % a == 0:
                q = b // a
                if q in vset and q not in starts_set:
                    new_rec.add((q, "/", b, a))
    return new_rec, len(new_rec) - before


def schedule_and_allocate(starts, targets, limit, num_regs, chosen_recipes):
    nodes = set(chosen_recipes.keys())
    deps = {}
    users = collections.defaultdict(set)
    for v, (op, a, b) in chosen_recipes.items():
        ds = set()
        if a in nodes:
            ds.add(a)
            users[a].add(v)
        if b in nodes:
            ds.add(b)
            users[b].add(v)
        deps[v] = ds

    for mode in range(6):
        indeg = {v: len(deps[v]) for v in nodes}
        rem_users = {v: len(users[v]) for v in nodes}
        ready = [v for v in nodes if indeg[v] == 0]
        order = []

        while ready:
            if mode == 0:
                def key0(v):
                    op, a, b = chosen_recipes[v]
                    freed = (1 if a in nodes and rem_users[a] == 1 else 0) + (1 if b in nodes and b != a and rem_users[b] == 1 else 0)
                    return ((1 if users[v] else 0) - freed, len(users[v]), v)
                ready.sort(key=key0)
            elif mode == 1:
                def key1(v):
                    op, a, b = chosen_recipes[v]
                    freed = (1 if a in nodes and rem_users[a] == 1 else 0) + (1 if b in nodes and b != a and rem_users[b] == 1 else 0)
                    return ((1 if users[v] else 0) - freed, -len(deps[v]), -v)
                ready.sort(key=key1)
            elif mode == 2:
                ready.sort(key=lambda v: (len(users[v]), -len(deps[v]), v))
            elif mode == 3:
                ready.sort(key=lambda v: (-sum(1 for u in deps[v] if rem_users[u] == 1), len(users[v]), v))
            elif mode == 4:
                ready.sort(key=lambda v: (len(users[v]) > 0, -v))
            else:
                ready.sort(key=lambda v: (v,))

            v = ready.pop(0)
            order.append(v)
            for p in deps[v]:
                rem_users[p] -= 1
            for u in users[v]:
                indeg[u] -= 1
                if indeg[u] == 0:
                    ready.append(u)

        if len(order) != len(nodes):
            continue

        last_use = {}
        for idx, v in enumerate(order):
            op, a, b = chosen_recipes[v]
            last_use[a] = idx
            last_use[b] = idx

        regs = [None] * num_regs
        val_to_reg = {}
        for i, sv in enumerate(starts):
            regs[i] = int(sv)
            val_to_reg[int(sv)] = i

        prog = []
        ok_alloc = True
        for idx, v in enumerate(order):
            op, a, b = chosen_recipes[v]
            ra = val_to_reg.get(a)
            rb = val_to_reg.get(b)
            if ra is None or rb is None:
                ok_alloc = False
                break
            dst = None
            for r in range(num_regs):
                if regs[r] is None:
                    dst = r
                    break
            if dst is None:
                for r in range(num_regs):
                    rv = regs[r]
                    lu = last_use.get(rv, -1)
                    if lu < idx or (lu == idx and (r == ra or r == rb)):
                        dst = r
                        break
            if dst is None:
                ok_alloc = False
                break
            old_v = regs[dst]
            if old_v is not None and val_to_reg.get(old_v) == dst:
                del val_to_reg[old_v]
            regs[dst] = v
            val_to_reg[v] = dst
            prog.append([op, ra, rb, dst])

        if ok_alloc:
            ok, _ = validate_program(starts, targets, limit, num_regs, prog)
            if ok:
                return prog
    return None


def solve_puzzle_cpsat(pid, p, progs, cur_best_len, time_limit=6.0, workers=2):
    starts = p["starts"]
    targets = p["targets"]
    limit = p["limit"]
    num_regs = p["regs"]
    starts_set = set(starts)
    targets_set = set(targets) - starts_set

    all_vals = set(starts)
    all_recipes = set()
    base_recipes = {}
    for pi, pr in enumerate(progs):
        vs, rs = extract_recipes(starts, num_regs, pr)
        all_vals |= vs
        all_recipes |= set(rs)
        if pi == 0:
            for v, op, a, b in rs:
                if v not in base_recipes and v not in starts_set:
                    base_recipes[v] = (v, op, a, b)

    all_recipes, n_bridges = add_cross_bridges(all_vals, all_recipes, starts_set, limit)

    # Compute canonical min-depth rank from starts via BFS/Bellman-Ford so keeping only
    # recipes with max(rank[a], rank[b]) < rank[v] guarantees strict acyclicity with ZERO ord_v vars!
    rank = {s: 0 for s in starts_set}
    # Use program-0 topological depth as tie-breaker/seed so base M40 DAG is 100% preserved
    changed_r = True
    while changed_r:
        changed_r = False
        for v, op, a, b in all_recipes:
            if a in rank and b in rank:
                nr = max(rank[a], rank[b]) + 1
                if v not in rank or nr < rank[v]:
                    rank[v] = nr
                    changed_r = True

    in_edges = collections.defaultdict(list)
    for rec in all_recipes:
        v, op, a, b = rec
        if v not in starts_set and v in rank and a in rank and b in rank:
            if max(rank[a], rank[b]) < rank[v]:
                in_edges[v].append(rec)

    nodes = sorted(in_edges.keys())
    if not targets_set.issubset(in_edges.keys()):
        return None, {"status": "NO_TGT"}

    model = cp_model.CpModel()
    x = {v: model.NewBoolVar(f"x_{i}") for i, v in enumerate(nodes)}

    y_vars = {}
    for v in nodes:
        edges = in_edges[v]
        ys = []
        for idx, rec in enumerate(edges):
            _, op, a, b = rec
            yv = model.NewBoolVar(f"y_{v}_{idx}")
            y_vars[rec] = yv
            ys.append(yv)
            if a not in starts_set:
                model.AddImplication(yv, x[a])
            if b not in starts_set and b != a:
                model.AddImplication(yv, x[b])
        model.Add(sum(ys) == x[v])

    for t in targets_set:
        model.Add(x[t] == 1)

    total_nodes = sum(x.values())
    model.Add(total_nodes <= cur_best_len - 1)
    model.Minimize(total_nodes)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = workers
    status = solver.Solve(model)
    sname = solver.StatusName(status)
    info = {"status": sname, "nodes": len(nodes), "edges": len(y_vars), "bridges": n_bridges}
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, info

    chosen = {}
    for rec, yv in y_vars.items():
        if solver.Value(yv) == 1:
            v, op, a, b = rec
            chosen[v] = (op, a, b)

    info["dag_len"] = len(chosen)
    prog = schedule_and_allocate(starts, targets, limit, num_regs, chosen)
    if prog is not None and len(prog) < cur_best_len:
        info["alloc"] = "OK"
        return prog, info
    info["alloc"] = "FAIL_48REG"
    return None, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-len", type=int, default=50)
    ap.add_argument("--max-len", type=int, default=180)
    ap.add_argument("--limit-puzzles", type=int, default=40)
    ap.add_argument("--time", type=float, default=6.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="Other/cpsat_m41_wins.jsonl")
    args = ap.parse_args()

    t0 = time.time()
    puz_df = pd.read_csv("Data/competition/puzzles.csv").set_index("id")
    m40_df = pd.read_csv("Model/model40/submission.csv").set_index("id")
    m39_df = pd.read_csv("Model/model39/submission.csv").set_index("id")
    fams = json.loads(Path("Data/external/rosswade/families.json").read_text())

    bank = collections.defaultdict(list)
    for ln in open("Other/lineage_bank.jsonl", "r", encoding="utf-8"):
        if ln.strip():
            obj = json.loads(ln)
            for lin in obj["lineages"]:
                bank[obj["id"]].append(lin["program"])
    if Path("Other/rudolph_m41_basins.jsonl").exists():
        for ln in open("Other/rudolph_m41_basins.jsonl", "r", encoding="utf-8"):
            if ln.strip():
                obj = json.loads(ln)
                bank[obj["id"]].append(obj["program"])

    cands = []
    for pid in puz_df.index:
        p40 = json.loads(m40_df.loc[pid, "program"])
        p39 = json.loads(m39_df.loc[pid, "program"])
        changed = 1 if len(p40) < len(p39) else 0
        if args.min_len <= len(p40) <= args.max_len:
            cands.append((-changed, len(p40), pid))
    cands.sort()
    target_pids = [x[2] for x in cands[:args.limit_puzzles]]

    wins = 0
    tot_gain = 0
    st_cnt = collections.Counter()
    out_path = Path(args.out)
    for idx, pid in enumerate(target_pids):
        row = puz_df.loc[pid]
        p = {
            "starts": json.loads(row.starting_values),
            "targets": json.loads(row.targets),
            "limit": int(row.value_limit),
            "regs": int(row.registers),
        }
        p40 = json.loads(m40_df.loc[pid, "program"])
        p39 = json.loads(m39_df.loc[pid, "program"])
        progs = [p40, p39] + bank[pid][:6]
        res, info = solve_puzzle_cpsat(pid, p, progs, len(p40), time_limit=args.time, workers=args.workers)
        st_cnt[info["status"]] += 1
        if res is not None:
            gain = len(p40) - len(res)
            wins += 1
            tot_gain += gain
            with open(out_path, "a", encoding="utf-8") as fw:
                fw.write(json.dumps({"id": pid, "family": fams.get(pid, "?"), "old_len": len(p40), "len": len(res), "gain": gain, "program": res}, separators=(",", ":")) + "\n")
            print(f"[{time.time()-t0:6.1f}s] CPSAT_WIN {pid} ({fams.get(pid,'?')}): {len(p40)}->{len(res)} (-{gain}) {info}", flush=True)
        elif info.get("alloc") == "FAIL_48REG":
            print(f"[{time.time()-t0:6.1f}s] CPSAT_DAG_WIN_REG_FAIL {pid}: {len(p40)}->{info['dag_len']} {info}", flush=True)
        if (idx + 1) % 10 == 0:
            print(f"[{time.time()-t0:6.1f}s] checked={idx+1}/{len(target_pids)} wins={wins} gain={tot_gain} statuses={dict(st_cnt)}", flush=True)

    print(f"CPSAT_DONE elapsed={time.time()-t0:.1f}s checked={len(target_pids)} wins={wins} gain={tot_gain} statuses={dict(st_cnt)}", flush=True)


if __name__ == "__main__":
    main()
