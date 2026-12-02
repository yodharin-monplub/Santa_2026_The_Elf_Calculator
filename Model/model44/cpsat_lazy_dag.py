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
    recipes = set()
    vals = set(int(v) for v in starts)
    for op, s1, s2, dst in prog:
        a, b = regs[s1], regs[s2]
        v = OPF[op](a, b)
        regs[dst] = v
        vals.add(v)
        if op in ("+", "*") and a > b:
            a, b = b, a
        recipes.add((v, op, a, b))
    return vals, recipes


def add_cross_bridges(vals, recipes_set, starts_set, limit):
    vlist = sorted(vals)
    vset = set(vlist)
    n = len(vlist)
    if n > 1500:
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
            if a > 1 and b > 1:
                p = a * b
                if p <= limit and p in vset and p not in starts_set:
                    new_rec.add((p, "*", a, b))
    return new_rec, len(new_rec) - before


def find_cycles(chosen, starts_set):
    # chosen: dict v -> (op, a, b)
    # Find elementary directed cycles in dependency graph (v depends on a, b)
    WHITE, GRAY, BLACK = 0, 1, 2
    color = {v: WHITE for v in chosen}
    parent = {}
    cycles = []

    def dfs(u):
        color[u] = GRAY
        op, a, b = chosen[u]
        for dep in (a, b):
            if dep in starts_set or dep not in chosen:
                continue
            if color[dep] == GRAY:
                # Reconstruct cycle from u back to dep
                cyc = [dep]
                cur = u
                while cur != dep:
                    cyc.append(cur)
                    cur = parent[cur]
                cycles.append(cyc)
            elif color[dep] == WHITE:
                parent[dep] = u
                dfs(dep)
        color[u] = BLACK

    for v in chosen:
        if color[v] == WHITE:
            dfs(v)
    return cycles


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
                ready.sort(key=lambda v: ((1 if users[v] else 0) - ((1 if chosen_recipes[v][1] in nodes and rem_users[chosen_recipes[v][1]] == 1 else 0) + (1 if chosen_recipes[v][2] in nodes and chosen_recipes[v][2] != chosen_recipes[v][1] and rem_users[chosen_recipes[v][2]] == 1 else 0)), len(users[v]), v))
            elif mode == 1:
                ready.sort(key=lambda v: ((1 if users[v] else 0) - ((1 if chosen_recipes[v][1] in nodes and rem_users[chosen_recipes[v][1]] == 1 else 0) + (1 if chosen_recipes[v][2] in nodes and chosen_recipes[v][2] != chosen_recipes[v][1] and rem_users[chosen_recipes[v][2]] == 1 else 0)), -len(deps[v]), -v))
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
            ra, rb = val_to_reg.get(a), val_to_reg.get(b)
            if ra is None or rb is None:
                ok_alloc = False
                break
            dst = next((r for r in range(num_regs) if regs[r] is None), None)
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


def solve_lazy_cpsat(pid, p, progs, cur_best_len, time_budget=6.0, workers=4):
    t_start = time.time()
    starts, targets, limit, num_regs = p["starts"], p["targets"], p["limit"], p["regs"]
    starts_set = set(starts)
    targets_set = set(targets) - starts_set

    all_vals = set(starts)
    all_recipes = set()
    for pr in progs:
        vs, rs = extract_recipes(starts, num_regs, pr)
        all_vals |= vs
        all_recipes |= rs

    all_recipes, n_bridges = add_cross_bridges(all_vals, all_recipes, starts_set, limit)

    # Filter out trivial self-loops (a == v or b == v)
    in_edges = collections.defaultdict(list)
    for rec in all_recipes:
        v, op, a, b = rec
        if v not in starts_set and a != v and b != v:
            in_edges[v].append(rec)

    nodes = sorted(in_edges.keys())
    if not targets_set.issubset(in_edges.keys()):
        return None, {"status": "NO_TGT"}

    model = cp_model.CpModel()
    x = {v: model.NewBoolVar(f"x_{i}") for i, v in enumerate(nodes)}
    y_vars = {}
    for v in nodes:
        ys = []
        for idx, rec in enumerate(in_edges[v]):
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

    cuts = 0
    while time.time() - t_start < time_budget and cuts < 40:
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = max(0.5, time_budget - (time.time() - t_start))
        solver.parameters.num_search_workers = workers
        status = solver.Solve(model)
        sname = solver.StatusName(status)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return None, {"status": sname, "nodes": len(nodes), "edges": len(y_vars), "bridges": n_bridges, "cuts": cuts}

        chosen = {}
        chosen_recs = {}
        for rec, yv in y_vars.items():
            if solver.Value(yv) == 1:
                v, op, a, b = rec
                chosen[v] = (op, a, b)
                chosen_recs[v] = rec

        cycles = find_cycles(chosen, starts_set)
        if not cycles:
            prog = schedule_and_allocate(starts, targets, limit, num_regs, chosen)
            info = {"status": sname, "dag_len": len(chosen), "nodes": len(nodes), "bridges": n_bridges, "cuts": cuts}
            if prog is not None and len(prog) < cur_best_len:
                info["alloc"] = "OK"
                return prog, info
            info["alloc"] = "FAIL_48REG"
            return None, info

        # Add lazy cycle-elimination cuts for all detected cycles
        for cyc in cycles:
            cyc_y = [y_vars[chosen_recs[v]] for v in cyc]
            model.Add(sum(cyc_y) <= len(cyc_y) - 1)
            cuts += 1

    return None, {"status": "CUT_LIMIT", "nodes": len(nodes), "bridges": n_bridges, "cuts": cuts}


def main():
    t0 = time.time()
    puz_df = pd.read_csv("Data/competition/puzzles.csv").set_index("id")
    m43_df = pd.read_csv("Model/model43/submission.csv").set_index("id")
    fams = json.loads(Path("Data/external/rosswade/families.json").read_text())

    bank = collections.defaultdict(list)
    for ln in open("Other/lineage_bank.jsonl", "r", encoding="utf-8"):
        if ln.strip():
            obj = json.loads(ln)
            for lin in obj["lineages"]:
                bank[obj["id"]].append(lin["program"])

    bank_df = pd.read_csv("Data/external/georgymamarin_bank/bank.csv")
    low_j = bank_df.groupby("id")["value_jaccard_to_best"].min().sort_values()
    target_pids = [pid for pid in low_j.index if pid in puz_df.index and len(json.loads(m43_df.loc[pid, "program"])) >= 40][:150]

    wins, tot_gain = 0, 0
    st_cnt = collections.Counter()
    out_path = Path("Other/cpsat_lazy_m44_wins.jsonl")
    for idx, pid in enumerate(target_pids):
        row = puz_df.loc[pid]
        p = {"starts": json.loads(row.starting_values), "targets": json.loads(row.targets), "limit": int(row.value_limit), "regs": int(row.registers)}
        p43 = json.loads(m43_df.loc[pid, "program"])
        progs = [p43] + [pr for pr in bank[pid] if pr != p43][:8]
        res, info = solve_lazy_cpsat(pid, p, progs, len(p43), time_budget=5.0, workers=4)
        st_cnt[info["status"]] += 1
        if res is not None:
            gain = len(p43) - len(res)
            wins += 1; tot_gain += gain
            with open(out_path, "a", encoding="utf-8") as fw:
                fw.write(json.dumps({"id": pid, "family": fams.get(pid, "?"), "old_len": len(p43), "len": len(res), "gain": gain, "program": res}, separators=(",", ":")) + "\n")
            print(f"[{time.time()-t0:6.1f}s] LAZY_CPSAT_WIN {pid} ({fams.get(pid,'?')}): {len(p43)}->{len(res)} (-{gain}) {info}", flush=True)
        elif info.get("alloc") == "FAIL_48REG":
            print(f"[{time.time()-t0:6.1f}s] LAZY_CPSAT_REG_FAIL {pid}: {len(p43)}->{info['dag_len']} {info}", flush=True)
        if (idx + 1) % 25 == 0:
            print(f"[{time.time()-t0:6.1f}s] checked={idx+1}/{len(target_pids)} wins={wins} gain={tot_gain} statuses={dict(st_cnt)}", flush=True)
    print(f"LAZY_CPSAT_DONE elapsed={time.time()-t0:.1f}s checked={len(target_pids)} wins={wins} gain={tot_gain} statuses={dict(st_cnt)}", flush=True)


if __name__ == "__main__":
    main()
