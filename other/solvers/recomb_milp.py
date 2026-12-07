#!/usr/bin/env python3
"""
Model 48 - recomb_milp.py: Cross-Lineage ValueSet & Recipe Recombination
Hybrid Phase A (Lineage-Preserving Strict-Rank CP-SAT) + Phase B (HiGHS MILP with
Lazy Steiner-DAG Cutsets), Cross-Basin Bridges, Distributive Fresh Anchors a*(b+-c),
and sched_v2 48-Register Scheduling + Other/validator.py strict verification.

Usage:
  /home/ai3/.venv_santa/bin/python other/solvers/recomb_milp.py --workers 6 --time 2.5 --sched-time 2.0
"""

import argparse
import collections
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from ortools.sat.python import cp_model
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

sys.path.insert(0, "other")
from validator import validate_program

OPF = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: a // b,
}


def extract_recipes(starts, num_regs, prog):
    regs = [None] * num_regs
    for i, v in enumerate(starts):
        regs[i] = int(v)
    recipes = set()
    vals = set(int(v) for v in starts)
    ord_map = {int(v): 0 for v in starts}
    for step_idx, (op, s1, s2, dst) in enumerate(prog, 1):
        a, b = regs[s1], regs[s2]
        v = OPF[op](a, b)
        regs[dst] = v
        vals.add(v)
        if v not in ord_map:
            ord_map[v] = step_idx * 1000
        if op in ("+", "*") and a > b:
            a, b = b, a
        recipes.add((v, op, a, b))
    return vals, recipes, ord_map


def add_cross_bridges(vals, recipes_set, starts_set, limit, include_inv=True, max_pool=1200):
    vlist = sorted(vals)
    vset = set(vlist)
    n = len(vlist)
    if n > max_pool:
        return recipes_set, 0
    before = len(recipes_set)
    new_rec = set(recipes_set)
    for i in range(n):
        a = vlist[i]
        lim_sub = limit - a
        lim_mul = limit // a if a > 0 else 0
        for j in range(i, n):
            b = vlist[j]
            if b <= lim_sub:
                s = a + b
                if s in vset and s not in starts_set:
                    new_rec.add((s, "+", a, b))
            if a > 1 and b > 1 and b <= lim_mul:
                p = a * b
                if p in vset and p not in starts_set:
                    new_rec.add((p, "*", a, b))
            if include_inv:
                d = b - a
                if d > 0 and d in vset and d not in starts_set:
                    new_rec.add((d, "-", b, a))
                if a > 1 and b > 1 and b % a == 0:
                    q = b // a
                    if q in vset and q not in starts_set:
                        new_rec.add((q, "/", b, a))
    return new_rec, len(new_rec) - before


def add_distributive_anchors(vals, recipes_set, starts_set, targets_set, p0_vals, limit, max_anchors=160):
    """
    Add distributive / factor-cancellation fresh anchors w = b +- c whenever
    x1 = a * b and x2 = a * c exist in V_pool and z = x1 +- x2 exists in V_pool.
    """
    vset = set(vals)
    mult_by_a = collections.defaultdict(list)
    for v, op, a, b in recipes_set:
        if op == "*" and a > 1 and b > 1:
            mult_by_a[a].append((v, b))
            if b != a:
                mult_by_a[b].append((v, a))

    cand_anchors = []
    seen_w = set()
    added_direct = 0
    for a, pairs in mult_by_a.items():
        if len(pairs) < 2:
            continue
        uniq = list(dict.fromkeys(pairs))
        if len(uniq) > 36:
            uniq.sort(key=lambda xb: (0 if xb[0] in targets_set else (1 if xb[0] in p0_vals else 2), xb[0]))
            uniq = uniq[:36]
        m = len(uniq)
        for i in range(m):
            x1, b1 = uniq[i]
            for j in range(i + 1, m):
                x2, b2 = uniq[j]
                if b1 == b2:
                    continue
                if x1 <= limit - x2:
                    z = x1 + x2
                    if z in vset and z not in starts_set and b1 <= limit - b2:
                        w = b1 + b2
                        if w not in vset and w not in seen_w:
                            prio = (0 if z in targets_set else (1 if z in p0_vals else 2), a == 2)
                            cand_anchors.append((prio, w, (w, "+", min(b1, b2), max(b1, b2)), (z, "*", min(a, w), max(a, w))))
                            seen_w.add(w)
                        elif w in vset and z not in starts_set:
                            recipes_set.add((z, "*", min(a, w), max(a, w)))
                            added_direct += 1
                if x1 != x2:
                    z = abs(x1 - x2)
                    if z in vset and z not in starts_set:
                        w = abs(b1 - b2)
                        hi_b, lo_b = (b1, b2) if b1 > b2 else (b2, b1)
                        if w > 0 and w not in vset and w not in seen_w:
                            prio = (0 if z in targets_set else (1 if z in p0_vals else 2), a == 2)
                            cand_anchors.append((prio, w, (w, "-", hi_b, lo_b), (z, "*", min(a, w), max(a, w))))
                            seen_w.add(w)
                        elif w > 0 and w in vset and z not in starts_set:
                            recipes_set.add((z, "*", min(a, w), max(a, w)))
                            added_direct += 1

    cand_anchors.sort(key=lambda item: item[0])
    added_vals = set()
    added_recs = set(recipes_set)
    for _, w, rw, rz in cand_anchors[:max_anchors]:
        added_vals.add(w)
        added_recs.add(rw)
        added_recs.add(rz)
    return vals | added_vals, added_recs, len(added_vals) + added_direct


def reachable_closure_subset(starts_set, targets_set, v_subset, in_edges):
    """Return topological order of reachable subset of v_subset covering targets, or None."""
    avail = set(starts_set)
    cand = [v for v in v_subset if v not in starts_set]
    changed = True
    order = []
    while changed:
        changed = False
        rem = []
        for v in cand:
            ok = False
            for _, op, a, b in in_edges[v]:
                if a in avail and b in avail:
                    ok = True
                    break
            if ok:
                avail.add(v)
                order.append(v)
                changed = True
            else:
                rem.append(v)
        cand = rem
    if targets_set.issubset(avail):
        return order
    return None


def tarjan_nontrivial_sccs(chosen, starts_set):
    """Iterative Tarjan SCC on dependency graph (v -> dependencies in chosen)."""
    index_counter = 0
    indices = {}
    lowlink = {}
    stack = []
    on_stack = set()
    sccs = []

    for start_v in chosen:
        if start_v in indices:
            continue
        call_stack = [(start_v, 0, None, 0)]
        while call_stack:
            v, step, deps, di = call_stack[-1]
            if step == 0:
                indices[v] = lowlink[v] = index_counter
                index_counter += 1
                stack.append(v)
                on_stack.add(v)
                op, a, b = chosen[v]
                dlist = []
                if a not in starts_set and a in chosen:
                    dlist.append(a)
                if b not in starts_set and b != a and b in chosen:
                    dlist.append(b)
                call_stack[-1] = (v, 1, dlist, 0)
            else:
                if di < len(deps):
                    w = deps[di]
                    call_stack[-1] = (v, 1, deps, di + 1)
                    if w not in indices:
                        call_stack.append((w, 0, None, 0))
                    elif w in on_stack:
                        if indices[w] < lowlink[v]:
                            lowlink[v] = indices[w]
                else:
                    call_stack.pop()
                    if call_stack:
                        pv = call_stack[-1][0]
                        if lowlink[v] < lowlink[pv]:
                            lowlink[pv] = lowlink[v]
                    if lowlink[v] == indices[v]:
                        comp = []
                        while True:
                            w = stack.pop()
                            on_stack.remove(w)
                            comp.append(w)
                            if w == v:
                                break
                        if len(comp) >= 2:
                            sccs.append(comp)
    return sccs


def solve_strict_rank_cpsat(in_edges_all, starts_set, targets_set, cur_best_len, base_ord, time_lim):
    """Fast strict-rank CP-SAT preserving 100% of base_ord lineage."""
    rank = dict(base_ord)
    fixed = set(rank.keys())
    ch = True
    while ch:
        ch = False
        for v, recs in in_edges_all.items():
            if v in fixed:
                continue
            for _, op, a, b in recs:
                if a in rank and b in rank:
                    nr = max(rank[a], rank[b]) + 1
                    if v not in rank or nr < rank[v]:
                        rank[v] = nr
                        ch = True

    dag_edges = {}
    for v, recs in in_edges_all.items():
        if v not in starts_set and v in rank:
            rv = rank[v]
            es = [r for r in recs if r[2] in rank and r[3] in rank and max(rank[r[2]], rank[r[3]]) < rv]
            if es:
                dag_edges[v] = es

    # Prune in increasing rank order so every operand is guaranteed in starts_set or dag_edges
    reach_dag = set(starts_set)
    for v in sorted(list(dag_edges.keys()), key=lambda u: rank[u]):
        es = [r for r in dag_edges[v] if r[2] in reach_dag and r[3] in reach_dag]
        if es:
            dag_edges[v] = es
            reach_dag.add(v)
        else:
            del dag_edges[v]

    if not targets_set.issubset(dag_edges.keys()):
        return None, "NO_TGT"

    nodes = sorted(dag_edges.keys())
    m = cp_model.CpModel()
    x = {v: m.NewBoolVar(f"x{i}") for i, v in enumerate(nodes)}
    for v in nodes:
        ys = []
        for idx, (_, op, a, b) in enumerate(dag_edges[v]):
            yv = m.NewBoolVar(f"y{v}_{idx}")
            ys.append(yv)
            if a not in starts_set:
                m.AddImplication(yv, x[a])
            if b not in starts_set and b != a:
                m.AddImplication(yv, x[b])
        m.Add(sum(ys) == x[v])
    for t in targets_set:
        m.Add(x[t] == 1)
    m.Add(sum(x.values()) <= cur_best_len - 1)
    m.Minimize(sum(x.values()))

    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = max(0.05, time_lim)
    s.parameters.num_search_workers = 1
    st = s.Solve(m)
    sn = s.StatusName(st)
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        v_star = {v for v in nodes if s.Value(x[v]) == 1}
        order = reachable_closure_subset(starts_set, targets_set, v_star, dag_edges)
        if order is not None and len(order) < cur_best_len:
            return order, sn
    return None, sn


def solve_highs_lazy(in_edges, starts_set, targets_set, cur_best_len, time_lim):
    """HiGHS MILP with lazy Steiner-DAG cutsets."""
    t0 = time.time()
    nodes = sorted(in_edges.keys())
    if not targets_set.issubset(in_edges.keys()):
        return None, "NO_TGT", 0

    n_idx = {v: i for i, v in enumerate(nodes)}
    recs_list = []
    rec_idx = {}
    for v in nodes:
        for r in in_edges[v]:
            rec_idx[r] = len(recs_list)
            recs_list.append(r)

    N = len(nodes)
    M = len(recs_list)
    NV = N + M
    c = np.zeros(NV)
    c[:N] = 1.0

    rows, cols, vals = [], [], []
    lbs, ubs = [], []
    rc = 0
    for i, v in enumerate(nodes):
        rows.append(rc)
        cols.append(i)
        vals.append(-1.0)
        for r in in_edges[v]:
            rows.append(rc)
            cols.append(N + rec_idx[r])
            vals.append(1.0)
        lbs.append(0.0)
        ubs.append(0.0)
        rc += 1

    for j, (v, op, a, b) in enumerate(recs_list):
        if a not in starts_set:
            rows.extend([rc, rc])
            cols.extend([N + j, n_idx[a]])
            vals.extend([1.0, -1.0])
            lbs.append(-np.inf)
            ubs.append(0.0)
            rc += 1
        if b not in starts_set and b != a:
            rows.extend([rc, rc])
            cols.extend([N + j, n_idx[b]])
            vals.extend([1.0, -1.0])
            lbs.append(-np.inf)
            ubs.append(0.0)
            rc += 1

    for i in range(N):
        rows.append(rc)
        cols.append(i)
        vals.append(1.0)
    lbs.append(-np.inf)
    ubs.append(float(cur_best_len - 1))
    rc += 1

    lb_v = np.zeros(NV)
    ub_v = np.ones(NV)
    for t in targets_set:
        lb_v[n_idx[t]] = 1.0

    cuts = 0
    last_st = "TIME"
    for rnd in range(120):
        rem = time_lim - (time.time() - t0)
        if rem < 0.08:
            break
        A = csc_matrix((vals, (rows, cols)), shape=(rc, NV))
        res = milp(
            c=c,
            integrality=np.ones(NV),
            bounds=Bounds(lb_v, ub_v),
            constraints=LinearConstraint(A, lbs, ubs),
            options={"time_limit": rem},
        )
        if res.status == 0:
            last_st = "HIGHS_OPT"
        elif res.status == 2:
            last_st = "INFEASIBLE"
        elif res.status == 1:
            last_st = "HIGHS_TL"
        else:
            last_st = f"HIGHS_S{res.status}"

        if not res.success:
            break

        sol = np.round(res.x).astype(int)
        chosen = {recs_list[j][0]: recs_list[j][1:] for j in range(M) if sol[N + j] == 1}
        vo = reachable_closure_subset(starts_set, targets_set, set(chosen.keys()), in_edges)
        if vo is not None and len(vo) < cur_best_len:
            return vo, "FOUND", cuts

        sccs = tarjan_nontrivial_sccs(chosen, starts_set)
        avail_c = set(starts_set)
        ch_rem = list(chosen.keys())
        prog = True
        while prog:
            prog = False
            nxt = []
            for v in ch_rem:
                _, a, b = chosen[v]
                if a in avail_c and b in avail_c:
                    avail_c.add(v)
                    prog = True
                else:
                    nxt.append(v)
            ch_rem = nxt

        cut_sets = list(sccs)
        if ch_rem and all(len(s) != len(ch_rem) for s in cut_sets):
            cut_sets.append(ch_rem)
        if not cut_sets:
            break

        for S in cut_sets:
            S_set = set(S)
            for v in S:
                rows.append(rc)
                cols.append(n_idx[v])
                vals.append(1.0)
                for r in in_edges[v]:
                    if r[2] not in S_set and r[3] not in S_set:
                        rows.append(rc)
                        cols.append(N + rec_idx[r])
                        vals.append(-1.0)
            lbs.append(-np.inf)
            ubs.append(float(len(S) - 1))
            rc += 1
            cuts += 1

    return None, last_st, cuts


def solve_puzzle_milp(args_tuple):
    pid, p_dict, progs, cur_best_len, time_budget, max_nodes, sched_time, beam_w = args_tuple
    t_start = time.time()

    starts = p_dict["starts"]
    targets = p_dict["targets"]
    limit = p_dict["limit"]
    num_regs = p_dict["regs"]
    starts_set = set(starts)
    targets_set = set(targets) - starts_set
    if not targets_set:
        return pid, None, None, {"status": "TRIVIAL"}

    all_vals = set(starts)
    all_recipes = set()
    p0_vals = set(starts)
    ord_maps = []
    for pi, pr in enumerate(progs):
        vs, rs, om = extract_recipes(starts, num_regs, pr)
        if pi > 0 and len(all_vals | vs) > max_nodes and len(all_vals) > len(p0_vals):
            continue
        all_vals |= vs
        all_recipes |= rs
        ord_maps.append(om)
        if pi == 0:
            p0_vals = vs

    if 1 in all_vals and 1 not in starts_set:
        all_recipes.add((1, "/", starts[0], starts[0]))

    # For Strict-Rank CP-SAT, include full + - * / bridges (strict rank prevents all cycles!)
    all_recipes_full, n_bridges = add_cross_bridges(
        all_vals, all_recipes, starts_set, limit, include_inv=True, max_pool=max_nodes
    )
    all_vals, all_recipes_full, n_anchors = add_distributive_anchors(
        all_vals, all_recipes_full, starts_set, targets_set, p0_vals, limit
    )

    # Also keep positive-bridge subset (+/* bridges + all lineage recipes + anchors) for HiGHS lazy-cut Phase B
    all_recipes_pos = set(all_recipes) | (all_recipes_full - all_recipes)
    all_recipes_pos = {
        r for r in all_recipes_pos if r in all_recipes or r[1] in ("+", "*")
    }

    def build_pruned_edges(recs_set):
        ie = collections.defaultdict(list)
        for rec in recs_set:
            v, op, a, b = rec
            if v not in starts_set and a != v and b != v:
                ie[v].append(rec)
        reach = set(starts_set)
        out_adj = collections.defaultdict(list)
        for v, recs in ie.items():
            for rec in recs:
                out_adj[rec[2]].append((v, rec))
                if rec[3] != rec[2]:
                    out_adj[rec[3]].append((v, rec))
        q = collections.deque(starts_set)
        while q:
            u = q.popleft()
            for v, rec in out_adj.get(u, ()):
                if v not in reach and rec[2] in reach and rec[3] in reach:
                    reach.add(v)
                    q.append(v)
        nset = {v for v in ie if v in reach} | starts_set
        for v in list(ie.keys()):
            if v not in reach:
                del ie[v]
            else:
                ie[v] = [r for r in ie[v] if r[2] in nset and r[3] in nset]
                if not ie[v]:
                    del ie[v]
        return ie

    in_edges_full = build_pruned_edges(all_recipes_full)
    in_edges_pos = build_pruned_edges(all_recipes_pos)

    if not targets_set.issubset(in_edges_full.keys()):
        return pid, None, None, {"status": "NO_TGT"}

    best_vset = None
    phase_status = "UNKNOWN"
    cuts = 0

    # Phase A: Strict-rank CP-SAT over up to 6 lineage orders + min-depth + avg-rank (~1.1s max)
    rank_orders = list(ord_maps[:6])
    rank_orders.append({s: 0 for s in starts_set})  # pure min-depth
    if len(ord_maps) >= 2:
        avg_ord = {s: 0 for s in starts_set}
        val_ranks = collections.defaultdict(list)
        for om in ord_maps:
            for v, rk in om.items():
                if v not in starts_set:
                    val_ranks[v].append(rk)
        for v, rks in val_ranks.items():
            avg_ord[v] = int(sum(rks) / len(rks))
        rank_orders.append(avg_ord)

    for r_ord in rank_orders:
        rem = time_budget - (time.time() - t_start)
        if rem < 0.12 or (time.time() - t_start) > time_budget * 0.52:
            break
        vo, st = solve_strict_rank_cpsat(in_edges_full, starts_set, targets_set, cur_best_len, r_ord, min(0.22, rem))
        phase_status = st
        if vo is not None:
            best_vset = vo
            phase_status = "STRICT_FOUND"
            break

    # Phase B: HiGHS MILP with lazy Steiner-DAG cutsets on remaining budget
    if best_vset is None:
        rem = time_budget - (time.time() - t_start)
        if rem >= 0.12 and targets_set.issubset(in_edges_pos.keys()):
            # If pool > 450 nodes, trim to p0 + top 2 diverse lineages + anchors so HiGHS runs cuts cleanly
            if len(in_edges_pos) > 450 and len(progs) > 2:
                sub_vals = set(p0_vals)
                sub_recs = set()
                _, r0, _ = extract_recipes(starts, num_regs, progs[0])
                sub_recs |= r0
                for pr in progs[1:]:
                    vs, rs, _ = extract_recipes(starts, num_regs, pr)
                    if len(sub_vals | vs) <= 450:
                        sub_vals |= vs
                        sub_recs |= rs
                if 1 in sub_vals and 1 not in starts_set:
                    sub_recs.add((1, "/", starts[0], starts[0]))
                sub_recs, _ = add_cross_bridges(sub_vals, sub_recs, starts_set, limit, include_inv=False, max_pool=450)
                sub_vals, sub_recs, _ = add_distributive_anchors(sub_vals, sub_recs, starts_set, targets_set, p0_vals, limit)
                ie_b = build_pruned_edges(sub_recs)
                if targets_set.issubset(ie_b.keys()):
                    vo, hst, cuts = solve_highs_lazy(ie_b, starts_set, targets_set, cur_best_len, rem)
                else:
                    vo, hst, cuts = solve_highs_lazy(in_edges_pos, starts_set, targets_set, cur_best_len, rem)
            else:
                vo, hst, cuts = solve_highs_lazy(in_edges_pos, starts_set, targets_set, cur_best_len, rem)
            phase_status = hst
            if vo is not None:
                best_vset = vo

    info = {
        "status": phase_status,
        "nodes": len(in_edges_full),
        "edges": sum(len(v) for v in in_edges_full.values()),
        "bridges": n_bridges,
        "anchors": n_anchors,
        "cuts": cuts,
        "milp_s": round(time.time() - t_start, 3),
    }

    if best_vset is None:
        return pid, None, None, info

    info["vset_len"] = len(best_vset)

    # Schedule best_vset into 48 registers via Other/bin/sched_v2
    payload = json.dumps(
        {
            "id": pid,
            "starts": starts,
            "targets": targets,
            "limit": limit,
            "regs": num_regs,
            "cur_best": cur_best_len,
            "values": best_vset,
        },
        separators=(",", ":"),
    )
    proc = subprocess.run(
        ["other/bin/sched_v2", "--threads", "1", "--time", str(sched_time), "--beam", str(beam_w)],
        input=payload + "\n",
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        info["sched_status"] = res.get("status")
        info["peak_live"] = res.get("peak_live")
        info["stage"] = res.get("stage")
        if res.get("status") == "OK":
            prog = res["program"]
            ok, vmsg = validate_program(starts, targets, limit, num_regs, prog)
            if ok and len(prog) < cur_best_len:
                return pid, prog, None, info
            info["val_err"] = str(vmsg)

    return pid, None, best_vset, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--time", type=float, default=2.5)
    ap.add_argument("--sched-time", type=float, default=2.0)
    ap.add_argument("--max-nodes", type=int, default=800)
    ap.add_argument("--beam", type=int, default=1024)
    ap.add_argument("--limit-puzzles", type=int, default=0)
    ap.add_argument("--min-len", type=int, default=1)
    ap.add_argument("--wins-out", default="other/m50_recomb_wins.jsonl")
    ap.add_argument("--vsets-out", default="other/m50_recomb_vsets.jsonl")
    args = ap.parse_args()

    workers = max(1, min(8, args.workers))
    t0 = time.time()

    puz_df = pd.read_csv("data/competition/puzzles.csv").set_index("id")
    base_csv = "model/model_50/submission.csv" if Path("model/model_50/submission.csv").exists() else "model/model_49/submission.csv"
    base_df = pd.read_csv(base_csv).set_index("id")

    bank = collections.defaultdict(list)
    seen_str = collections.defaultdict(set)
    base_progs = {}
    for pid in puz_df.index:
        bp = json.loads(base_df.loc[pid, "program"])
        base_progs[pid] = bp
        seen_str[pid].add(json.dumps(bp, separators=(",", ":")))

    def add_cand(pid, pr):
        if pid not in base_progs or not pr or len(pr) > len(base_progs[pid]) + 4 or len(bank[pid]) >= 14:
            return
        ks = json.dumps(pr, separators=(",", ":"))
        if ks not in seen_str[pid]:
            seen_str[pid].add(ks)
            bank[pid].append(pr)

    for jp in ("other/m49_hybrids.jsonl", "other/m49_local_alts.jsonl"):
        if Path(jp).exists():
            for ln in open(jp, "r", encoding="utf-8"):
                if ln.strip():
                    obj = json.loads(ln)
                    add_cand(obj.get("id"), obj.get("program"))

    pub_p33 = Path("data/external/kernels_p33/goodpjw_125050_submission.csv")
    if pub_p33.exists():
        pdf = pd.read_csv(pub_p33).set_index("id")
        for pid in puz_df.index:
            if pid in pdf.index:
                add_cand(pid, json.loads(pdf.loc[pid, "program"]))

    with open("other/lineage_bank.jsonl", "r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                obj = json.loads(ln)
                for lin in obj["lineages"]:
                    add_cand(obj["id"], lin["program"])

    tasks = []
    old_lens = {}
    for pid in puz_df.index:
        row = puz_df.loc[pid]
        p_dict = {
            "starts": json.loads(row["starting_values"]),
            "targets": json.loads(row["targets"]),
            "limit": int(row["value_limit"]),
            "regs": int(row["registers"]),
        }
        bp = base_progs[pid]
        old_lens[pid] = len(bp)
        if len(bp) < args.min_len or not bank[pid]:
            continue
        progs = [bp] + bank[pid]
        tasks.append((pid, p_dict, progs, len(bp), args.time, args.max_nodes, args.sched_time, args.beam))

    tasks.sort(key=lambda t: -t[3])

    if args.limit_puzzles > 0:
        tasks = tasks[: args.limit_puzzles]

    print(
        f"Starting recomb_milp: puzzles={len(tasks)}, workers={workers}, milp_time={args.time}s, sched_time={args.sched_time}s, max_nodes={args.max_nodes}",
        flush=True,
    )

    wins_path = Path(args.wins_out)
    vsets_path = Path(args.vsets_out)
    if not wins_path.exists():
        wins_path.write_text("", encoding="utf-8")
    if not vsets_path.exists():
        vsets_path.write_text("", encoding="utf-8")

    n_done = 0
    n_vset_wins = 0
    n_prog_wins = 0
    tot_gain = 0
    status_cnt = collections.Counter()

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(solve_puzzle_milp, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            pid, prog, unsched_vset, info = fut.result()
            n_done += 1
            status_cnt[info.get("status", "?")] += 1
            old_len = old_lens[pid]
            if prog is not None:
                n_vset_wins += 1
                n_prog_wins += 1
                gain = old_len - len(prog)
                tot_gain += gain
                rec = {
                    "id": pid,
                    "old_len": old_len,
                    "len": len(prog),
                    "gain": gain,
                    "source": "recomb_milp+sched_v2",
                    "stage": info.get("stage", "?"),
                    "program": prog,
                }
                with open(wins_path, "a", encoding="utf-8") as fw:
                    fw.write(json.dumps(rec, separators=(",", ":")) + "\n")
                with open("other/m49_local_wins.jsonl", "a", encoding="utf-8") as lw:
                    lw.write(json.dumps({"id": pid, "old": old_len, "len": len(prog), "tag": f"m50_recomb_milp_{info.get('stage', '?')}", "program": prog}, separators=(",", ":")) + "\n")
                print(
                    f"[{time.time()-t0:7.1f}s] WIN {pid}: {old_len}->{len(prog)} (-{gain}) {info}",
                    flush=True,
                )
            elif unsched_vset is not None:
                n_vset_wins += 1
                rec = {
                    "id": pid,
                    "old_len": old_len,
                    "vset_len": len(unsched_vset),
                    "gap": old_len - len(unsched_vset),
                    "peak_live": info.get("peak_live"),
                    "sched_status": info.get("sched_status"),
                    "values": unsched_vset,
                }
                with open(vsets_path, "a", encoding="utf-8") as fw:
                    fw.write(json.dumps(rec, separators=(",", ":")) + "\n")
                print(
                    f"[{time.time()-t0:7.1f}s] VSET_UNSCHED {pid}: {old_len}->{len(unsched_vset)} (peak={info.get('peak_live')}) {info}",
                    flush=True,
                )

            if n_done % 50 == 0 or n_done == len(tasks):
                print(
                    f"[{time.time()-t0:7.1f}s] progress {n_done}/{len(tasks)} vset_wins={n_vset_wins} prog_wins={n_prog_wins} gain={tot_gain} statuses={dict(status_cnt)}",
                    flush=True,
                )

    print(
        f"RECOMB_MILP_DONE elapsed={time.time()-t0:.1f}s checked={n_done} vset_wins={n_vset_wins} prog_wins={n_prog_wins} total_gain={tot_gain} statuses={dict(status_cnt)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
