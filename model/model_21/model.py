import argparse
import collections
import csv
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from ortools.sat.python import cp_model

sys.path.insert(0, "Other")
from validator import validate_program

OPS = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: a // b,
}


def program_recipes(starts, regs_n, prog):
    regs = list(starts) + [None] * (regs_n - len(starts))
    out = set()
    for op, i, j, d in prog:
        a, b = regs[i], regs[j]
        v = OPS[op](a, b)
        regs[d] = v
        out.add((op, a, b, v))
    return out


def cross_recipes(limit, values):
    vs = sorted(values)
    S = set(vs)
    out = set()
    for i, a in enumerate(vs):
        for b in vs[i:]:
            s = a + b
            if s <= limit and s in S:
                out.add(("+", a, b, s))
            m = a * b
            if m <= limit and m in S:
                out.add(("*", a, b, m))
            if b > a and (b - a) in S:
                out.add(("-", b, a, b - a))
            if b != a and b % a == 0 and (b // a) in S:
                out.add(("/", b, a, b // a))
    return out


def inverses(T, x, L):
    out = []
    if T > x:
        out.append((T - x, ("+", T - x, x, T)))
    if T + x <= L:
        out.append((T + x, ("-", T + x, x, T)))
    if x > T:
        out.append((x - T, ("-", x, x - T, T)))
    if x > 1 and T % x == 0:
        out.append((T // x, ("*", T // x, x, T)))
    if x > 1 and T * x <= L:
        out.append((T * x, ("/", T * x, x, T)))
    if x > T and x % T == 0:
        out.append((x // T, ("/", x, x // T, T)))
    return out


def bridge_recipes(starts, limit, values, max_new=1500):
    vs = sorted(values)
    S = set(vs)
    s1 = {}
    for i, a in enumerate(vs):
        for b in vs[i:]:
            cands = [
                (a + b, ("+", a, b)),
                (a * b, ("*", a, b)),
                (b - a, ("-", b, a)),
            ]
            if b % a == 0:
                cands.append((b // a, ("/", b, a)))
            for w, r in cands:
                if 1 <= w <= limit and w not in S and w not in s1:
                    s1[w] = r
    uses = collections.defaultdict(dict)
    sset = set(starts)
    for v in vs:
        if v in sset:
            continue
        for c in vs:
            for w, rec in inverses(v, c, limit):
                if w in s1 and w != v and v not in uses[w]:
                    uses[w][v] = rec
    good = sorted((w for w in uses if len(uses[w]) >= 2), key=lambda w: -len(uses[w]))[:max_new]
    out = set()
    for w in good:
        out.add((*s1[w], w))
        for rec in uses[w].values():
            out.add(rec)
    return out


def schedule_py(starts, regs_n, chosen, level):
    sset = set(starts)
    users = collections.defaultdict(list)
    for v, (op, a, b) in chosen.items():
        users[a].append(v)
        if b != a:
            users[b].append(v)
    remaining = {v: len(users[v]) for v in list(chosen) + starts}
    indeg = {v: sum(1 for x in {chosen[v][1], chosen[v][2]} if x not in sset) for v in chosen}
    ready = [v for v in chosen if indeg[v] == 0]
    done = set(sset)
    order = []
    while ready:
        ready.sort(
            key=lambda v: (
                (1 if users[v] else 0)
                - ((remaining[chosen[v][1]] == 1) + (chosen[v][2] != chosen[v][1] and remaining[chosen[v][2]] == 1)),
                level.get(v, 0),
            )
        )
        v = ready.pop(0)
        order.append(v)
        done.add(v)
        _, a, b = chosen[v]
        remaining[a] -= 1
        if b != a:
            remaining[b] -= 1
        for u in users[v]:
            indeg[u] -= 1
            if indeg[u] == 0 and u not in done and u not in ready:
                oa, ob = chosen[u][1], chosen[u][2]
                if oa in done and ob in done:
                    ready.append(u)
    if len(order) != len(chosen):
        return None
    last = {}
    for k, v in enumerate(order):
        _, a, b = chosen[v]
        last[a] = k
        last[b] = k
    reg_of = {}
    occ = [None] * regs_n
    for k, s in enumerate(starts):
        if s not in reg_of:
            reg_of[s] = k
            occ[k] = s
    for s in list(reg_of):
        if s not in last:
            occ[reg_of[s]] = None
    prog = []
    for k, v in enumerate(order):
        op, a, b = chosen[v]
        ra, rb = reg_of[a], reg_of[b]
        if occ[ra] != a or occ[rb] != b:
            return None
        if last.get(a) == k:
            occ[ra] = None
        if last.get(b) == k:
            occ[rb] = None
        try:
            d = occ.index(None)
        except ValueError:
            return None
        prog.append([op, ra, rb, d])
        reg_of[v] = d
        occ[d] = v
        if last.get(v, -1) <= k:
            occ[d] = None
    return prog


def schedule_cpp_unlimited(pid, starts, targets, limit, regs_n, chosen, level):
    """Emit an unlimited-register topological program and let triwalk_pp --sched-only fit/remat it into 48 regs."""
    sset = set(starts)
    indeg = {v: sum(1 for x in {chosen[v][1], chosen[v][2]} if x not in sset) for v in chosen}
    users = collections.defaultdict(list)
    for v, (op, a, b) in chosen.items():
        users[a].append(v)
        if b != a:
            users[b].append(v)
    ready = sorted([v for v in chosen if indeg[v] == 0], key=lambda v: level.get(v, 0))
    order = []
    while ready:
        v = ready.pop(0)
        order.append(v)
        for u in users[v]:
            indeg[u] -= 1
            if indeg[u] == 0:
                ready.append(u)
                ready.sort(key=lambda z: level.get(z, 0))
    if len(order) != len(chosen):
        return None
    val_idx = {s: i for i, s in enumerate(starts)}
    for k, v in enumerate(order):
        val_idx[v] = len(starts) + k
    n_virtual = len(starts) + len(order)
    # Build P block with regs = max(regs_n, n_virtual)? Wait: triwalk_pp uses P.regs for scheduling!
    # So pass a 48-reg? No! extractSet reads P.prog using P.regs! If chosen needs >48 regs, extractSet would fail if P.regs=48.
    # Actually we can pass virtual regs only if P.regs=48, wait: in triwalk_pp, P.regs is the target reg count!
    # Instead, check if virtual program uses <= 48 regs? If not, we only call schedule_py; or wait: can we schedule with greedy reuse?
    # Let's do a simple unlimited-or-reuse packing? No, triwalk_pp --sched-only expects valid P.prog under P.regs!
    return None


def solve_one(task):
    pid, starts, targets, limit, regs_n, base_prog, lineage_progs, time_limit = task
    sset = set(starts)
    T = set(targets) - sset
    recipes = set(program_recipes(starts, regs_n, base_prog))
    for lp in lineage_progs:
        try:
            recipes |= program_recipes(starts, regs_n, lp)
        except Exception:
            pass
    values = {v for (_, a, b, v) in recipes} | {a for (_, a, b, v) in recipes} | {b for (_, a, b, v) in recipes} | sset
    recipes |= cross_recipes(limit, values)
    recipes |= bridge_recipes(starts, limit, values, max_new=1500)

    rec_by_v = collections.defaultdict(list)
    for r in recipes:
        op, a, b, v = r
        if v in sset or v == a or v == b:
            continue
        rec_by_v[v].append(r)
    V = list(rec_by_v.keys())
    if len(V) > 2500:
        return {"id": pid, "status": "too_large", "old": len(base_prog), "new": len(base_prog)}

    m = cp_model.CpModel()
    x = {v: m.NewBoolVar("") for v in V}
    big = len(V) + 1
    lvl = {v: m.NewIntVar(1, big, "") for v in V}
    for t in T:
        if t not in x:
            return {"id": pid, "status": "missing_target", "old": len(base_prog), "new": len(base_prog)}
        m.Add(x[t] == 1)

    for v in V:
        ys = []
        for (op, a, b, _) in rec_by_v[v]:
            if (a not in sset and a not in x) or (b not in sset and b not in x):
                continue
            y = m.NewBoolVar("")
            ys.append(((op, a, b), y))
            for o in {a, b}:
                if o in sset:
                    continue
                m.AddImplication(y, x[o])
                m.Add(lvl[v] >= lvl[o] + 1).OnlyEnforceIf(y)
        if not ys:
            m.Add(x[v] == 0)
            rec_by_v[v] = []
        else:
            m.Add(sum(y for _, y in ys) == x[v])
            rec_by_v[v] = ys

    m.Minimize(sum(x.values()))

    # Warm hint from base_prog
    hr = {}
    for (op, a, b, v) in program_recipes(starts, regs_n, base_prog):
        hr.setdefault(v, (op, a, b))
    need, st = set(), list(T)
    while st:
        v = st.pop()
        if v in need or v in sset or v not in hr:
            continue
        need.add(v)
        _, a, b = hr[v]
        st.extend([a, b])
    depth = {}

    def dep(v):
        if v in sset:
            return 0
        if v not in depth:
            _, a, b = hr[v]
            depth[v] = 1 + max(dep(a), dep(b))
        return depth[v]

    for v in V:
        m.AddHint(x[v], 1 if v in need else 0)
        if v in need:
            m.AddHint(lvl[v], dep(v))
        for rec, y in rec_by_v[v]:
            m.AddHint(y, 1 if (v in need and rec == hr[v]) else 0)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = 1
    status = solver.Solve(m)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {"id": pid, "status": solver.StatusName(status), "old": len(base_prog), "new": len(base_prog)}

    obj = int(solver.ObjectiveValue())
    if obj >= len(base_prog):
        return {"id": pid, "status": f"{solver.StatusName(status)}_same", "old": len(base_prog), "new": len(base_prog), "obj": obj}

    chosen, level = {}, {}
    for v in V:
        if solver.Value(x[v]):
            for rec, y in rec_by_v[v]:
                if solver.Value(y):
                    chosen[v] = rec
                    level[v] = solver.Value(lvl[v])
                    break

    prog = schedule_py(starts, regs_n, chosen, level)
    if prog is not None:
        ok, info = validate_program(starts, targets, limit, regs_n, prog)
        if ok and info < len(base_prog):
            return {"id": pid, "status": "WIN_PY", "old": len(base_prog), "new": info, "obj": obj, "program": prog}

    # Try remat-capable greedy register packing in Python? Or pass via --sched-only if we have a topological order
    # Let's try randomized list schedules in Python first (20 tries)
    import random
    rng = random.Random(12345)
    for tr in range(20):
        users = collections.defaultdict(list)
        for v, (op, a, b) in chosen.items():
            users[a].append(v)
            if b != a:
                users[b].append(v)
        rem = {v: len(users[v]) for v in list(chosen) + starts}
        indeg = {v: sum(1 for x2 in {chosen[v][1], chosen[v][2]} if x2 not in sset) for v in chosen}
        ready = [v for v in chosen if indeg[v] == 0]
        done = set(sset)
        order = []
        while ready:
            ready.sort(
                key=lambda v: (
                    (1 if users[v] else 0)
                    - ((rem[chosen[v][1]] == 1) + (chosen[v][2] != chosen[v][1] and rem[chosen[v][2]] == 1))
                    + rng.uniform(-0.8, 0.8),
                    level.get(v, 0),
                )
            )
            v = ready.pop(0)
            order.append(v)
            done.add(v)
            _, a, b = chosen[v]
            rem[a] -= 1
            if b != a:
                rem[b] -= 1
            for u in users[v]:
                indeg[u] -= 1
                if indeg[u] == 0 and u not in done and u not in ready:
                    oa, ob = chosen[u][1], chosen[u][2]
                    if oa in done and ob in done:
                        ready.append(u)
        if len(order) != len(chosen):
            continue
        last = {}
        for k, v in enumerate(order):
            _, a, b = chosen[v]
            last[a] = k
            last[b] = k
        reg_of = {}
        occ = [None] * regs_n
        for k, s in enumerate(starts):
            if s not in reg_of:
                reg_of[s] = k
                occ[k] = s
        for s in list(reg_of):
            if s not in last:
                occ[reg_of[s]] = None
        prog2 = []
        ok_p = True
        for k, v in enumerate(order):
            op, a, b = chosen[v]
            ra, rb = reg_of[a], reg_of[b]
            if occ[ra] != a or occ[rb] != b:
                ok_p = False
                break
            if last.get(a) == k:
                occ[ra] = None
            if last.get(b) == k:
                occ[rb] = None
            try:
                d = occ.index(None)
            except ValueError:
                ok_p = False
                break
            prog2.append([op, ra, rb, d])
            reg_of[v] = d
            occ[d] = v
            if last.get(v, -1) <= k:
                occ[d] = None
        if ok_p:
            ok, info = validate_program(starts, targets, limit, regs_n, prog2)
            if ok and info < len(base_prog):
                return {"id": pid, "status": "WIN_RAND", "old": len(base_prog), "new": info, "obj": obj, "program": prog2}

    # Fallback: Belady spill-and-rematerialization on the level-sorted order
    best_ord = sorted(chosen.keys(), key=lambda v: (level.get(v, 0), v))
    uses = collections.defaultdict(list)
    for idx_k, v in enumerate(best_ord):
        _, a, b = chosen[v]
        uses[a].append(idx_k)
        if b != a:
            uses[b].append(idx_k)
    import bisect
    def next_use(val, cur):
        u = uses.get(val)
        if not u:
            return 10**9
        p = bisect.bisect_left(u, cur)
        return u[p] if p < len(u) else 10**9

    occ = [None] * regs_n
    reg_of = {}
    for k, s in enumerate(starts):
        if s not in reg_of and uses.get(s):
            reg_of[s] = k
            occ[k] = s
    prog_remat = []
    aborted = False

    def pick_reg(cur_step, prot):
        for r in range(regs_n):
            if occ[r] is None:
                return r
            if occ[r] not in prot and next_use(occ[r], cur_step) >= 10**9:
                return r
        best_r, best_sc = -1, 10**18
        for r in range(regs_n):
            val = occ[r]
            if val in prot or val in sset:
                continue
            nu = next_use(val, cur_step)
            _, ca, cb = chosen[val]
            easy = (ca in reg_of) and (cb in reg_of)
            sc = (1 if easy else 4) * 10000 - nu
            if sc < best_sc:
                best_sc, best_r = sc, r
        return best_r

    def ensure_val(val, cur_step, prot, depth=0):
        nonlocal aborted
        if val in reg_of:
            return reg_of[val]
        if val in sset or depth > 14 or len(prog_remat) + 1 >= len(base_prog):
            aborted = True
            return -1
        op, ca, cb = chosen[val]
        ra = ensure_val(ca, cur_step, prot, depth + 1)
        if aborted:
            return -1
        rb = ensure_val(cb, cur_step, prot | {ca}, depth + 1)
        if aborted:
            return -1
        if ca not in reg_of:
            ra = ensure_val(ca, cur_step, prot | {cb}, depth + 1)
            if aborted:
                return -1
        d = pick_reg(cur_step, prot | {ca, cb})
        if d < 0 or occ[d] in (ca, cb) or len(prog_remat) + 1 >= len(base_prog):
            aborted = True
            return -1
        if occ[d] is not None:
            del reg_of[occ[d]]
        prog_remat.append([op, reg_of[ca], reg_of[cb], d])
        occ[d] = val
        reg_of[val] = d
        return d

    for k, v in enumerate(best_ord):
        if aborted:
            break
        op, a, b = chosen[v]
        ra = ensure_val(a, k, set())
        if aborted:
            break
        rb = ensure_val(b, k, {a})
        if aborted:
            break
        if a not in reg_of:
            ra = ensure_val(a, k, {b})
            if aborted:
                break
        ra, rb = reg_of[a], reg_of[b]
        if next_use(a, k + 1) >= 10**9 and a in reg_of:
            occ[ra] = None
            del reg_of[a]
        if b != a and next_use(b, k + 1) >= 10**9 and b in reg_of:
            occ[rb] = None
            del reg_of[b]
        d = pick_reg(k + 1, {a, b})
        if d < 0 or len(prog_remat) + 1 >= len(base_prog):
            aborted = True
            break
        if occ[d] is not None:
            del reg_of[occ[d]]
        prog_remat.append([op, ra, rb, d])
        if next_use(v, k + 1) < 10**9:
            occ[d] = v
            reg_of[v] = d

    if not aborted and len(prog_remat) < len(base_prog):
        ok, info = validate_program(starts, targets, limit, regs_n, prog_remat)
        if ok and info < len(base_prog):
            return {"id": pid, "status": "WIN_REMAT", "old": len(base_prog), "new": info, "obj": obj, "program": prog_remat}

    return {"id": pid, "status": "SCHED_FAIL", "old": len(base_prog), "new": len(base_prog), "obj": obj}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Model/model19/submission.csv")
    ap.add_argument("--ab-wins", default="Other/ab_wins.jsonl")
    ap.add_argument("--bank", default="Other/lineage_bank.jsonl")
    ap.add_argument("--out", default="Model/model21/wins.jsonl")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--max-len", type=int, default=175)
    ap.add_argument("--time", type=float, default=12.0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    puz_df = pd.read_csv("Data/competition/puzzles.csv")
    sub_df = pd.read_csv(args.base)
    families = json.loads(Path("Data/external/rosswade/families.json").read_text())

    best_map = {row.id: json.loads(row.program) for row in sub_df.itertuples()}
    if Path(args.ab_wins).exists():
        for line in open(args.ab_wins, "r", encoding="utf-8"):
            obj = json.loads(line)
            if len(obj["program"]) < len(best_map[obj["id"]]):
                best_map[obj["id"]] = obj["program"]

    bank = {}
    with open(args.bank, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            bank[obj["id"]] = obj["lineages"]

    by_fam = {f: [] for f in ["independent", "mixed", "multiplicative", "shared"]}
    for row in puz_df.itertuples():
        fam = families.get(row.id, "unknown")
        if fam not in by_fam:
            continue
        bp = best_map[row.id]
        lins = bank.get(row.id, [])
        if len(bp) > args.max_len or len(lins) < 2:
            continue
        by_fam[fam].append(
            (
                row.id,
                json.loads(row.starting_values),
                json.loads(row.targets),
                int(row.value_limit),
                int(row.registers),
                bp,
                [l["program"] for l in lins[1:]],
                args.time,
            )
        )

    tasks = []
    if args.limit > 0:
        per_fam = max(1, args.limit // 4)
        for fam in ["independent", "mixed", "multiplicative", "shared"]:
            arr = sorted(by_fam[fam], key=lambda t: (-len(t[6]), len(t[5])))
            tasks.extend(arr[:per_fam])
    else:
        for fam in ["independent", "mixed", "multiplicative", "shared"]:
            tasks.extend(by_fam[fam])

    print(f"Running CP-SAT recombination on {len(tasks)} puzzles (time={args.time}s, workers={args.workers})...")
    t0 = time.time()
    wins = []
    counts = collections.Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(solve_one, tasks):
            counts[res["status"]] += 1
            if res["new"] < res["old"]:
                wins.append(res)
                print(f"  WIN {res['id']}: {res['old']} -> {res['new']} (obj={res.get('obj')}, {res['status']})", flush=True)
            elif res["status"] == "SCHED_FAIL":
                print(f"  SCHED_FAIL {res['id']}: old={res['old']} obj={res.get('obj')}", flush=True)

    print(f"Done in {time.time() - t0:.1f}s. Statuses: {dict(counts)}, Wins: {len(wins)}, Total saved: {sum(w['old'] - w['new'] for w in wins)}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for w in wins:
            f.write(json.dumps(w, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
