import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "other")
from validator import validate_program

OPS = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: a // b,
}


class Puz:
    __slots__ = ("id", "starts", "targets", "uniq_targets", "limit", "regs")

    def __init__(self, pid, starts, targets, limit, regs):
        self.id = pid
        self.starts = [int(x) for x in starts]
        self.targets = [int(x) for x in targets]
        self.uniq_targets = sorted(set(self.targets) - set(self.starts))
        self.limit = int(limit)
        self.regs = int(regs)


def load_puzzles_and_best(best_csv="model/model_49/submission.csv"):
    df_p = pd.read_csv("data/competition/puzzles.csv")
    df_s = pd.read_csv(best_csv).set_index("id")
    fams = json.loads(Path("data/external/rosswade/families.json").read_text())
    pmap = {}
    progs = {}
    for row in df_p.itertuples():
        pid = row.id
        starts = json.loads(row.starting_values)
        targets = json.loads(row.targets)
        pmap[pid] = Puz(pid, starts, targets, row.value_limit, row.registers)
        progs[pid] = json.loads(df_s.loc[pid, "program"])
    return pmap, progs, fams


def analyze_prog(p: Puz, prog):
    regs = list(p.starts) + [None] * (p.regs - len(p.starts))
    sset = set(p.starts)
    rec = {}
    for op, i, j, d in prog:
        a, b = regs[i], regs[j]
        v = OPS[op](a, b)
        regs[d] = v
        if v not in sset and v not in rec:
            rec[v] = (op, a, b)
    cones = {}
    for t in p.uniq_targets:
        c = set()
        st = [t]
        while st:
            u = st.pop()
            if u in sset or u in c or u not in rec:
                continue
            c.add(u)
            _, a, b = rec[u]
            st.append(a)
            st.append(b)
        cones[t] = frozenset(c)
    return rec, frozenset(rec.keys()), cones


def mids_hash(mids):
    return hashlib.blake2b(",".join(str(x) for x in sorted(mids)).encode(), digest_size=12).hexdigest()


def list_schedule_dag(p: Puz, chosen_map):
    seeds = list(p.starts)
    sset = set(seeds)
    users = collections.defaultdict(list)
    for v, (_, a, b) in chosen_map.items():
        users[a].append(v)
        if b != a:
            users[b].append(v)
    depth = {}

    def get_dep(v):
        if v in sset:
            return 0
        if v in depth:
            return depth[v]
        depth[v] = -1
        _, a, b = chosen_map[v]
        da, db = get_dep(a), get_dep(b)
        if da < 0 or db < 0:
            return -1
        depth[v] = 1 + max(da, db)
        return depth[v]

    for v in chosen_map:
        if get_dep(v) < 0:
            return None

    rem_use = {v: len(users[v]) for v in list(chosen_map) + seeds}
    indeg = {v: sum(1 for x in {chosen_map[v][1], chosen_map[v][2]} if x not in sset) for v in chosen_map}
    ready = [v for v in chosen_map if indeg[v] == 0]
    val_reg = {v: idx for idx, v in enumerate(seeds)}
    free_regs = list(range(len(seeds), p.regs))
    prog = []

    while ready:
        def prio(v):
            _, a, b = chosen_map[v]
            freed = (1 if rem_use[a] == 1 else 0) + (1 if (b != a and rem_use[b] == 1) else 0)
            need_slot = 1 if users[v] else 0
            return (need_slot - freed, -len(users[v]), depth[v])

        ready.sort(key=prio)
        v = ready.pop(0)
        op, a, b = chosen_map[v]
        ia, ib = val_reg[a], val_reg[b]
        rem_use[a] -= 1
        if b != a:
            rem_use[b] -= 1
        for o in (a, b):
            if o in val_reg and rem_use[o] == 0:
                free_regs.append(val_reg.pop(o))
        if not free_regs:
            for o in list(val_reg):
                if rem_use[o] == 0:
                    free_regs.append(val_reg.pop(o))
                    break
        if not free_regs:
            return None
        d = free_regs.pop()
        prog.append([op, ia, ib, d])
        if users[v]:
            val_reg[v] = d
        else:
            free_regs.append(d)
        for u in users[v]:
            indeg[u] -= 1
            if indeg[u] == 0:
                ready.append(u)

    if len(prog) != len(chosen_map):
        return None
    ok, _ = validate_program(p.starts, p.targets, p.limit, p.regs, prog)
    return prog if ok else None


def encode_p_block(p: Puz, prog):
    head = (
        ["P", p.id, str(len(p.starts))]
        + [str(x) for x in p.starts]
        + [str(len(p.targets))]
        + [str(x) for x in p.targets]
        + [str(p.limit), str(p.regs), str(len(prog))]
    )
    return "\n".join([" ".join(head)] + [f"{op} {i} {j} {d}" for op, i, j, d in prog]) + "\n"


def parse_r_blocks(txt, want_pid=None):
    out = []
    lines = txt.splitlines()
    k = 0
    while k < len(lines):
        toks = lines[k].split()
        if len(toks) >= 4 and toks[0] in ("R", "V") and (want_pid is None or toks[1] == want_pid):
            pid = toks[1]
            n = int(toks[3])
            prog = []
            for ln in lines[k + 1 : k + 1 + n]:
                sp = ln.split()
                if len(sp) == 4:
                    prog.append([sp[0], int(sp[1]), int(sp[2]), int(sp[3])])
            if len(prog) == n:
                out.append((toks[0], pid, prog))
            k += n + 1
        else:
            k += 1
    return out


def schedule_vset_via_hyperwalk(p: Puz, hint_prog, chosen_vals, sched_time=2, tries=25, iters=80000):
    sf = Path(f"/tmp/hyb_{p.id}_{os.getpid()}_{threading.get_ident()}.sets")
    try:
        Lb = len(hint_prog)
        sf.write_text(
            f"V {p.id} {Lb} {len(chosen_vals)} {len(chosen_vals) - Lb} 1 "
            + " ".join(str(v) for v in chosen_vals)
            + "\n"
        )
        cp = subprocess.run(
            [
                "other/bin/hyperwalk",
                "--time", str(sched_time),
                "--seed", str(49100 + len(chosen_vals)),
                "--sched-tries", str(tries),
                "--sched-iters", str(iters),
                "--seed-sets", str(sf),
            ],
            input=encode_p_block(p, hint_prog),
            capture_output=True,
            text=True,
            timeout=12,
        )
        best = None
        for tag, pid, pr in parse_r_blocks(cp.stdout, p.id):
            ok, _ = validate_program(p.starts, p.targets, p.limit, p.regs, pr)
            if ok and (best is None or len(pr) < len(best)):
                best = pr
        return best
    except Exception:
        return None
    finally:
        sf.unlink(missing_ok=True)


def build_hybrid_dag(p: Puz, recA, recB, conesA, conesB, choice):
    sset = set(p.starts)
    needA, needB = set(), set()
    for t, c in choice.items():
        if c == 0:
            needA |= conesA[t]
        else:
            needB |= conesB[t]
    chosen_nodes = needA | needB
    cmap = {}
    for v in chosen_nodes:
        inA = v in recA and (recA[v][1] in sset or recA[v][1] in chosen_nodes) and (recA[v][2] in sset or recA[v][2] in chosen_nodes)
        inB = v in recB and (recB[v][1] in sset or recB[v][1] in chosen_nodes) and (recB[v][2] in sset or recB[v][2] in chosen_nodes)
        if v in needA and inA:
            cmap[v] = recA[v]
        elif v in needB and inB:
            cmap[v] = recB[v]
        elif inA:
            cmap[v] = recA[v]
        elif inB:
            cmap[v] = recB[v]
        else:
            return None
    return cmap


def run_stage1_hybrids(pmap, progs, workers=12):
    t0 = time.time()
    by_pid = {pid: {} for pid in pmap}
    for pid, p in pmap.items():
        rec, mids, cones = analyze_prog(p, progs[pid])
        by_pid[pid][mids] = (len(progs[pid]), progs[pid], rec, cones)

    for jp in ("other/lineage_bank.jsonl", "other/m49_local_wins.jsonl", "other/m49_local_alts.jsonl"):
        p_jp = Path(jp)
        if not p_jp.exists():
            continue
        for ln in p_jp.open("r", encoding="utf-8"):
            if not ln.strip():
                continue
            d = json.loads(ln)
            pid = d.get("id")
            if "lineages" in d:
                items = [lin["program"] for lin in d["lineages"]]
            else:
                items = [d.get("program") or d.get("p")]
            if pid not in pmap:
                continue
            puz = pmap[pid]
            Lb = len(progs[pid])
            for pr in items:
                if not pr or len(pr) > Lb + 3:
                    continue
                ok, _ = validate_program(puz.starts, puz.targets, puz.limit, puz.regs, pr)
                if not ok:
                    continue
                rec, mids, cones = analyze_prog(puz, pr)
                if mids not in by_pid[pid] or len(pr) < by_pid[pid][mids][0]:
                    by_pid[pid][mids] = (len(pr), pr, rec, cones)

    candidates = []
    for pid, mdict in by_pid.items():
        if len(mdict) < 2:
            continue
        p = pmap[pid]
        Lb = len(progs[pid])
        T = p.uniq_targets
        if len(T) < 4:
            continue
        lins = sorted(mdict.values(), key=lambda x: x[0])[:10]
        _, _, recA, conesA = lins[0]
        midsA = frozenset(recA.keys())
        seen_hyb_mids = set(mdict.keys())

        for b_idx in range(1, len(lins)):
            _, _, recB, conesB = lins[b_idx]
            midsB = frozenset(recB.keys())
            ov = len(midsA & midsB) / max(1, len(midsA | midsB))
            if ov > 0.92:
                continue
            for mode in (0, 1, 2):
                if mode == 0:
                    choice = {t: 0 for t in T}
                elif mode == 1:
                    choice = {t: 1 for t in T}
                else:
                    choice = {t: (0 if len(conesA[t]) <= len(conesB[t]) else 1) for t in T}
                    if sum(choice.values()) == 0 or sum(choice.values()) == len(T):
                        continue
                for _ in range(4):
                    changed = False
                    for t in T:
                        base = set()
                        for u in T:
                            if u != t:
                                base |= conesA[u] if choice[u] == 0 else conesB[u]
                        c0 = len(base | conesA[t])
                        c1 = len(base | conesB[t])
                        n1 = sum(choice.values())
                        if mode == 2:
                            if choice[t] == 0 and c1 < c0 and n1 + 1 <= int(0.82 * len(T)):
                                choice[t] = 1
                                changed = True
                            elif choice[t] == 1 and c0 < c1 and n1 - 1 >= max(1, int(0.18 * len(T))):
                                choice[t] = 0
                                changed = True
                        else:
                            if choice[t] == 0 and c1 < c0:
                                choice[t] = 1
                                changed = True
                            elif choice[t] == 1 and c0 < c1:
                                choice[t] = 0
                                changed = True
                    if not changed:
                        break
                n1 = sum(choice.values())
                if min(n1, len(T) - n1) < max(2, int(0.12 * len(T))):
                    continue
                union = set()
                for u in T:
                    union |= conesA[u] if choice[u] == 0 else conesB[u]
                u_f = frozenset(union)
                if u_f in seen_hyb_mids:
                    continue
                ex = len(union) - Lb
                if ex <= 3:
                    cmap = build_hybrid_dag(p, recA, recB, conesA, conesB, choice)
                    if cmap is not None:
                        seen_hyb_mids.add(u_f)
                        candidates.append((ex, ov, pid, cmap, sorted(union), f"HYB_AxB_ex{ex}_ov{ov:.2f}"))

    candidates.sort(key=lambda x: (x[0], x[1]))
    dedup_cands = []
    cnt_p = collections.Counter()
    for c in candidates:
        if cnt_p[c[2]] >= 3:
            continue
        cnt_p[c[2]] += 1
        dedup_cands.append(c)

    print(
        f"[STAGE 1 SCAN @ {time.time()-t0:.1f}s] {len(dedup_cands)} novel Hybrid A x B DAGs across {len(cnt_p)} puzzles "
        f"(ex<=0: {sum(1 for c in dedup_cands if c[0]<=0)}, ex=1: {sum(1 for c in dedup_cands if c[0]==1)}, ex=2..3: {sum(1 for c in dedup_cands if c[0]>=2)})",
        flush=True,
    )

    def sched_one(cand):
        ex, ov, pid, cmap, uvals, tag = cand
        p = pmap[pid]
        hp = list_schedule_dag(p, cmap)
        if hp is None:
            hp = schedule_vset_via_hyperwalk(p, progs[pid], uvals, sched_time=2, tries=25, iters=80000)
        if hp is not None:
            ok, info = validate_program(p.starts, p.targets, p.limit, p.regs, hp)
            if ok:
                return (info - len(progs[pid]), ov, pid, hp, tag)
        return None

    direct_wins = []
    hybrids = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex_pool:
        for res in ex_pool.map(sched_one, dedup_cands):
            if res is None:
                continue
            r_ex, ov, pid, hp, tag = res
            if r_ex < 0:
                direct_wins.append((pid, len(progs[pid]), len(hp), hp, tag))
                progs[pid] = hp
            elif r_ex <= 3:
                hybrids.append((r_ex, ov, pid, hp, tag))

    hybrids.sort(key=lambda x: (x[0], x[1]))
    with open("other/m49_hybrids.jsonl", "w", encoding="utf-8") as hf:
        for r_ex, ov, pid, hp, tag in hybrids:
            hf.write(json.dumps({"id": pid, "ex": r_ex, "ov": round(ov, 4), "len": len(hp), "tag": tag, "program": hp}, separators=(",", ":")) + "\n")

    if direct_wins:
        with open("other/m49_local_wins.jsonl", "a", encoding="utf-8") as wf:
            for pid, old_n, new_n, hp, tag in direct_wins:
                print(f"  >>> [STAGE 1 DIRECT WIN -{old_n-new_n}] {pid}: {old_n} -> {new_n} ({tag})", flush=True)
                wf.write(json.dumps({"id": pid, "old": old_n, "len": new_n, "tag": tag, "program": hp}, separators=(",", ":")) + "\n")

    print(
        f"[STAGE 1 DONE @ {time.time()-t0:.1f}s] direct_wins={len(direct_wins)} | verified_hybrids={len(hybrids)} "
        f"(ex=0: {sum(1 for x in hybrids if x[0]==0)}, ex=1: {sum(1 for x in hybrids if x[0]==1)}, ex=2..3: {sum(1 for x in hybrids if x[0]>=2)})",
        flush=True,
    )
    return hybrids, by_pid


def run_wj_batch(exe_path, rounds, jobs_meta, start_variant, seed_base, progs, seeds_pool):
    lines = [str(len(jobs_meta))]
    tapes_list = []
    for idx, (p, rep) in enumerate(jobs_meta):
        pid = p.id
        best_p = progs[pid]
        alts = [ap for ap in seeds_pool.get(pid, []) if ap != best_p and len(ap) <= len(best_p) + 3][:6]
        tapes = [best_p] + alts
        if start_variant and alts:
            alt = alts[rep % len(alts)]
            tapes = [alt, best_p] + [t for t in alts if t is not alt]
        tapes_list.append(tapes)
        uniq_t = sorted(set(p.targets))
        sd = (seed_base + int(pid.split("_")[1]) + 7919 * rep + 131 * idx) % (2**31)
        lines.append(f"{p.limit} {p.regs} {rounds} 0 {sd}")
        lines.append(" ".join(map(str, [len(p.starts)] + p.starts)))
        lines.append(" ".join(map(str, [len(uniq_t)] + uniq_t)))
        lines.append(str(len(tapes)))
        for t in tapes:
            lines.append(str(len(t)))
            for op, a, b, d in t:
                lines.append(f"{op} {a} {b} {d}")
    inp = "\n".join(lines) + "\n"
    try:
        cp = subprocess.run([exe_path], input=inp, capture_output=True, text=True, timeout=300)
    except Exception:
        return [], []
    wins = []
    alts_out = []
    out_lines = cp.stdout.splitlines()
    for (p, _), ln in zip(jobs_meta, out_lines):
        tok = ln.split()
        if not tok:
            continue
        try:
            n_ops = int(tok[0])
            prog = [[tok[i], int(tok[i + 1]), int(tok[i + 2]), int(tok[i + 3])] for i in range(1, 1 + 4 * n_ops, 4)]
        except Exception:
            continue
        ok, info = validate_program(p.starts, p.targets, p.limit, p.regs, prog)
        if not ok:
            continue
        cur_best = len(progs[p.id])
        if info < cur_best:
            wins.append((p.id, prog, info))
        elif info <= cur_best + 2:
            alts_out.append((p.id, prog, info))
    return wins, alts_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-stage1", action="store_true")
    ap.add_argument("--skip-stage1", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--minutes", type=float, default=50.0)
    ap.add_argument("--seed", type=int, default=490100)
    args = ap.parse_args()

    pmap, progs, fams = load_puzzles_and_best("model/model_49/submission.csv")
    # Apply any previous local wins cleanly
    if Path("other/m49_local_wins.jsonl").exists():
        for ln in open("other/m49_local_wins.jsonl", "r", encoding="utf-8"):
            if not ln.strip():
                continue
            d = json.loads(ln)
            pid, pr = d["id"], d["program"]
            p = pmap[pid]
            ok, info = validate_program(p.starts, p.targets, p.limit, p.regs, pr)
            if ok and info < len(progs[pid]):
                progs[pid] = pr

    start_tot = sum(len(v) for v in progs.values())
    print(f"=== LOCAL M49 ENGINE | start_tot={start_tot:,} | workers={args.workers} ===", flush=True)
    if args.skip_stage1 and Path("other/m49_hybrids.jsonl").exists():
        hybrids = []
        for ln in open("other/m49_hybrids.jsonl", "r", encoding="utf-8"):
            if ln.strip():
                d = json.loads(ln)
                hybrids.append((d["ex"], d["ov"], d["id"], d["program"], d["tag"]))
        by_pid = {pid: {} for pid in pmap}
        for jp in ("other/lineage_bank.jsonl", "other/m49_local_wins.jsonl", "other/m49_local_alts.jsonl"):
            p_jp = Path(jp)
            if not p_jp.exists():
                continue
            for ln in p_jp.open("r", encoding="utf-8"):
                if not ln.strip():
                    continue
                d = json.loads(ln)
                pid = d.get("id")
                if pid not in pmap:
                    continue
                items = [lin["program"] for lin in d["lineages"]] if "lineages" in d else [d.get("program") or d.get("p")]
                for pr in items:
                    if pr and len(pr) <= len(progs[pid]) + 3:
                        by_pid[pid][hashlib.blake2b(json.dumps(pr).encode(), digest_size=12).hexdigest()] = (len(pr), pr, None, None)
        print(f"[STAGE 1 SKIPPED] Loaded {len(hybrids)} verified hybrids + lineage bank.", flush=True)
    else:
        hybrids, by_pid = run_stage1_hybrids(pmap, progs, workers=args.workers)
    if args.only_stage1:
        return

    t0 = time.time()
    deadline = t0 + args.minutes * 60.0
    m46 = pd.read_csv("model/model_46/submission.csv").set_index("id")
    m48 = pd.read_csv("model/model_48/submission.csv").set_index("id")
    changed_m48 = {pid for pid in pmap if len(json.loads(m48.loc[pid, "program"])) < len(json.loads(m46.loc[pid, "program"]))}

    # Build ordered seeds pool (hybrids first!)
    seeds_pool = collections.defaultdict(list)
    seen_seed_str = collections.defaultdict(set)
    for pid, pr in progs.items():
        seen_seed_str[pid].add(json.dumps(pr))
    for r_ex, ov, pid, hp, _ in hybrids:
        k = json.dumps(hp)
        if k not in seen_seed_str[pid]:
            seen_seed_str[pid].add(k)
            seeds_pool[pid].append(hp)
    for pid, mdict in by_pid.items():
        recs = sorted(mdict.values(), key=lambda x: x[0])
        for _, pr, _, _ in recs:
            k = json.dumps(pr)
            if k not in seen_seed_str[pid]:
                seen_seed_str[pid].add(k)
                seeds_pool[pid].append(pr)

    # Priority scoring for Stage 2 local sweep
    rows = []
    for pid, p in pmap.items():
        ops = len(progs[pid])
        nt = max(1, len(p.targets))
        med_b = float(np.median([t.bit_length() for t in p.targets]))
        rows.append({"pid": pid, "fam": fams[pid], "ops": ops, "nt": nt, "opt": ops / nt, "b_bin": (med_b // 6) * 6})
    df = pd.DataFrame(rows)
    df["med_opt"] = df.groupby(["fam", "b_bin"])["opt"].transform("median")
    df["excess"] = (df["opt"] - df["med_opt"]) * df["nt"]

    hyb_ex01 = {pid for r_ex, _, pid, _, _ in hybrids if r_ex <= 1}
    special_pids = {"scored_0774", "scored_0470", "scored_0450"}
    prio_list = []
    for r in df.itertuples():
        pid = r.pid
        sc = r.excess + 0.04 * r.ops
        if pid in changed_m48 or pid in special_pids:
            sc += 80.0
        if pid in hyb_ex01:
            sc += 50.0
        if r.fam in ("independent", "mixed", "shared"):
            sc += 5.0
        if len(seeds_pool.get(pid, [])) >= 2:
            sc += 4.0
        prio_list.append((sc, pid))
    prio_list.sort(reverse=True)

    hot_pids = [pid for _, pid in prio_list[:180]]
    all_mid_pids = [pid for _, pid in prio_list[:420]]

    lock = threading.Lock()
    cur_tot = sum(len(v) for v in progs.values())
    wins_cnt = 0

    def record_win(pid, prog, tag):
        nonlocal cur_tot, wins_cnt
        p = pmap[pid]
        ok, info = validate_program(p.starts, p.targets, p.limit, p.regs, prog)
        if not ok:
            return
        with lock:
            old_n = len(progs[pid])
            if info >= old_n:
                return
            progs[pid] = prog
            cur_tot -= (old_n - info)
            wins_cnt += 1
            k = json.dumps(prog)
            if k not in seen_seed_str[pid]:
                seen_seed_str[pid].add(k)
                seeds_pool[pid].insert(0, prog)
            print(f"  >>> [LOCAL WIN -{old_n-info}] {pid}: {old_n} -> {info} ({tag}) | tot={cur_tot:,} | dt={time.time()-t0:.0f}s", flush=True)
            with open("other/m49_local_wins.jsonl", "a", encoding="utf-8") as wf:
                wf.write(json.dumps({"id": pid, "old": old_n, "len": info, "tag": tag, "program": prog}, separators=(",", ":")) + "\n")

    def record_alt(pid, prog):
        p = pmap[pid]
        ok, info = validate_program(p.starts, p.targets, p.limit, p.regs, prog)
        if not ok:
            return
        with lock:
            if info > len(progs[pid]) + 2:
                return
            k = json.dumps(prog)
            if k in seen_seed_str[pid]:
                return
            seen_seed_str[pid].add(k)
            seeds_pool[pid].append(prog)
            with open("other/m49_local_alts.jsonl", "a", encoding="utf-8") as af:
                af.write(json.dumps({"id": pid, "len": info, "program": prog}, separators=(",", ":")) + "\n")

    # Quick RB-WRS pass on top 48 hot/changed/special puzzles first (~3 min across 12 threads)
    rb_targets = [pmap[pid] for _, pid in prio_list[:48] if time.time() < deadline]
    print(f"[STAGE 2A] Running RB-WRS (time=18s, maxk=10, beam=28) on top {len(rb_targets)} priority puzzles...", flush=True)

    def run_rb_one(p: Puz):
        if time.time() >= deadline:
            return []
        inp = encode_p_block(p, progs[p.id])
        cp = subprocess.run(
            ["other/bin/rb_wrs", "--time", "18", "--seed", str(args.seed + int(p.id.split("_")[1])), "--maxk", "10", "--beam", "28"],
            input=inp, capture_output=True, text=True, timeout=60,
        )
        return parse_r_blocks(cp.stdout)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(run_rb_one, rb_targets):
            for tag, pid, pr in res:
                if tag == "R":
                    record_win(pid, pr, "rb_wrs")
                else:
                    record_alt(pid, pr)

    # Iterative WJ Seeded Strategy Cycles until deadline
    specs = [
        ("other/bin/wj_anneal_seeded", "wj_anneal_best", 800, False, hot_pids),
        ("other/bin/wj_anneal_seeded", "wj_anneal_alt", 800, True, hot_pids),
        ("other/bin/wj_incremental_seeded", "wj_inc_alt", 800, True, hot_pids),
        ("other/bin/wj_compact_rotate", "wj_rot", 150, True, all_mid_pids),
        ("other/bin/wj_quartet", "wj_quartet", 450, True, hot_pids),
        ("other/bin/wj_anneal_seeded", "wj_anneal_deep", 1400, True, all_mid_pids),
    ]
    cyc = 0
    while time.time() < deadline:
        cyc += 1
        for exe_p, tag, rnds, start_var, pid_list in specs:
            if time.time() >= deadline:
                break
            t_pass = time.time()
            jobs = [(pmap[pid], cyc) for pid in pid_list]
            batch_sz = 2 if "compact_rotate" in exe_p else 3
            batches = [jobs[i : i + batch_sz] for i in range(0, len(jobs), batch_sz)]
            seed_here = args.seed + cyc * 100003 + rnds

            def _do(b):
                if time.time() >= deadline:
                    return [], []
                return run_wj_batch(exe_p, rnds, b, start_var, seed_here, progs, seeds_pool)

            pwins, palts = 0, 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                for wlist, alist in ex.map(_do, batches):
                    for pid, pr, _ in wlist:
                        pwins += 1
                        record_win(pid, pr, f"{tag}_c{cyc}")
                    for pid, pr, _ in alist:
                        palts += 1
                        record_alt(pid, pr)
            print(
                f"[STAGE 2B c{cyc} {tag}] batches={len(batches)} pwins={pwins} palts={palts} "
                f"dt={time.time()-t_pass:.1f}s | tot={cur_tot:,} | rem={max(0.0, deadline-time.time()):.0f}s",
                flush=True,
            )

    print(f"=== LOCAL M49 FINISHED: total={cur_tot:,} (saved {start_tot - cur_tot}) in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
