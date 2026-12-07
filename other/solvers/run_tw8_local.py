import argparse
import collections
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "other")
from validator import validate_program

PRIORITY_IDS = [
    "scored_0193", "scored_0517", "scored_0549", "scored_0740", "scored_0757",
    "scored_0618", "scored_0528", "scored_0693", "scored_0923", "scored_0714",
    "scored_0274", "scored_0608", "scored_0653", "scored_0062", "scored_0162",
    "scored_0154", "scored_0896",
]


def extract_values(starts, prog):
    regs = [None] * 64
    for i, v in enumerate(starts):
        regs[i] = int(v)
    seen = {int(v) for v in starts}
    for op, s1, s2, dst in prog:
        a, b = regs[s1], regs[s2]
        if op == "+":
            r = a + b
        elif op == "-":
            r = a - b
        elif op == "*":
            r = a * b
        else:
            r = a // b
        regs[dst] = r
        seen.add(r)
    return seen


def calc_max_priv_excl(starts, targets, prog):
    regs = [None] * 64
    for i, v in enumerate(starts):
        regs[i] = int(v)
    sset = {int(v) for v in starts}
    val_deps = {}
    for op, s1, s2, dst in prog:
        a, b = regs[s1], regs[s2]
        r = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        regs[dst] = r
        if r not in val_deps and r not in sset:
            val_deps[r] = (a, b)
    cones = {}
    use = {}

    def get_cone(v, memo):
        if v in memo or v in sset or v not in val_deps:
            return
        memo.add(v)
        a, b = val_deps[v]
        get_cone(a, memo)
        get_cone(b, memo)

    for t in targets:
        c = set()
        get_cone(int(t), c)
        cones[int(t)] = c
        for x in c:
            use[x] = use.get(x, 0) + 1
    if not targets:
        return 0
    return max(sum(1 for x in cones[int(t)] if x != int(t) and use[x] == 1) for t in targets)


def encode_p_block(pid, starts, targets, limit, regs, prog, alts, hubs):
    s = ["P", pid, str(len(starts))] + [str(x) for x in starts]
    s += [str(len(targets))] + [str(x) for x in targets]
    s += [str(limit), str(regs), str(len(prog))]
    lines = [" ".join(s)] + [f"{op} {i} {j} {d}" for op, i, j, d in prog]
    for ap in alts[:8]:
        lines.append(f"A {pid} {len(ap)}")
        lines.extend(f"{op} {i} {j} {d}" for op, i, j, d in ap)
    if hubs:
        lines.append("H " + " ".join(str(h) for h in hubs))
    return "\n".join(lines) + "\n"


def parse_tw8_output(text):
    r_progs = {}
    v_sets = {}
    lines = text.splitlines()
    k = 0
    while k < len(lines):
        ln = lines[k].split()
        if not ln:
            k += 1
            continue
        if ln[0] == "R" and len(ln) >= 4:
            pid = ln[1]
            old_n = int(ln[2])
            n = int(ln[3])
            prog = []
            for t in range(n):
                op, i, j, d = lines[k + 1 + t].split()
                prog.append([op, int(i), int(j), int(d)])
            r_progs[pid] = (old_n, prog)
            k += n + 1
        elif ln[0] == "V" and len(ln) >= 5:
            pid = ln[1]
            old_n = int(ln[2])
            vlen = int(ln[3])
            vals = [int(x) for x in ln[4:]]
            v_sets[pid] = (old_n, vlen, vals)
            k += 1
        else:
            k += 1
    return r_progs, v_sets


def select_puzzles(puz_df, m47_df, families, limit_n):
    rows = []
    for pid in puz_df.index:
        r = puz_df.loc[pid]
        starts = json.loads(r["starting_values"])
        targets = json.loads(r["targets"])
        limit = int(r["value_limit"])
        regs = int(r["registers"])
        prog = json.loads(m47_df.loc[pid, "program"])
        ops = len(prog)
        nt = len(targets)
        max_b = max(int(t).bit_length() for t in targets)
        med_b = float(np.median([int(t).bit_length() for t in targets]))
        priv_excl = calc_max_priv_excl(starts, targets, prog)
        fam = families.get(pid, "unknown")
        rows.append({
            "pid": pid, "fam": fam, "starts": starts, "targets": targets,
            "limit": limit, "regs": regs, "prog": prog, "ops": ops, "nt": nt,
            "opt": ops / nt, "max_b": max_b, "med_b": med_b, "priv": priv_excl,
        })
    df = pd.DataFrame(rows)
    df["b_bin"] = (df["med_b"] // 6) * 6
    df["med_opt"] = df.groupby(["fam", "b_bin"])["opt"].transform("median")
    df["excess"] = (df["opt"] - df["med_opt"]) * df["nt"]

    by_id = df.set_index("pid")
    selected = []
    seen = set()

    # 1. Explicit priority IDs first
    for pid in PRIORITY_IDS:
        if pid in by_id.index and pid not in seen:
            selected.append(pid)
            seen.add(pid)

    # 2. All small and multiplicative puzzles with priv >= 3 (sorted by excess descending)
    sm_mult = df[df["fam"].isin(["small", "multiplicative"]) & (df["priv"] >= 3)].sort_values("excess", ascending=False)
    for pid in sm_mult["pid"]:
        if pid not in seen:
            selected.append(pid)
            seen.add(pid)

    # 3. Fill up to limit_n with highest-excess <50b / shared / multiplicative / small puzzles
    pool = df[(df["max_b"] < 50) | df["fam"].isin(["shared", "multiplicative", "small"])].sort_values("excess", ascending=False)
    for pid in pool["pid"]:
        if len(selected) >= limit_n:
            break
        if pid not in seen:
            selected.append(pid)
            seen.add(pid)

    selected = selected[:limit_n]
    return [by_id.loc[pid].to_dict() | {"pid": pid} for pid in selected]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--time", type=float, default=65.0)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--seed", type=int, default=48000)
    args = ap.parse_args()

    workers = max(1, min(8, args.workers))
    t0 = time.time()

    puz_df = pd.read_csv("data/competition/puzzles.csv").set_index("id")
    base_csv = "model/model_50/submission.csv" if Path("model/model_50/submission.csv").exists() else "model/model_49/submission.csv"
    base_df = pd.read_csv(base_csv).set_index("id")
    families = json.loads(Path("data/external/rosswade/families.json").read_text(encoding="utf-8"))
    cf_hubs = json.loads(Path("other/cf_hubs.json").read_text(encoding="utf-8"))

    alts_map = collections.defaultdict(list)
    seen_alts = collections.defaultdict(set)
    for jp in ("other/m49_hybrids.jsonl", "other/m49_local_alts.jsonl"):
        if Path(jp).exists():
            for ln in open(jp, "r", encoding="utf-8"):
                if ln.strip():
                    obj = json.loads(ln)
                    pid = obj.get("id")
                    pr = obj.get("program")
                    if pid and pr:
                        ks = json.dumps(pr, separators=(",", ":"))
                        if ks not in seen_alts[pid]:
                            seen_alts[pid].add(ks)
                            alts_map[pid].append(pr)
    with open("other/lineage_bank.jsonl", "r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            obj = json.loads(ln)
            pid = obj["id"]
            for lin in obj.get("lineages", []):
                pr = lin["program"]
                ks = json.dumps(pr, separators=(",", ":"))
                if ks not in seen_alts[pid]:
                    seen_alts[pid].add(ks)
                    alts_map[pid].append(pr)

    items = select_puzzles(puz_df, base_df, families, args.limit)
    fam_counts = collections.Counter(it["fam"] for it in items)
    print(f"Local Track 2 (triwalk_v8 from {base_csv}): {len(items)} puzzles, workers={workers}, time={args.time}s/puz, fams={dict(fam_counts)}", flush=True)

    wins_path = Path("other/m50_tw8_wins.jsonl")
    vsets_path = Path("other/m50_tw8_vsets.jsonl")
    wins_path.write_text("", encoding="utf-8")
    vsets_path.write_text("", encoding="utf-8")

    lock = threading.Lock()
    stats = collections.Counter()
    wins_by_fam = collections.Counter()
    gain_by_fam = collections.Counter()

    def run_one(idx, it):
        pid = it["pid"]
        fam = it["fam"]
        starts = it["starts"]
        targets = it["targets"]
        limit = int(it["limit"])
        regs = int(it["regs"])
        base_prog = it["prog"]
        old_len = len(base_prog)

        alts = [ap for ap in alts_map[pid] if ap != base_prog and len(ap) <= old_len + 6][:8]

        hubs = []
        if fam in ("shared", "multiplicative") and pid in cf_hubs:
            cur_vals = extract_values(starts, base_prog)
            missing = [
                h for h in cf_hubs[pid].get("hubs", [])
                if h.get("n_targets", 0) >= 3 and 1 < int(h["H"]) <= limit and int(h["H"]) not in cur_vals
            ]
            missing.sort(key=lambda h: (-h["n_targets"], h.get("max_abs_res", 10**18)))
            hubs = [int(h["H"]) for h in missing[:5]]

        inp = encode_p_block(pid, starts, targets, limit, regs, base_prog, alts, hubs)
        cmd = ["other/bin/triwalk_v8", "--time", str(args.time), "--seed", str(args.seed + idx)]
        try:
            r = subprocess.run(cmd, input=inp, capture_output=True, text=True, timeout=max(180, int(args.time) + 120))
        except Exception as e:
            with lock:
                stats["err"] += 1
                print(f"[{time.time()-t0:6.1f}s] ERR {pid}: {e}", flush=True)
            return

        r_progs, v_sets = parse_tw8_output(r.stdout)

        with lock:
            stats["done"] += 1
            if pid in r_progs:
                _, prog = r_progs[pid]
                ok, info = validate_program(starts, targets, limit, regs, prog)
                if ok and info < old_len:
                    gain = old_len - info
                    stats["wins"] += 1
                    stats["gain"] += gain
                    wins_by_fam[fam] += 1
                    gain_by_fam[fam] += gain
                    rec = {
                        "id": pid,
                        "family": fam,
                        "old_len": old_len,
                        "len": info,
                        "gain": gain,
                        "source": "triwalk_v8",
                        "program": prog,
                    }
                    with open(wins_path, "a", encoding="utf-8") as fw:
                        fw.write(json.dumps(rec, separators=(",", ":")) + "\n")
                    with open("other/m49_local_wins.jsonl", "a", encoding="utf-8") as lw:
                        lw.write(json.dumps({"id": pid, "old": old_len, "len": info, "tag": "m50_tw8_local", "program": prog}, separators=(",", ":")) + "\n")
                    print(
                        f"[{time.time()-t0:6.1f}s] WIN {pid} ({fam}): {old_len}->{info} (-{gain}) | total_wins={stats['wins']} total_gain={stats['gain']}",
                        flush=True,
                    )
                elif not ok:
                    stats["invalid_r"] += 1
                    print(f"[{time.time()-t0:6.1f}s] INVALID_R {pid}: {info}", flush=True)

            if pid in v_sets:
                _, vlen, vals = v_sets[pid]
                if vlen < old_len and (pid not in r_progs or len(r_progs[pid][1]) >= old_len):
                    sched_in = json.dumps({"id": pid, "starts": starts, "targets": targets, "limit": limit, "regs": regs, "cur_best": old_len, "values": vals}, separators=(",", ":")) + "\n"
                    sched_ok = False
                    try:
                        sc = subprocess.run(["other/bin/sched_v2", "--threads", "4", "--time", "20", "--beam", "2048"], input=sched_in, capture_output=True, text=True, timeout=60)
                        for sln in sc.stdout.splitlines():
                            if not sln.strip():
                                continue
                            sres = json.loads(sln)
                            if sres.get("status") == "OK":
                                sprog = sres["program"]
                                sok, sinfo = validate_program(starts, targets, limit, regs, sprog)
                                if sok and sinfo < old_len:
                                    sched_ok = True
                                    gain = old_len - sinfo
                                    stats["wins"] += 1
                                    stats["gain"] += gain
                                    wins_by_fam[fam] += 1
                                    gain_by_fam[fam] += gain
                                    with open(wins_path, "a", encoding="utf-8") as fw:
                                        fw.write(json.dumps({"id": pid, "family": fam, "old_len": old_len, "len": sinfo, "gain": gain, "source": "triwalk_v8+sched_v2", "program": sprog}, separators=(",", ":")) + "\n")
                                    with open("other/m49_local_wins.jsonl", "a", encoding="utf-8") as lw:
                                        lw.write(json.dumps({"id": pid, "old": old_len, "len": sinfo, "tag": "m50_tw8_schedv2", "program": sprog}, separators=(",", ":")) + "\n")
                                    print(f"[{time.time()-t0:6.1f}s] VSET+SCHED WIN {pid} ({fam}): {old_len}->{sinfo} (-{gain})", flush=True)
                    except Exception:
                        pass
                    if not sched_ok:
                        stats["vset_wins"] += 1
                        vrec = {
                            "id": pid,
                            "family": fam,
                            "old_len": old_len,
                            "vset_len": vlen,
                            "gain": old_len - vlen,
                            "source": "triwalk_v8",
                            "values": vals,
                        }
                        with open(vsets_path, "a", encoding="utf-8") as fv:
                            fv.write(json.dumps(vrec, separators=(",", ":")) + "\n")
                        print(
                            f"[{time.time()-t0:6.1f}s] VSET_WIN {pid} ({fam}): {old_len}->{vlen} (-{old_len - vlen})",
                            flush=True,
                        )

            if stats["done"] % 12 == 0 or stats["done"] == len(items):
                print(
                    f"[{time.time()-t0:6.1f}s] progress={stats['done']}/{len(items)} wins={stats['wins']} gain={stats['gain']} vsets={stats['vset_wins']} err={stats['err']}",
                    flush=True,
                )

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for idx, it in enumerate(items):
            ex.submit(run_one, idx, it)

    dt = time.time() - t0
    print("\n=== LOCAL TRACK 2 (triwalk_v8) COMPLETE ===", flush=True)
    print(f"Runtime: {dt:.1f}s ({dt/60:.2f} min)", flush=True)
    print(f"Searched: {stats['done']}/{len(items)} (err={stats['err']}, invalid_r={stats['invalid_r']})", flush=True)
    print(f"R Wins: {stats['wins']} puzzles, total gain = -{stats['gain']} ops", flush=True)
    print(f"Wins by family: {dict(wins_by_fam)}", flush=True)
    print(f"Gain by family: {dict(gain_by_fam)}", flush=True)
    print(f"VSET_WIN count: {stats['vset_wins']}", flush=True)


if __name__ == "__main__":
    main()
