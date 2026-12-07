import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

csv.field_size_limit(10**9)


def replay_stats(starts, targets, value_limit, num_registers, prog):
    regs = [None] * num_registers
    for i, v in enumerate(starts):
        regs[i] = int(v)
    seen = set(int(v) for v in starts)
    computed_counts = Counter()
    # Build value-level events by instruction index
    # Track exact register occupancy and value liveness
    recipes = {}
    val_at_reg = list(starts) + [None] * (num_registers - len(starts))
    # First pass: trace exact sequence of computed values and operands
    events = []
    for idx, instr in enumerate(prog):
        op, s1, s2, dst = instr
        a = regs[s1]
        b = regs[s2]
        if op == "+":
            res = a + b
        elif op == "-":
            res = a - b
        elif op == "*":
            res = a * b
        else:
            res = a // b
        regs[dst] = res
        seen.add(res)
        computed_counts[res] += 1
        events.append((idx, op, a, b, res, dst))
        if res not in recipes:
            recipes[res] = (op, a, b)

    # Compute last read index of each computed value (approximate liveness of distinct values)
    # Exact register occupancy: track non-None registers? Usually registers stay occupied once written.
    # Better: value liveness in the DAG/program: a computed value is live from its creation until its last read
    # (or if it's a target, at least when produced).
    last_use = {}
    for idx, (step_i, op, a, b, res, dst) in enumerate(events):
        last_use[a] = idx
        last_use[b] = idx

    # Peak live distinct values needed simultaneously (including starts that are used)
    start_set = set(starts)
    live_vals = set(v for v in start_set if v in last_use)
    peak_live_vals = len(live_vals)
    # Also simulate exact register pressure of distinct values if each computed value had its own slot until last_use:
    for idx, (step_i, op, a, b, res, dst) in enumerate(events):
        live_vals.add(res)
        if len(live_vals) > peak_live_vals:
            peak_live_vals = len(live_vals)
        if last_use.get(a, -1) <= idx and a in live_vals:
            live_vals.discard(a)
        if last_use.get(b, -1) <= idx and b in live_vals:
            live_vals.discard(b)
        if last_use.get(res, -1) <= idx and res in live_vals:
            live_vals.discard(res)

    # Also track register occupancy in the actual program (how many regs are live at each step)
    # A register r is live at step idx if its current value is read at some step >= idx
    reg_next_read = [None] * len(prog)
    # Backward scan over register reads/writes
    next_use_reg = {}
    live_regs_trace = []
    # Re-simulate forward with register-version tracking
    reg_ver = [i if i < len(starts) else None for i in range(num_registers)]
    ver_counter = len(starts)
    ver_last_read = {}
    ver_birth = {i: -1 for i in range(len(starts))}
    for idx, (op, s1, s2, dst) in enumerate(prog):
        v1 = reg_ver[s1]
        v2 = reg_ver[s2]
        ver_last_read[v1] = idx
        ver_last_read[v2] = idx
        nv = ver_counter
        ver_counter += 1
        ver_birth[nv] = idx
        reg_ver[dst] = nv

    peak_live_regs = 0
    for idx in range(len(prog)):
        cnt = 0
        for v, birth in ver_birth.items():
            if birth <= idx and ver_last_read.get(v, -1) >= idx:
                cnt += 1
        # also count dst written at idx if it's a target or used later
        if cnt > peak_live_regs:
            peak_live_regs = cnt

    unique_computed = len(computed_counts)
    remat = len(prog) - unique_computed

    # Fanout on unique DAG
    users = defaultdict(set)
    for v, (op, a, b) in recipes.items():
        users[a].add(v)
        users[b].add(v)
    fanouts = [len(users[v]) for v in recipes]
    avg_fanout = sum(fanouts) / len(fanouts) if fanouts else 0.0

    # Exclusive cone per target (on unique recipes)
    t_set = set(targets) - start_set
    excl_sum = 0
    for t in t_set:
        if t not in recipes:
            continue
        # nodes whose only path to any target goes through t? Approximate: nodes with single user chain from t
        # Exact: all nodes reachable from targets minus t, vs all nodes reachable from targets
        pass

    return {
        "len": len(prog),
        "unique_vals": unique_computed,
        "remat": remat,
        "peak_live_regs": peak_live_regs,
        "peak_live_vals": peak_live_vals,
        "avg_fanout": avg_fanout,
    }


def infer_family(starts, targets, value_limit):
    # Check if families.json exists first outside; fallback heuristic based on practice_puzzles structure
    if len(targets) <= 6 and max(targets) < 1000:
        return "tiny"
    return "unknown"


def main():
    puz_df = pd.read_csv("Data/competition/puzzles.csv")
    sub_df = pd.read_csv("Model/model19/submission.csv")
    merged = puz_df.merge(sub_df, on="id")

    families = {}
    fam_path = Path("Data/external/rosswade/families.json")
    if fam_path.exists():
        raw = json.loads(fam_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for k, v in raw.items():
                if isinstance(v, str):
                    families[k] = v
                elif isinstance(v, dict) and "family" in v:
                    families[k] = v["family"]
        elif isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict) and "id" in item and "family" in item:
                    families[item["id"]] = item["family"]

    lineage_counts = {}
    bank_path = Path("Other/lineage_bank.jsonl")
    if bank_path.exists():
        with open(bank_path, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                lineage_counts[obj["id"]] = len(obj["lineages"])

    rows = []
    for row in merged.itertuples():
        starts = json.loads(row.starting_values)
        targets = json.loads(row.targets)
        prog = json.loads(row.program)
        st = replay_stats(starts, targets, int(row.value_limit), int(row.registers), prog)
        n_t = len(set(targets) - set(starts))
        max_bits = max(targets).bit_length()
        fam = families.get(row.id, infer_family(starts, targets, int(row.value_limit)))
        rows.append(
            {
                "id": row.id,
                "family": fam,
                "len": st["len"],
                "n_targets": n_t,
                "len_per_t": st["len"] / max(1, n_t),
                "max_bits": max_bits,
                "unique_vals": st["unique_vals"],
                "remat": st["remat"],
                "peak_live_regs": st["peak_live_regs"],
                "peak_live_vals": st["peak_live_vals"],
                "avg_fanout": st["avg_fanout"],
                "lineages": lineage_counts.get(row.id, 1),
            }
        )

    df = pd.DataFrame(rows)
    print(f"Total puzzles: {len(df)}, Total instructions: {df['len'].sum()}")
    print(
        f"Total unique computed vals: {df['unique_vals'].sum()}, "
        f"Total REMATERIALIZATION instructions: {df['remat'].sum()} "
        f"(puzzles with remat > 0: {(df['remat'] > 0).sum()})"
    )
    print(
        f"Peak live regs >= 45: {(df['peak_live_regs'] >= 45).sum()}, "
        f"== 48: {(df['peak_live_regs'] == 48).sum()}, "
        f"Peak live vals >= 48: {(df['peak_live_vals'] >= 48).sum()}"
    )

    print("\n=== Breakdown by Family ===")
    g_fam = df.groupby("family").agg(
        count=("len", "count"),
        total_len=("len", "sum"),
        mean_len=("len", "mean"),
        mean_per_t=("len_per_t", "mean"),
        total_remat=("remat", "sum"),
        mean_peak_reg=("peak_live_regs", "mean"),
        avg_lineages=("lineages", "mean"),
    )
    print(g_fam.to_string())

    bins = [0, 60, 100, 140, 180, 220, 10000]
    labels = ["<60", "60-99", "100-139", "140-179", "180-219", "220+"]
    df["bucket"] = pd.cut(df["len"], bins=bins, labels=labels, right=False)
    print("\n=== Breakdown by Instruction-Length Bucket ===")
    g_bkt = df.groupby("bucket", observed=False).agg(
        count=("len", "count"),
        total_len=("len", "sum"),
        mean_len=("len", "mean"),
        mean_per_t=("len_per_t", "mean"),
        total_remat=("remat", "sum"),
        puzzles_remat=("remat", lambda s: (s > 0).sum()),
        mean_peak_reg=("peak_live_regs", "mean"),
    )
    print(g_bkt.to_string())

    print("\n=== Top 15 Puzzles by Rematerialization Waste ===")
    print(
        df.sort_values(["remat", "len"], ascending=[False, False])
        .head(15)[["id", "family", "len", "unique_vals", "remat", "peak_live_regs", "n_targets", "max_bits"]]
        .to_string(index=False)
    )

    print("\n=== Top 15 Puzzles by len / n_targets ===")
    print(
        df.sort_values(["len_per_t", "len"], ascending=[False, False])
        .head(15)[["id", "family", "len", "n_targets", "len_per_t", "max_bits", "remat", "lineages"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
