import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, "Other")
from validator import validate_program, validate_submission

csv.field_size_limit(10**9)

SKIP_NAMES = {
    "puzzles.csv",
    "practice_puzzles.csv",
    "sample_submission.csv",
    "sources.csv",
    "families.csv",
    "summary_by_family.csv",
    "search_stats.csv",
    "frontier_history.csv",
    "history.csv",
    "l9_summary.csv",
    "puzzle_stats.csv",
    "public_history.csv",
    "public_history_ts.csv",
    "our_notebooks_lb.csv",
    "race.csv",
    "experiments.csv",
    "headroom_independent_build.csv",
    "practice_structure_costs.csv",
    "public_lineage.csv",
}

OPF = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: a // b,
}


def compute_val_hash(starts, num_registers, program):
    regs = [None] * num_registers
    for i, v in enumerate(starts):
        regs[i] = int(v)
    computed = set()
    for op, s1, s2, dst in program:
        res = OPF[op](regs[s1], regs[s2])
        regs[dst] = res
        computed.add(res)
    val_str = ",".join(str(x) for x in sorted(computed))
    return hashlib.sha1(val_str.encode("utf-8")).hexdigest()[:16]


def validate_and_hash(starts, targets, value_limit, num_registers, prog_obj):
    if isinstance(prog_obj, str):
        if len(prog_obj.encode("utf-8")) > 131072:
            return False, None, None
        try:
            program = json.loads(prog_obj)
        except Exception:
            return False, None, None
    else:
        program = prog_obj
        cell = json.dumps(program, separators=(",", ":"))
        if len(cell.encode("utf-8")) > 131072:
            return False, None, None
    ok, _ = validate_program(starts, targets, value_limit, num_registers, program)
    if not ok:
        return False, None, None
    return True, program, compute_val_hash(starts, num_registers, program)


def main():
    puz_df = pd.read_csv("Data/competition/puzzles.csv")
    puzzles = []
    puz_map = {}
    for row in puz_df.itertuples():
        p = {
            "id": row.id,
            "starts": json.loads(row.starting_values),
            "targets": json.loads(row.targets),
            "value_limit": int(row.value_limit),
            "registers": int(row.registers),
        }
        puzzles.append(p)
        puz_map[row.id] = p

    m24_path = Path("Model/model24/submission.csv")
    m24_lens = {}
    if m24_path.exists():
        m24_df = pd.read_csv(m24_path).set_index("id")
        for pid in m24_df.index:
            m24_lens[pid] = len(json.loads(m24_df.loc[pid, "program"]))

    per_puz = {p["id"]: {} for p in puzzles}
    ext_best = {p["id"]: 999999 for p in puzzles}
    shard_best = {p["id"]: (999999, "") for p in puzzles}
    source_stats = []

    candidates_files = []
    if m24_path.exists():
        candidates_files.append(m24_path)
    ext_root = Path("Data/external")
    if ext_root.exists():
        for path in sorted(ext_root.rglob("*.csv")):
            if path.name in SKIP_NAMES:
                continue
            candidates_files.append(path)

    for fpath in candidates_files:
        try:
            with open(fpath, "r", encoding="utf-8", errors="replace", newline="") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                if not header or "id" not in header or "program" not in header:
                    continue
                id_idx = header.index("id")
                prog_idx = header.index("program")
                valid_cnt = 0
                total_steps = 0
                seen_ids = set()
                src_label = str(fpath)
                is_ext = str(fpath).startswith("Data/external/")
                for row in reader:
                    if len(row) <= max(id_idx, prog_idx):
                        continue
                    pid = row[id_idx]
                    if pid not in puz_map or pid in seen_ids:
                        continue
                    p = puz_map[pid]
                    ok, prog, val_hash = validate_and_hash(
                        p["starts"], p["targets"], p["value_limit"], p["registers"], row[prog_idx]
                    )
                    if not ok:
                        continue
                    seen_ids.add(pid)
                    valid_cnt += 1
                    plen = len(prog)
                    total_steps += plen
                    if is_ext and plen < ext_best[pid]:
                        ext_best[pid] = plen
                    cur = per_puz[pid].get(val_hash)
                    if cur is None or plen < cur[0]:
                        per_puz[pid][val_hash] = (plen, src_label, prog)
                if valid_cnt > 0:
                    source_stats.append((src_label, valid_cnt, total_steps))
                    print(f"Loaded {src_label}: valid={valid_cnt}/1000, sum={total_steps}")
        except Exception as e:
            print(f"Skipped {fpath}: {e}")

    # Load all programs from our 4 completed Kaggle CPU shards
    shard_wins_cnt = 0
    shard_vars_cnt = 0
    shard_root = Path("Other/kaggle_runs/m20_shards")
    if shard_root.exists():
        for jpath in sorted(shard_root.rglob("*.jsonl")):
            src_label = str(jpath)
            cnt = 0
            for ln in jpath.read_text(encoding="utf-8", errors="replace").splitlines():
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                    pid = rec.get("id")
                    prog = rec.get("program")
                except Exception:
                    continue
                if pid not in puz_map or prog is None:
                    continue
                p = puz_map[pid]
                ok, prog_v, val_hash = validate_and_hash(
                    p["starts"], p["targets"], p["value_limit"], p["registers"], prog
                )
                if not ok:
                    continue
                cnt += 1
                plen = len(prog_v)
                if plen < shard_best[pid][0]:
                    shard_best[pid] = (plen, src_label)
                cur = per_puz[pid].get(val_hash)
                if cur is None or plen < cur[0]:
                    per_puz[pid][val_hash] = (plen, src_label, prog_v)
            if "wins_" in jpath.name:
                shard_wins_cnt += cnt
            else:
                shard_vars_cnt += cnt
            print(f"Loaded shard jsonl {src_label}: valid={cnt}")

    out_sub = Path("Model/model26/submission.csv")
    out_bank = Path("Other/lineage_bank.jsonl")
    out_sub.parent.mkdir(parents=True, exist_ok=True)

    best_total = 0
    strict_wins = defaultdict(int)
    tie_counts = defaultdict(int)
    lineage_counts = []
    improved_vs_m24 = []
    shard_vs_m24 = []
    shard_vs_ext = []

    with open(out_sub, "w", encoding="utf-8", newline="") as fsub, open(
        out_bank, "w", encoding="utf-8"
    ) as fbank:
        writer = csv.writer(fsub)
        writer.writerow(["id", "program"])
        for p in puzzles:
            pid = p["id"]
            variants = sorted(
                ((plen, val_hash, src, prog) for val_hash, (plen, src, prog) in per_puz[pid].items()),
                key=lambda x: (x[0], x[1]),
            )
            if not variants:
                raise RuntimeError(f"No valid program found for puzzle {pid}")
            best_len, best_hash, best_src, best_prog = variants[0]
            best_total += best_len
            cell = json.dumps(best_prog, separators=(",", ":"))
            assert len(cell.encode("utf-8")) <= 131072
            writer.writerow([pid, cell])

            if pid in m24_lens and best_len < m24_lens[pid]:
                improved_vs_m24.append((pid, m24_lens[pid], best_len, best_src))

            sb_len, sb_src = shard_best[pid]
            if pid in m24_lens and sb_len < m24_lens[pid]:
                shard_vs_m24.append((pid, m24_lens[pid], sb_len, sb_src))
            if sb_len < ext_best[pid]:
                shard_vs_ext.append((pid, ext_best[pid], sb_len, sb_src))

            if len(variants) == 1 or variants[1][0] > best_len:
                strict_wins[best_src] += 1
            else:
                tie_counts[best_src] += 1

            kept = [
                {"len": plen, "source": src, "val_hash": vh, "program": prog}
                for plen, vh, src, prog in variants
                if plen <= best_len + 10
            ][:10]
            lineage_counts.append(len(kept))
            fbank.write(
                json.dumps(
                    {"id": pid, "best_len": best_len, "lineages": kept},
                    separators=(",", ":"),
                )
                + "\n"
            )

    print("\n=== Top 1000-puzzle Sources ===")
    for s, vc, ts in sorted(source_stats, key=lambda x: (-x[1], x[2]))[:20]:
        if vc == 1000:
            print(f"  {ts:7d}  wins={strict_wins[s]:3d}  ties={tie_counts[s]:3d}  {s}")

    print(f"\n=== Our 4 Kaggle Shards Harvest Summary ===")
    print(f"Valid entries: wins_jsonl={shard_wins_cnt}, variants_jsonl={shard_vars_cnt}")
    print(f"Shards vs Model24: {len(shard_vs_m24)} puzzles, saved={sum(o-n for _,o,n,_ in shard_vs_m24)}")
    for pid, o, n, src in shard_vs_m24[:30]:
        print(f"  {pid}: {o} -> {n} (-{o-n}) [{src}]")
    print(f"Shards strictly beating ALL public frontier (<=128,032): {len(shard_vs_ext)} puzzles, saved={sum(o-n for _,o,n,_ in shard_vs_ext)}")
    for pid, o, n, src in shard_vs_ext[:30]:
        print(f"  {pid}: {o} -> {n} (-{o-n}) [{src}]")

    print(f"\nImproved vs model24 ({len(improved_vs_m24)} puzzles, saved={sum(o-n for _,o,n,_ in improved_vs_m24)}):")
    print(f"FINAL MERGED TOTAL SCORE: {best_total} (across {len(puzzles)} puzzles)")
    print(f"Best single external total: {sum(ext_best.values())} | Combined delta vs external best-of-all: {best_total - sum(ext_best.values()):+d}")
    print(
        f"Lineage bank stats: avg={sum(lineage_counts)/len(lineage_counts):.2f}, "
        f"min={min(lineage_counts)}, max={max(lineage_counts)}, "
        f"puzzles_with_>=2_lineages={sum(1 for c in lineage_counts if c >= 2)}"
    )

    ok_sub, msg_sub, tot_sub = validate_submission("Data/competition/puzzles.csv", str(out_sub))
    print(f"validate_submission: ok={ok_sub}, msg={msg_sub}, total={tot_sub}")
    if not ok_sub:
        raise RuntimeError(f"Submission validation failed: {msg_sub}")


if __name__ == "__main__":
    main()
