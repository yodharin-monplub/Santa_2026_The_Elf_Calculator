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


def validate_and_hash(starts, targets, value_limit, num_registers, cell_str):
    if not isinstance(cell_str, str) or len(cell_str.encode("utf-8")) > 131072:
        return False, None, None
    try:
        program = json.loads(cell_str)
    except Exception:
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

    candidates_files = []
    m20_path = Path("Model/model20/submission.csv")
    if m20_path.exists():
        candidates_files.append(m20_path)
    ext_root = Path("Data/external")
    if ext_root.exists():
        for path in sorted(ext_root.rglob("*.csv")):
            if path.name in SKIP_NAMES:
                continue
            candidates_files.append(path)

    m20_lens = {}
    if m20_path.exists():
        m20_df = pd.read_csv(m20_path).set_index("id")
        for pid in m20_df.index:
            m20_lens[pid] = len(json.loads(m20_df.loc[pid, "program"]))

    per_puz = {p["id"]: {} for p in puzzles}
    source_stats = []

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
                    cur = per_puz[pid].get(val_hash)
                    if cur is None or plen < cur[0]:
                        per_puz[pid][val_hash] = (plen, src_label, prog)
                if valid_cnt > 0:
                    source_stats.append((src_label, valid_cnt, total_steps))
                    print(f"Loaded {src_label}: valid={valid_cnt}/1000, sum={total_steps}")
        except Exception as e:
            print(f"Skipped {fpath}: {e}")

    out_sub = Path("Model/model24/submission.csv")
    out_bank = Path("Other/lineage_bank.jsonl")
    out_sub.parent.mkdir(parents=True, exist_ok=True)

    best_total = 0
    strict_wins = defaultdict(int)
    tie_counts = defaultdict(int)
    lineage_counts = []
    improved_vs_m20 = []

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

            if pid in m20_lens and best_len < m20_lens[pid]:
                improved_vs_m20.append((pid, m20_lens[pid], best_len, best_src))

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

    print(f"\nImproved vs model20 ({len(improved_vs_m20)} puzzles, saved={sum(o-n for _,o,n,_ in improved_vs_m20)}):")
    for pid, old_l, new_l, src in improved_vs_m20:
        print(f"  {pid}: {old_l} -> {new_l} (-{old_l - new_l}) [{src}]")

    print(f"\nFINAL MERGED TOTAL SCORE: {best_total} (across {len(puzzles)} puzzles)")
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
