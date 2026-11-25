import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

csv.field_size_limit(10**9)

SKIP_NAMES = {
    "puzzles.csv",
    "practice_puzzles.csv",
    "sample_submission.csv",
    "sources.csv",
    "families.csv",
    "summary_by_family.csv",
    "search_stats.csv",
}


def validate_and_hash(starts, targets, value_limit, num_registers, cell_str):
    if not isinstance(cell_str, str):
        return False, None, None
    if len(cell_str.encode("utf-8")) > 131072:
        return False, None, None
    try:
        program = json.loads(cell_str)
    except Exception:
        return False, None, None
    if not isinstance(program, list) or len(program) > 4096:
        return False, None, None
    regs = [None] * num_registers
    for i, v in enumerate(starts):
        regs[i] = int(v)
    seen = set(int(v) for v in starts)
    computed = set()
    target_set = set(int(t) for t in targets)
    for instr in program:
        if not (isinstance(instr, list) and len(instr) == 4):
            return False, None, None
        op, s1, s2, dst = instr
        if not (
            isinstance(s1, int)
            and isinstance(s2, int)
            and isinstance(dst, int)
            and 0 <= s1 < num_registers
            and 0 <= s2 < num_registers
            and 0 <= dst < num_registers
        ):
            return False, None, None
        a, b = regs[s1], regs[s2]
        if a is None or b is None:
            return False, None, None
        if op == "+":
            res = a + b
        elif op == "-":
            res = a - b
        elif op == "*":
            res = a * b
        elif op == "/":
            if b == 0 or a % b != 0:
                return False, None, None
            res = a // b
        else:
            return False, None, None
        if not (1 <= res <= value_limit):
            return False, None, None
        regs[dst] = res
        seen.add(res)
        computed.add(res)
    if not target_set.issubset(seen):
        return False, None, None
    val_str = ",".join(str(x) for x in sorted(computed))
    val_hash = hashlib.sha1(val_str.encode("utf-8")).hexdigest()[:16]
    return True, program, val_hash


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
    ext_root = Path("Data/external")
    if ext_root.exists():
        for path in sorted(ext_root.rglob("*.csv")):
            if path.name in SKIP_NAMES:
                continue
            candidates_files.append(path)
    for extra in [Path("Model/model10/submission.csv"), Path("Other/best_warm.csv")]:
        if extra.exists():
            candidates_files.append(extra)

    # Collect per-puzzle valid programs across sources
    # per_puz[pid][val_hash] = (length, source, program)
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
                    src_label = str(fpath.relative_to(".")) if fpath.is_relative_to(".") else str(fpath)
                    cur = per_puz[pid].get(val_hash)
                    if cur is None or plen < cur[0]:
                        per_puz[pid][val_hash] = (plen, src_label, prog)
                if valid_cnt > 0:
                    source_stats.append((str(fpath), valid_cnt, total_steps))
                    print(f"Loaded {fpath}: valid={valid_cnt}/1000, sum={total_steps}")
        except Exception as e:
            print(f"Skipped {fpath}: {e}")

    # Build submission & lineage bank
    out_sub = Path("Model/model19/submission.csv")
    out_bank = Path("Other/lineage_bank.jsonl")
    out_sub.parent.mkdir(parents=True, exist_ok=True)

    best_total = 0
    strict_wins = defaultdict(int)
    tie_counts = defaultdict(int)
    lineage_counts = []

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

            if len(variants) == 1 or variants[1][0] > best_len:
                strict_wins[best_src] += 1
            else:
                tie_counts[best_src] += 1

            kept = [
                {"len": plen, "source": src, "val_hash": vh, "program": prog}
                for plen, vh, src, prog in variants
                if plen <= best_len + 10
            ][:8]
            lineage_counts.append(len(kept))
            fbank.write(
                json.dumps(
                    {"id": pid, "best_len": best_len, "lineages": kept},
                    separators=(",", ":"),
                )
                + "\n"
            )

    print("\n=== Complete 1000-puzzle Sources ===")
    for s, vc, ts in sorted(source_stats, key=lambda x: (-x[1], x[2])):
        if vc == 1000:
            print(f"  {ts:7d}  wins={strict_wins[s]:3d}  ties={tie_counts[s]:3d}  {s}")

    print("\n=== Partial Sources with Strict Wins ===")
    for s, vc, ts in sorted(source_stats, key=lambda x: (-strict_wins[x[0]], x[2])):
        if vc < 1000 and strict_wins[s] > 0:
            print(f"  valid={vc:4d} sum={ts:7d} wins={strict_wins[s]:3d}  {s}")

    print(f"\nFINAL MERGED TOTAL SCORE: {best_total} (across {len(puzzles)} puzzles)")
    print(
        f"Lineage bank stats: avg={sum(lineage_counts)/len(lineage_counts):.2f}, "
        f"min={min(lineage_counts)}, max={max(lineage_counts)}, "
        f"puzzles_with_>=2_lineages={sum(1 for c in lineage_counts if c >= 2)}"
    )


if __name__ == "__main__":
    main()
