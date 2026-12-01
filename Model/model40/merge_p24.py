import collections
import csv
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "Other")
from validator import validate_program, validate_submission

csv.field_size_limit(10**9)
OPF = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b, "/": lambda a, b: a // b}


def compute_val_hash(starts, num_registers, program):
    regs = [None] * num_registers
    for i, v in enumerate(starts):
        regs[i] = int(v)
    computed = set()
    for op, s1, s2, dst in program:
        res = OPF[op](regs[s1], regs[s2])
        regs[dst] = res
        computed.add(res)
    return hashlib.sha1(",".join(str(x) for x in sorted(computed)).encode("utf-8")).hexdigest()[:16]


def src_bucket(src: str) -> str:
    for g in ("a", "b", "c", "d"):
        if f"kaggle_runs/m39_shards/{g}-shard-" in src:
            return f"kaggle_m39_{g}"
    if "kernels_p23" in src:
        return "public_p23"
    if "kernels_p22" in src or "kernels_p21" in src:
        return "public_p21_22"
    if "colab_m39_m" in src:
        return "colab_wave_m"
    if "colab_m39_n" in src:
        return "colab_wave_n"
    if "local_m39" in src:
        return "local_m39"
    if "model39" in src:
        return "model39"
    return "lineage_bank"


def main():
    puz_df = pd.read_csv("Data/competition/puzzles.csv")
    puz_map = {}
    puz_order = []
    for row in puz_df.itertuples():
        puz_order.append(row.id)
        puz_map[row.id] = {
            "id": row.id,
            "starts": json.loads(row.starting_values),
            "targets": json.loads(row.targets),
            "limit": int(row.value_limit),
            "regs": int(row.registers),
        }

    fams = json.loads(Path("Data/external/rosswade/families.json").read_text())
    base_df = pd.read_csv("Model/model39/submission.csv").set_index("id")
    base_lens = {pid: len(json.loads(base_df.loc[pid, "program"])) for pid in puz_order}

    per_puz = {pid: {} for pid in puz_order}

    def add_cand(pid, prog_obj, src):
        p = puz_map.get(pid)
        if p is None or prog_obj is None:
            return False, None
        if isinstance(prog_obj, str):
            if len(prog_obj.encode("utf-8")) > 131072:
                return False, None
            try:
                prog = json.loads(prog_obj)
            except Exception:
                return False, None
        else:
            prog = prog_obj
            if len(json.dumps(prog, separators=(",", ":")).encode("utf-8")) > 131072:
                return False, None
        ok, _ = validate_program(p["starts"], p["targets"], p["limit"], p["regs"], prog)
        if not ok:
            return False, None
        vh = compute_val_hash(p["starts"], p["regs"], prog)
        plen = len(prog)
        b = src_bucket(src)
        cur = per_puz[pid].get(vh)
        if cur is None or plen < cur[0] or (plen == cur[0] and b not in ("public_p23", "public_p21_22") and src_bucket(cur[1]) in ("public_p23", "public_p21_22")):
            per_puz[pid][vh] = (plen, src, prog)
        return True, plen

    csv_files = [Path("Model/model39/submission.csv")]
    for kd in ("kernels_p23",):
        if Path("Data/external", kd).exists():
            csv_files += sorted(Path("Data/external", kd).rglob("*.csv"))
    if Path("Other/kaggle_runs/m39_shards").exists():
        csv_files += sorted(Path("Other/kaggle_runs/m39_shards").rglob("*.csv"))

    for csv_path in csv_files:
        if not csv_path.exists():
            continue
        with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as f:
            rd = csv.reader(f)
            hdr = next(rd, None)
            if not hdr or "id" not in hdr or "program" not in hdr:
                continue
            ii, pi = hdr.index("id"), hdr.index("program")
            cnt = 0
            for row in rd:
                if len(row) > max(ii, pi):
                    ok, _ = add_cand(row[ii], row[pi], str(csv_path))
                    if ok:
                        cnt += 1
            print(f"Loaded {cnt:4d} valid programs from {csv_path}", flush=True)

    if Path("Other/lineage_bank.jsonl").exists():
        for ln in open("Other/lineage_bank.jsonl", "r", encoding="utf-8"):
            if ln.strip():
                obj = json.loads(ln)
                for lin in obj["lineages"]:
                    add_cand(obj["id"], lin["program"], lin.get("source", "lineage_bank"))

    for log_path, prefixes in [
        (Path("/tmp/colab_m39_m.log"), ("M38_WIN:", "M38_VAR:")),
        (Path("/tmp/colab_m39_n.log"), ("M38_WIN:", "M38_VAR:")),
    ]:
        if not log_path.exists():
            continue
        cnt = 0
        for ln in open(log_path, "r", encoding="utf-8", errors="replace"):
            for pref in prefixes:
                if ln.startswith(pref):
                    try:
                        rec = json.loads(ln[len(pref):])
                        ok, _ = add_cand(rec["id"], rec["program"], str(log_path))
                        if ok:
                            cnt += 1
                    except Exception:
                        pass
                    break
        print(f"Loaded {cnt:4d} valid programs from {log_path}", flush=True)

    jsonl_files = [Path("Other/local_m39_wins.jsonl")]
    if Path("Other/kaggle_runs/m39_shards").exists():
        jsonl_files += sorted(Path("Other/kaggle_runs/m39_shards").rglob("*.jsonl"))
    for jpath in jsonl_files:
        if not jpath.exists():
            continue
        cnt = 0
        for ln in open(jpath, "r", encoding="utf-8", errors="replace"):
            if ln.strip():
                try:
                    rec = json.loads(ln)
                    ok, _ = add_cand(rec["id"], rec["program"], str(jpath))
                    if ok:
                        cnt += 1
                except Exception:
                    pass
        print(f"Loaded {cnt:4d} valid programs from {jpath}", flush=True)

    out_sub = Path("Model/model40/submission.csv")
    out_bank = Path("Other/lineage_bank.jsonl")
    out_sub.parent.mkdir(parents=True, exist_ok=True)

    wins_vs_base = []
    lcnt = []
    src_win_counts = collections.Counter()
    src_win_steps = collections.Counter()

    with open(out_sub, "w", encoding="utf-8", newline="") as fsub, open(out_bank, "w", encoding="utf-8") as fbank:
        wr = csv.writer(fsub)
        wr.writerow(["id", "program"])
        for pid in puz_order:
            variants = sorted(
                ((plen, vh, src, prog) for vh, (plen, src, prog) in per_puz[pid].items()),
                key=lambda x: (x[0], 0 if src_bucket(x[2]) not in ("public_p23", "public_p21_22") else 1, x[1]),
            )
            bl, _, src, bprog = variants[0]
            wr.writerow([pid, json.dumps(bprog, separators=(",", ":"))])

            if bl < base_lens[pid]:
                wins_vs_base.append((pid, base_lens[pid], bl, src, fams.get(pid, "?")))
                b = src_bucket(src)
                src_win_counts[b] += 1
                src_win_steps[b] += base_lens[pid] - bl

            kept = [{"len": plen, "source": s, "val_hash": vh, "program": prog} for plen, vh, s, prog in variants if plen <= bl + 8][:8]
            lcnt.append(len(kept))
            fbank.write(json.dumps({"id": pid, "best_len": bl, "lineages": kept}, separators=(",", ":")) + "\n")

    ok, msg, vtot = validate_submission("Data/competition/puzzles.csv", str(out_sub))
    base_tot = sum(base_lens.values())

    print(f"\n=== MERGED Model/model40/submission.csv ===", flush=True)
    print(f"ok={ok}, msg={msg}, total={vtot}", flush=True)
    print(f"vs Model 39 ({base_tot}): {vtot - base_tot:+d} across {len(wins_vs_base)} puzzles", flush=True)
    print("Attribution of wins vs Model 39:", flush=True)
    for b, cnt in src_win_counts.most_common():
        print(f"  {b:20s}: {cnt:3d} puzzles, -{src_win_steps[b]} ops", flush=True)
    for pid, oldl, bl, src, fam in sorted(wins_vs_base, key=lambda x: -(x[1] - x[2]))[:40]:
        print(f"  {pid} ({fam:14s}): m39={oldl} -> m40={bl} (-{oldl-bl}) [{src}]", flush=True)
    print(f"\nLineage bank: avg={sum(lcnt)/len(lcnt):.2f}, >=2: {sum(c>=2 for c in lcnt)}/1000", flush=True)
    if not ok:
        raise RuntimeError(f"Validation failed: {msg}")


if __name__ == "__main__":
    main()
