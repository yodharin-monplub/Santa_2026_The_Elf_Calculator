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
    if "kernels_p20" in src:
        return "public_p20"
    if "colab_m35_g" in src:
        return "colab_wave_g"
    if "colab_m35_h" in src:
        return "colab_wave_h"
    if "local_m35" in src:
        return "local_m35"
    if "colab_gpu_v3" in src:
        return "colab_gpu_v3"
    if "model35" in src:
        return "model35"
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
    m35_df = pd.read_csv("Model/model35/submission.csv").set_index("id")
    m35_lens = {pid: len(json.loads(m35_df.loc[pid, "program"])) for pid in puz_order}

    per_puz = {pid: {} for pid in puz_order}
    pub_best = {}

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
        if b == "public_p20":
            if pid not in pub_best or plen < pub_best[pid]:
                pub_best[pid] = plen
        cur = per_puz[pid].get(vh)
        if cur is None or plen < cur[0] or (plen == cur[0] and b != "public_p20" and src_bucket(cur[1]) == "public_p20"):
            per_puz[pid][vh] = (plen, src, prog)
        return True, plen

    csv_files = [Path("Model/model35/submission.csv")]
    csv_files += sorted(Path("Data/external/kernels_p20").rglob("*.csv"))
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
        (Path("/tmp/colab_m35_g.log"), ("M35_WIN:", "M35_VAR:")),
        (Path("/tmp/colab_m35_h.log"), ("M35_WIN:", "M35_VAR:")),
        (Path("/tmp/colab_gpu_v3.log"), ("GPU_WIN_JSON:",)),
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

    local_wins = Path("Other/local_m35_wins.jsonl")
    if local_wins.exists():
        cnt = 0
        for ln in open(local_wins, "r", encoding="utf-8", errors="replace"):
            if ln.strip():
                try:
                    rec = json.loads(ln)
                    ok, _ = add_cand(rec["id"], rec["program"], str(local_wins))
                    if ok:
                        cnt += 1
                except Exception:
                    pass
        print(f"Loaded {cnt:4d} valid programs from {local_wins}", flush=True)

    out_sub = Path("Model/model36/submission.csv")
    out_bank = Path("Other/lineage_bank.jsonl")
    out_sub.parent.mkdir(parents=True, exist_ok=True)

    wins_vs_m35 = []
    m36_lens = {}
    lcnt = []
    src_win_counts = collections.Counter()
    src_win_steps = collections.Counter()

    with open(out_sub, "w", encoding="utf-8", newline="") as fsub, open(out_bank, "w", encoding="utf-8") as fbank:
        wr = csv.writer(fsub)
        wr.writerow(["id", "program"])
        for pid in puz_order:
            variants = sorted(
                ((plen, vh, src, prog) for vh, (plen, src, prog) in per_puz[pid].items()),
                key=lambda x: (x[0], 0 if src_bucket(x[2]) != "public_p20" else 1, x[1]),
            )
            bl, _, src, bprog = variants[0]
            m36_lens[pid] = bl
            wr.writerow([pid, json.dumps(bprog, separators=(",", ":"))])

            if bl < m35_lens[pid]:
                wins_vs_m35.append((pid, m35_lens[pid], bl, src, fams.get(pid, "?")))
                b = src_bucket(src)
                src_win_counts[b] += 1
                src_win_steps[b] += m35_lens[pid] - bl

            kept = [{"len": plen, "source": s, "val_hash": vh, "program": prog} for plen, vh, s, prog in variants if plen <= bl + 8][:8]
            lcnt.append(len(kept))
            fbank.write(json.dumps({"id": pid, "best_len": bl, "lineages": kept}, separators=(",", ":")) + "\n")

    ok, msg, vtot = validate_submission("Data/competition/puzzles.csv", str(out_sub))
    m35_tot = sum(m35_lens.values())

    print(f"\n=== MERGED Model/model36/submission.csv ===", flush=True)
    print(f"ok={ok}, msg={msg}, total={vtot}", flush=True)
    print(f"vs Model 35 ({m35_tot}): {vtot - m35_tot:+d} across {len(wins_vs_m35)} puzzles", flush=True)
    print("Attribution of wins vs Model 35:", flush=True)
    for b, cnt in src_win_counts.most_common():
        print(f"  {b:20s}: {cnt:3d} puzzles, -{src_win_steps[b]} ops", flush=True)
    for pid, oldl, bl, src, fam in sorted(wins_vs_m35, key=lambda x: -(x[1] - x[2]))[:40]:
        print(f"  {pid} ({fam:14s}): m35={oldl} -> m36={bl} (-{oldl-bl}) [{src}]", flush=True)
    print(f"\nLineage bank: avg={sum(lcnt)/len(lcnt):.2f}, >=2: {sum(c>=2 for c in lcnt)}/1000", flush=True)
    if not ok:
        raise RuntimeError(f"Validation failed: {msg}")


if __name__ == "__main__":
    main()
