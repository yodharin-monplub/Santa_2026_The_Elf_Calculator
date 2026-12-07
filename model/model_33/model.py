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
    if "kaggle_runs/m31_shards" in src:
        return "kaggle_m31_shards"
    if "colab_m32_c" in src:
        return "colab_wave_c"
    if "colab_m32_d" in src:
        return "colab_wave_d"
    if "local_m31" in src:
        return "local_6core"
    if "pilot_m33" in src:
        return "pilot_m33"
    if "kernels_p16" in src:
        return "public_p16"
    if "model32" in src:
        return "model32"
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

    m32_df = pd.read_csv("Model/model32/submission.csv").set_index("id")
    m32_lens = {pid: len(json.loads(m32_df.loc[pid, "program"])) for pid in puz_order}

    # per_puz[pid][vh] = (plen, src, prog)
    per_puz = {pid: {} for pid in puz_order}
    # Track best valid len per source bucket and public best len
    best_by_bucket = collections.defaultdict(dict)  # bucket -> pid -> min_len
    pub_best = {}  # pid -> min_len across kernels_p16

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
        if pid not in best_by_bucket[b] or plen < best_by_bucket[b][pid]:
            best_by_bucket[b][pid] = plen
        if b == "public_p16":
            if pid not in pub_best or plen < pub_best[pid]:
                pub_best[pid] = plen
        cur = per_puz[pid].get(vh)
        # Prefer private non-public source name on ties if same len
        if cur is None or plen < cur[0] or (plen == cur[0] and b != "public_p16" and src_bucket(cur[1]) == "public_p16"):
            per_puz[pid][vh] = (plen, src, prog)
        return True, plen

    # 1. Baseline model32 + public kernels_p16 CSVs
    csv_files = [Path("Model/model32/submission.csv")]
    csv_files += sorted(Path("Data/external/kernels_p16").rglob("*.csv"))
    csv_files += sorted(Path("Other/kaggle_runs/m31_shards").rglob("*.csv"))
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

    # 2. Existing lineage bank
    if Path("Other/lineage_bank.jsonl").exists():
        for ln in open("Other/lineage_bank.jsonl", "r", encoding="utf-8"):
            if ln.strip():
                obj = json.loads(ln)
                for lin in obj["lineages"]:
                    add_cand(obj["id"], lin["program"], lin.get("source", "lineage_bank"))

    # 3. Kaggle shard jsonl outputs
    for jp in sorted(Path("Other/kaggle_runs/m31_shards").rglob("*.jsonl")):
        cnt = 0
        for ln in open(jp, "r", encoding="utf-8", errors="replace"):
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                ok, _ = add_cand(rec["id"], rec["program"], str(jp))
                if ok:
                    cnt += 1
            except Exception:
                pass
        print(f"Loaded {cnt:4d} valid programs from {jp}", flush=True)

    # 4. Local & pilot jsonl outputs
    for jp in (
        "Other/local_m31_wins.jsonl",
        "Other/local_m31_variants.jsonl",
        "Other/pilot_m33_v3_wins.jsonl",
        "Other/pilot_m33_wide_wins.jsonl",
    ):
        if Path(jp).exists():
            cnt = 0
            for ln in open(jp, "r", encoding="utf-8"):
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                    ok, _ = add_cand(rec["id"], rec["program"], jp)
                    if ok:
                        cnt += 1
                except Exception:
                    pass
            print(f"Loaded {cnt:4d} valid programs from {jp}", flush=True)

    # 5. Colab Wave C & D logs
    for logp in [Path("/tmp/colab_m32_c.log"), Path("/tmp/colab_m32_d.log")]:
        if logp.exists():
            cnt = 0
            for ln in logp.read_text(encoding="utf-8", errors="replace").splitlines():
                if ln.startswith("M32_WIN:") or ln.startswith("M32_VAR:"):
                    pref = "M32_WIN:" if ln.startswith("M32_WIN:") else "M32_VAR:"
                    try:
                        rec = json.loads(ln[len(pref):])
                        ok, _ = add_cand(rec["id"], rec["program"], f"{logp.stem}_{pref[:-1].lower()}")
                        if ok:
                            cnt += 1
                    except Exception:
                        pass
            print(f"Loaded {cnt:4d} valid programs from {logp}", flush=True)

    out_sub = Path("Model/model33/submission.csv")
    out_bank = Path("Other/lineage_bank.jsonl")
    out_sub.parent.mkdir(parents=True, exist_ok=True)

    wins_vs_m32 = []
    beat_pub = []
    tie_pub = 0
    tot = 0
    m33_lens = {}
    lcnt = []
    src_win_counts = collections.Counter()
    src_win_steps = collections.Counter()

    with open(out_sub, "w", encoding="utf-8", newline="") as fsub, open(out_bank, "w", encoding="utf-8") as fbank:
        wr = csv.writer(fsub)
        wr.writerow(["id", "program"])
        for pid in puz_order:
            variants = sorted(
                ((plen, vh, src, prog) for vh, (plen, src, prog) in per_puz[pid].items()),
                key=lambda x: (x[0], 0 if src_bucket(x[2]) != "public_p16" else 1, x[1]),
            )
            bl, _, src, bprog = variants[0]
            tot += bl
            m33_lens[pid] = bl
            wr.writerow([pid, json.dumps(bprog, separators=(",", ":"))])

            if bl < m32_lens[pid]:
                wins_vs_m32.append((pid, m32_lens[pid], bl, src))
                b = src_bucket(src)
                src_win_counts[b] += 1
                src_win_steps[b] += m32_lens[pid] - bl
            pb = pub_best.get(pid, 10**9)
            if bl < pb:
                beat_pub.append((pid, pb, bl, src, fams.get(pid, "?")))
            elif bl == pb:
                tie_pub += 1

            kept = [{"len": plen, "source": s, "val_hash": vh, "program": prog} for plen, vh, s, prog in variants if plen <= bl + 8][:8]
            lcnt.append(len(kept))
            fbank.write(json.dumps({"id": pid, "best_len": bl, "lineages": kept}, separators=(",", ":")) + "\n")

    ok, msg, vtot = validate_submission("Data/competition/puzzles.csv", str(out_sub))
    pub_tot = sum(pub_best.get(pid, m32_lens[pid]) for pid in puz_order)
    m32_tot = sum(m32_lens.values())

    print(f"\n=== MERGED Model/model33/submission.csv ===", flush=True)
    print(f"ok={ok}, msg={msg}, total={vtot}", flush=True)
    print(f"vs Model 32 ({m32_tot}): {vtot - m32_tot:+d} across {len(wins_vs_m32)} puzzles", flush=True)
    print(f"vs public_p16 merged ({pub_tot}): {vtot - pub_tot:+d} (strictly beat on {len(beat_pub)} puzzles, tied on {tie_pub})", flush=True)
    print("Attribution of wins vs Model 32:", flush=True)
    for b, cnt in src_win_counts.most_common():
        print(f"  {b:20s}: {cnt:3d} puzzles, -{src_win_steps[b]} ops", flush=True)

    print("\nStrictly beating public_p16 merged:", flush=True)
    for pid, pb, bl, src, fam in sorted(beat_pub, key=lambda x: -(x[1] - x[2]))[:40]:
        print(f"  {pid} ({fam:14s}): pub={pb} -> m33={bl} (-{pb-bl}) [{src}]", flush=True)

    # Per-family breakdown: m32 -> pub_p16 -> m33
    print("\n=== Per-Family Breakdown (m32 -> pub_p16 -> m33) ===", flush=True)
    by_f = collections.defaultdict(list)
    for pid in puz_order:
        by_f[fams.get(pid, "unknown")].append(pid)
    for fam in sorted(by_f):
        pids = by_f[fam]
        s32 = sum(m32_lens[p] for p in pids)
        spub = sum(pub_best.get(p, m32_lens[p]) for p in pids)
        s33 = sum(m33_lens[p] for p in pids)
        print(f"  {fam:15s} (n={len(pids):3d}): m32={s32:5d} | pub={spub:5d} ({spub-s32:+5d}) | m33={s33:5d} ({s33-s32:+5d} vs m32, {s33-spub:+4d} vs pub)", flush=True)

    print(f"\nLineage bank: avg={sum(lcnt)/len(lcnt):.2f}, >=2: {sum(c>=2 for c in lcnt)}/1000", flush=True)
    if not ok:
        raise RuntimeError(f"Validation failed: {msg}")


if __name__ == "__main__":
    main()
