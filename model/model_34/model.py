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
    if "kaggle_runs/m34_shards" in src:
        return "kaggle_m34_shards"
    if "colab_m34_e" in src:
        return "colab_wave_e"
    if "colab_m34_f" in src:
        return "colab_wave_f"
    if "local_m34" in src:
        return "local_6core_m34"
    if "kernels_p17" in src or "kernels_p16" in src:
        return "public_p17"
    if "model33" in src:
        return "model33"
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
    m33_df = pd.read_csv("Model/model33/submission.csv").set_index("id")
    m33_lens = {pid: len(json.loads(m33_df.loc[pid, "program"])) for pid in puz_order}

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
        if b == "public_p17":
            if pid not in pub_best or plen < pub_best[pid]:
                pub_best[pid] = plen
        cur = per_puz[pid].get(vh)
        if cur is None or plen < cur[0] or (plen == cur[0] and b != "public_p17" and src_bucket(cur[1]) == "public_p17"):
            per_puz[pid][vh] = (plen, src, prog)
        return True, plen

    csv_files = [Path("Model/model33/submission.csv")]
    csv_files += sorted(Path("Data/external/kernels_p16").rglob("*.csv"))
    csv_files += sorted(Path("Data/external/kernels_p17").rglob("*.csv"))
    csv_files += sorted(Path("Other/kaggle_runs/m34_shards").rglob("*.csv"))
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

    for jp in sorted(Path("Other/kaggle_runs/m34_shards").rglob("*.jsonl")):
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

    for jp in ("Other/local_m34_wins.jsonl", "Other/local_m34_variants.jsonl"):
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

    for logp in [Path("/tmp/colab_m34_e.log"), Path("/tmp/colab_m34_f.log")]:
        if logp.exists():
            cnt = 0
            for ln in logp.read_text(encoding="utf-8", errors="replace").splitlines():
                if ln.startswith("M34_WIN:") or ln.startswith("M34_VAR:"):
                    pref = "M34_WIN:" if ln.startswith("M34_WIN:") else "M34_VAR:"
                    try:
                        rec = json.loads(ln[len(pref):])
                        ok, _ = add_cand(rec["id"], rec["program"], f"{logp.stem}_{pref[:-1].lower()}")
                        if ok:
                            cnt += 1
                    except Exception:
                        pass
            print(f"Loaded {cnt:4d} valid programs from {logp}", flush=True)

    out_sub = Path("Model/model34/submission.csv")
    out_bank = Path("Other/lineage_bank.jsonl")
    out_sub.parent.mkdir(parents=True, exist_ok=True)

    wins_vs_m33 = []
    beat_pub = []
    tie_pub = 0
    m34_lens = {}
    lcnt = []
    src_win_counts = collections.Counter()
    src_win_steps = collections.Counter()

    with open(out_sub, "w", encoding="utf-8", newline="") as fsub, open(out_bank, "w", encoding="utf-8") as fbank:
        wr = csv.writer(fsub)
        wr.writerow(["id", "program"])
        for pid in puz_order:
            variants = sorted(
                ((plen, vh, src, prog) for vh, (plen, src, prog) in per_puz[pid].items()),
                key=lambda x: (x[0], 0 if src_bucket(x[2]) != "public_p17" else 1, x[1]),
            )
            bl, _, src, bprog = variants[0]
            m34_lens[pid] = bl
            wr.writerow([pid, json.dumps(bprog, separators=(",", ":"))])

            if bl < m33_lens[pid]:
                wins_vs_m33.append((pid, m33_lens[pid], bl, src, fams.get(pid, "?")))
                b = src_bucket(src)
                src_win_counts[b] += 1
                src_win_steps[b] += m33_lens[pid] - bl
            pb = pub_best.get(pid, 10**9)
            if bl < pb:
                beat_pub.append((pid, pb, bl, src, fams.get(pid, "?")))
            elif bl == pb:
                tie_pub += 1

            kept = [{"len": plen, "source": s, "val_hash": vh, "program": prog} for plen, vh, s, prog in variants if plen <= bl + 8][:8]
            lcnt.append(len(kept))
            fbank.write(json.dumps({"id": pid, "best_len": bl, "lineages": kept}, separators=(",", ":")) + "\n")

    ok, msg, vtot = validate_submission("Data/competition/puzzles.csv", str(out_sub))
    pub_tot = sum(pub_best.get(pid, m33_lens[pid]) for pid in puz_order)
    m33_tot = sum(m33_lens.values())

    print(f"\n=== MERGED Model/model34/submission.csv ===", flush=True)
    print(f"ok={ok}, msg={msg}, total={vtot}", flush=True)
    print(f"vs Model 33 ({m33_tot}): {vtot - m33_tot:+d} across {len(wins_vs_m33)} puzzles", flush=True)
    print(f"vs public_p17 merged ({pub_tot}): {vtot - pub_tot:+d} (strictly beat on {len(beat_pub)} puzzles, tied on {tie_pub})", flush=True)
    print("Attribution of wins vs Model 33:", flush=True)
    for b, cnt in src_win_counts.most_common():
        print(f"  {b:20s}: {cnt:3d} puzzles, -{src_win_steps[b]} ops", flush=True)
    print("\nAll improvements vs Model 33:", flush=True)
    for pid, oldl, bl, src, fam in sorted(wins_vs_m33, key=lambda x: -(x[1] - x[2])):
        print(f"  {pid} ({fam:14s}): m33={oldl} -> m34={bl} (-{oldl-bl}) [{src}]", flush=True)

    print("\n=== Per-Family Breakdown (m33 -> pub_p17 -> m34) ===", flush=True)
    by_f = collections.defaultdict(list)
    for pid in puz_order:
        by_f[fams.get(pid, "unknown")].append(pid)
    for fam in sorted(by_f):
        pids = by_f[fam]
        s33 = sum(m33_lens[p] for p in pids)
        spub = sum(pub_best.get(p, m33_lens[p]) for p in pids)
        s34 = sum(m34_lens[p] for p in pids)
        print(f"  {fam:15s} (n={len(pids):3d}): m33={s33:5d} | pub={spub:5d} ({spub-s33:+5d}) | m34={s34:5d} ({s34-s33:+5d} vs m33, {s34-spub:+4d} vs pub)", flush=True)

    print(f"\nLineage bank: avg={sum(lcnt)/len(lcnt):.2f}, >=2: {sum(c>=2 for c in lcnt)}/1000", flush=True)
    if not ok:
        raise RuntimeError(f"Validation failed: {msg}")


if __name__ == "__main__":
    main()
