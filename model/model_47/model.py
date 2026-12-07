import collections
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "other")
from validator import validate_program, validate_submission

csv.field_size_limit(10**9)
OPF = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: a // b,
}

M37_TOTAL = 127287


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


def compute_peak_live(starts, num_registers, program):
    """Max per-step register occupancy (live values across step + newly written register)."""
    if not program:
        return len(starts)
    writer = list(range(-len(starts), 0)) + [None] * (num_registers - len(starts))
    last = {}
    n = len(program)
    for t, (op, i, j, d) in enumerate(program):
        for r in (i, j):
            last[writer[r]] = t
        writer[d] = t
    delta = np.zeros(n + 2, dtype=int)
    for w, l in last.items():
        dfn = w if w >= 0 else -1
        if l > dfn + 1:
            delta[dfn + 1] += 1
            delta[l] -= 1
    occ = np.cumsum(delta)[:n] + 1
    return int(occ.max())


def src_bucket(src: str) -> str:
    if "kaggle_runs/m47_shards" in src:
        return "kaggle_m47_gpu_bank"
    if "kaggle_runs/m46_shards" in src:
        return "kaggle_m46_gpu_bank"
    if "kernels_p30" in src:
        return "public_p30"
    if "model46" in src:
        return "model46"
    return "lineage_bank"


def main():
    puz_df = pd.read_csv("data/competition/puzzles.csv")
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

    fams = json.loads(Path("data/external/rosswade/families.json").read_text(encoding="utf-8"))
    base_df = pd.read_csv("model/model_46/submission.csv").set_index("id")
    base_lens = {pid: len(json.loads(base_df.loc[pid, "program"])) for pid in puz_order}

    per_puz = {pid: {} for pid in puz_order}
    pub_best = {}

    def add_cand(pid, prog_obj, src, is_pub_p30=False):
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
        compact_bytes = len(json.dumps(prog, separators=(",", ":")).encode("utf-8"))
        if compact_bytes > 131072:
            return False, None
        ok, _ = validate_program(p["starts"], p["targets"], p["limit"], p["regs"], prog)
        if not ok:
            return False, None
        vh = compute_val_hash(p["starts"], p["regs"], prog)
        plen = len(prog)
        b = src_bucket(src)
        cur = per_puz[pid].get(vh)
        if cur is None or plen < cur[0] or (plen == cur[0] and b != "public_p30" and src_bucket(cur[1]) == "public_p30"):
            per_puz[pid][vh] = (plen, src, prog)
        if is_pub_p30:
            if pid not in pub_best or plen < pub_best[pid][0]:
                pub_best[pid] = (plen, src)
        return True, plen

    # 1. Model 46 baseline
    m46_path = Path("model/model_46/submission.csv")
    with open(m46_path, "r", encoding="utf-8", errors="replace", newline="") as f:
        rd = csv.reader(f)
        hdr = next(rd, None)
        ii, pi = hdr.index("id"), hdr.index("program")
        cnt = 0
        for row in rd:
            if len(row) > max(ii, pi):
                ok, _ = add_cand(row[ii], row[pi], str(m46_path), is_pub_p30=False)
                if ok:
                    cnt += 1
        print(f"Loaded {cnt:4d} valid programs from {m46_path}", flush=True)

    # 2. Public kernels_p30 CSVs
    p30_dir = Path("data/external/kernels_p30")
    if p30_dir.exists():
        for csv_path in sorted(p30_dir.rglob("*.csv")):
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
                        ok, _ = add_cand(row[ii], row[pi], str(csv_path), is_pub_p30=True)
                        if ok:
                            cnt += 1
                print(f"Loaded {cnt:4d} valid programs from {csv_path}", flush=True)

    # 3. Existing lineage bank
    bank_path = Path("other/lineage_bank.jsonl")
    if bank_path.exists():
        bcnt = 0
        with open(bank_path, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    obj = json.loads(ln)
                    for lin in obj.get("lineages", []):
                        ok, _ = add_cand(obj["id"], lin["program"], lin.get("source", "lineage_bank"), is_pub_p30=False)
                        if ok:
                            bcnt += 1
        print(f"Loaded {bcnt:4d} valid programs from {bank_path}", flush=True)

    # 4. Kaggle M46 & M47 shard JSONLs
    jsonl_files = []
    for shard_dir in (Path("other/kaggle_runs/m46_shards"), Path("other/kaggle_runs/m47_shards")):
        if shard_dir.exists():
            jsonl_files += sorted(shard_dir.rglob("*.jsonl"))
    for jpath in jsonl_files:
        if not jpath.exists():
            continue
        cnt = 0
        with open(jpath, "r", encoding="utf-8", errors="replace") as f:
            for ln in f:
                if ln.strip():
                    try:
                        rec = json.loads(ln)
                        if "program" in rec:
                            ok, _ = add_cand(rec["id"], rec["program"], str(jpath), is_pub_p30=False)
                            if ok:
                                cnt += 1
                        elif "lineages" in rec:
                            for lin in rec["lineages"]:
                                ok, _ = add_cand(rec["id"], lin["program"], str(jpath), is_pub_p30=False)
                                if ok:
                                    cnt += 1
                    except Exception:
                        pass
        print(f"Loaded {cnt:4d} valid programs from {jpath}", flush=True)

    out_sub = Path("model/model_47/submission.csv")
    out_bank = Path("other/lineage_bank.jsonl")
    out_sub.parent.mkdir(parents=True, exist_ok=True)

    wins_vs_base = []
    leads_vs_pub = []
    lcnt = []
    src_win_counts = collections.Counter()
    src_win_steps = collections.Counter()

    best_progs = {}
    max_ops = 0
    max_bytes = 0

    with open(out_sub, "w", encoding="utf-8", newline="") as fsub, open(out_bank, "w", encoding="utf-8") as fbank:
        wr = csv.writer(fsub)
        wr.writerow(["id", "program"])
        for pid in puz_order:
            variants = sorted(
                ((plen, vh, src, prog) for vh, (plen, src, prog) in per_puz[pid].items()),
                key=lambda x: (x[0], 0 if src_bucket(x[2]) != "public_p30" else 1, x[1]),
            )
            bl, _, src, bprog = variants[0]
            best_progs[pid] = (bl, src, bprog)
            cell = json.dumps(bprog, separators=(",", ":"))
            cbytes = len(cell.encode("utf-8"))
            max_ops = max(max_ops, bl)
            max_bytes = max(max_bytes, cbytes)
            wr.writerow([pid, cell])

            if bl < base_lens[pid]:
                wins_vs_base.append((pid, base_lens[pid], bl, src, fams.get(pid, "?")))
                b = src_bucket(src)
                src_win_counts[b] += 1
                src_win_steps[b] += base_lens[pid] - bl

            pub_l = pub_best[pid][0] if pid in pub_best else None
            if pub_l is not None and bl < pub_l:
                leads_vs_pub.append((pid, fams.get(pid, "?"), pub_l, bl, src))

            kept = [
                {"len": plen, "source": s, "val_hash": vh, "program": prog}
                for plen, vh, s, prog in variants
                if plen <= bl + 8
            ][:12]
            lcnt.append(len(kept))
            fbank.write(json.dumps({"id": pid, "best_len": bl, "lineages": kept}, separators=(",", ":")) + "\n")

    ok, msg, vtot = validate_submission("data/competition/puzzles.csv", str(out_sub))
    if not ok:
        raise RuntimeError(f"Validation failed: {msg}")
    if max_ops > 4096 or max_bytes > 131072:
        raise RuntimeError(f"Constraint exceeded: max_ops={max_ops}, max_bytes={max_bytes}")

    base_tot = sum(base_lens.values())
    pub_tot = sum(v[0] for v in pub_best.values())

    print(f"\n=== MERGED model/model_47/submission.csv ===", flush=True)
    print(f"Validation: 1000/1000 valid, 0 errors (ok={ok}, msg={msg}, total={vtot})", flush=True)
    print(f"Max ops: {max_ops} (<= 4096), Max JSON bytes: {max_bytes} (<= 131,072)", flush=True)
    print(f"vs Model 46 ({base_tot}): {vtot - base_tot:+d} across {len(wins_vs_base)} puzzles", flush=True)
    print(f"vs Model 37 ({M37_TOTAL}): {vtot - M37_TOTAL:+d}", flush=True)
    print(f"vs Public p30 frontier ({pub_tot}): {vtot - pub_tot:+d} across {len(leads_vs_pub)} puzzles", flush=True)

    print("\nAttribution of wins vs Model 46:", flush=True)
    for b, cnt in src_win_counts.most_common():
        print(f"  {b:20s}: {cnt:3d} puzzles, -{src_win_steps[b]} ops", flush=True)
    for pid, oldl, bl, src, fam in sorted(wins_vs_base, key=lambda x: (-(x[1] - x[2]), x[0])):
        print(f"  {pid} ({fam:14s}): m46={oldl} -> m47={bl} (-{oldl - bl}) [{src}]", flush=True)

    print(f"\nPuzzles where Model 47 strictly leads 125,105 public frontier ({len(leads_vs_pub)} puzzles, {vtot - pub_tot:+d} ops):", flush=True)
    for pid, fam, pub_l, bl, src in sorted(leads_vs_pub, key=lambda x: (-(x[2] - x[3]), x[0])):
        print(f"  {pid} ({fam:14s}): pub={pub_l} -> m47={bl} ({bl - pub_l:+d}) [{src}]", flush=True)

    # Per-family breakdown & peak_live register distribution
    fam_stats = collections.defaultdict(lambda: {
        "count": 0, "ops": 0, "m46_ops": 0, "imp_p": 0, "tgts": 0,
        "ge47": 0, "eq48": 0, "peaks": collections.Counter()
    })
    for pid in puz_order:
        fam = fams.get(pid, "unknown")
        p = puz_map[pid]
        bl, _, bprog = best_progs[pid]
        pk = compute_peak_live(p["starts"], p["regs"], bprog)
        st = fam_stats[fam]
        st["count"] += 1
        st["ops"] += bl
        st["m46_ops"] += base_lens[pid]
        if bl < base_lens[pid]:
            st["imp_p"] += 1
        st["tgts"] += len(p["targets"])
        if pk >= 47:
            st["ge47"] += 1
        if pk == 48:
            st["eq48"] += 1
        st["peaks"][pk] += 1

    print("\nPer-family CV/OOF breakdown (delta vs M46) + peak_live distribution:", flush=True)
    tot_ge47 = 0
    tot_eq48 = 0
    for fam in ("independent", "mixed", "multiplicative", "shared", "small"):
        st = fam_stats[fam]
        delta = st["ops"] - st["m46_ops"]
        opt = st["ops"] / st["tgts"]
        tot_ge47 += st["ge47"]
        tot_eq48 += st["eq48"]
        print(
            f"  {fam:14s}: {st['ops']:6d} ({delta:+d}, {st['imp_p']:3d}p, {opt:.4f} ops/tgt) | "
            f"n={st['count']:3d}, peak_live>=47: {st['ge47']:3d}, peak_live==48: {st['eq48']:3d}",
            flush=True,
        )
    print(f"  TOTAL peak_live>=47: {tot_ge47}/1000, peak_live==48: {tot_eq48}/1000", flush=True)

    print("\nDetailed peak_live register distribution by family (40..48 and <40):", flush=True)
    for fam in ("independent", "mixed", "multiplicative", "shared", "small"):
        pkc = fam_stats[fam]["peaks"]
        lt40 = sum(v for k, v in pkc.items() if k < 40)
        high = " ".join(f"{r}:{pkc[r]}" for r in range(40, 49) if pkc[r] > 0)
        mean_pk = sum(k * v for k, v in pkc.items()) / fam_stats[fam]["count"]
        max_pk = max(pkc.keys())
        print(f"  {fam:14s}: mean={mean_pk:5.2f}, max={max_pk:2d}, <40:{lt40:3d} | {high}", flush=True)

    print(f"\nLineage bank: avg={sum(lcnt)/len(lcnt):.2f}, >=2: {sum(c>=2 for c in lcnt)}/1000", flush=True)


if __name__ == "__main__":
    main()
