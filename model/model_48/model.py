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
MAX_LINEAGES = 20
MAX_EXCESS = 8


def compute_val_hash_and_set(starts, num_registers, program):
    regs = [None] * num_registers
    for i, v in enumerate(starts):
        regs[i] = int(v)
    computed = set()
    for op, s1, s2, dst in program:
        res = OPF[op](regs[s1], regs[s2])
        regs[dst] = res
        computed.add(res)
    vh = hashlib.sha1(",".join(str(x) for x in sorted(computed)).encode("utf-8")).hexdigest()[:16]
    return vh, frozenset(computed)


def jaccard_sim(s1: frozenset, s2: frozenset) -> float:
    if not s1 and not s2:
        return 1.0
    return len(s1 & s2) / len(s1 | s2)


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
    if "m49_gpud2_wave1_wins" in src or "gpu_d2_wave1" in src:
        return "gpu_d2_wave1"
    if "kernels_p31" in src:
        return "public_p31"
    if "datasets_dec6" in src or "georgymamarin_bank" in src:
        return "datasets_dec6"
    if "model_47" in src or "model47" in src:
        return "model_47"
    return "lineage_bank"


BUCKET_TIER = {
    "gpu_d2_wave1": 0,
    "model_47": 1,
    "lineage_bank": 2,
    "public_p31": 3,
    "datasets_dec6": 4,
}


def src_tier(src: str) -> int:
    return BUCKET_TIER[src_bucket(src)]


def select_diverse_lineages(variants, max_k=MAX_LINEAGES, max_excess=MAX_EXCESS):
    """Select up to max_k lineages within <= bl + max_excess, lowest-length first then lowest-Jaccard."""
    bl = variants[0][0]
    eligible = [v for v in variants if v[0] <= bl + max_excess]
    if len(eligible) <= max_k:
        return eligible

    selected = [eligible[0]]
    pool = eligible[1:]
    # Track max Jaccard similarity of each pool item to currently selected set
    max_j = [jaccard_sim(v[4], selected[0][4]) for v in pool]

    while len(selected) < max_k and pool:
        best_idx = 0
        best_key = (pool[0][0], round(max_j[0], 12), src_tier(pool[0][2]), pool[0][1])
        for idx in range(1, len(pool)):
            cand = pool[idx]
            key = (cand[0], round(max_j[idx], 12), src_tier(cand[2]), cand[1])
            if key < best_key:
                best_key = key
                best_idx = idx
        chosen = pool.pop(best_idx)
        max_j.pop(best_idx)
        selected.append(chosen)
        chosen_vset = chosen[4]
        for idx, cand in enumerate(pool):
            j = jaccard_sim(cand[4], chosen_vset)
            if j > max_j[idx]:
                max_j[idx] = j
    return selected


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
    base_df = pd.read_csv("model/model_47/submission.csv").set_index("id")
    base_lens = {pid: len(json.loads(base_df.loc[pid, "program"])) for pid in puz_order}

    per_puz = {pid: {} for pid in puz_order}
    pub_best = {}

    def add_cand(pid, prog_obj, src, is_pub_p31=False):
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
        vh, vset = compute_val_hash_and_set(p["starts"], p["regs"], prog)
        plen = len(prog)
        tier = src_tier(src)
        cur = per_puz[pid].get(vh)
        if cur is None or plen < cur[0] or (plen == cur[0] and tier < src_tier(cur[1])):
            per_puz[pid][vh] = (plen, src, prog, vset)
        if is_pub_p31:
            if pid not in pub_best or plen < pub_best[pid][0]:
                pub_best[pid] = (plen, src)
        return True, plen

    def load_csv(csv_path: Path, is_pub_p31: bool = False):
        if not csv_path.exists():
            return
        with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as f:
            rd = csv.reader(f)
            hdr = next(rd, None)
            if not hdr or "id" not in hdr or "program" not in hdr:
                return
            ii, pi = hdr.index("id"), hdr.index("program")
            cnt = 0
            for row in rd:
                if len(row) > max(ii, pi):
                    ok, _ = add_cand(row[ii], row[pi], str(csv_path), is_pub_p31=is_pub_p31)
                    if ok:
                        cnt += 1
            print(f"Loaded {cnt:4d} valid programs from {csv_path}", flush=True)

    # 1. Model 47 baseline
    load_csv(Path("model/model_47/submission.csv"), is_pub_p31=False)

    # 2. GPU D2 Wave 1 wins
    w1_path = Path("other/m49_gpud2_wave1_wins.jsonl")
    if w1_path.exists():
        wcnt = 0
        with open(w1_path, "r", encoding="utf-8", errors="replace") as f:
            for ln in f:
                if ln.strip():
                    rec = json.loads(ln)
                    rsrc = f"{w1_path}:{rec['source']}" if "source" in rec else str(w1_path)
                    ok, _ = add_cand(rec["id"], rec["program"], rsrc, is_pub_p31=False)
                    if ok:
                        wcnt += 1
        print(f"Loaded {wcnt:4d} valid programs from {w1_path}", flush=True)

    # 3. Public kernels_p31 CSVs
    p31_dir = Path("data/external/kernels_p31")
    if p31_dir.exists():
        for csv_path in sorted(p31_dir.rglob("*.csv")):
            load_csv(csv_path, is_pub_p31=True)

    # 4. Datasets Dec 6 & Georgy Mamarin bank CSVs
    for ext_dir in (Path("data/external/datasets_dec6"), Path("data/external/georgymamarin_bank")):
        if ext_dir.exists():
            for csv_path in sorted(ext_dir.rglob("*.csv")):
                load_csv(csv_path, is_pub_p31=False)

    # 5. Existing lineage bank
    bank_path = Path("other/lineage_bank.jsonl")
    if bank_path.exists():
        bcnt = 0
        with open(bank_path, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    obj = json.loads(ln)
                    for lin in obj.get("lineages", []):
                        ok, _ = add_cand(obj["id"], lin["program"], lin.get("source", "lineage_bank"), is_pub_p31=False)
                        if ok:
                            bcnt += 1
        print(f"Loaded {bcnt:4d} valid programs from {bank_path}", flush=True)

    out_sub = Path("model/model_48/submission.csv")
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
                ((plen, vh, src, prog, vset) for vh, (plen, src, prog, vset) in per_puz[pid].items()),
                key=lambda x: (x[0], src_tier(x[2]), x[1]),
            )
            bl, _, src, bprog, _ = variants[0]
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

            selected = select_diverse_lineages(variants, max_k=MAX_LINEAGES, max_excess=MAX_EXCESS)
            kept = [
                {"len": plen, "source": s, "val_hash": vh, "program": prog}
                for plen, vh, s, prog, _ in selected
            ]
            lcnt.append(len(kept))
            fbank.write(json.dumps({"id": pid, "best_len": bl, "lineages": kept}, separators=(",", ":")) + "\n")

    ok, msg, vtot = validate_submission("data/competition/puzzles.csv", str(out_sub))
    if not ok:
        raise RuntimeError(f"Validation failed: {msg}")
    if max_ops > 4096 or max_bytes > 131072:
        raise RuntimeError(f"Constraint exceeded: max_ops={max_ops}, max_bytes={max_bytes}")

    base_tot = sum(base_lens.values())
    pub_tot = sum(v[0] for v in pub_best.values())

    print(f"\n=== MERGED model/model_48/submission.csv ===", flush=True)
    print(f"Validation: 1000/1000 valid, 0 errors (ok={ok}, msg={msg}, total={vtot})", flush=True)
    print(f"Max ops: {max_ops} (<= 4096), Max JSON bytes: {max_bytes} (<= 131,072)", flush=True)
    print(f"vs Model 47 ({base_tot}): {vtot - base_tot:+d} across {len(wins_vs_base)} puzzles", flush=True)
    print(f"vs Model 37 ({M37_TOTAL}): {vtot - M37_TOTAL:+d}", flush=True)
    print(f"vs Public p31 frontier ({pub_tot}): {vtot - pub_tot:+d} across {len(leads_vs_pub)} puzzles", flush=True)

    print("\nAttribution of wins vs Model 47:", flush=True)
    for b, cnt in src_win_counts.most_common():
        print(f"  {b:20s}: {cnt:3d} puzzles, -{src_win_steps[b]} ops", flush=True)
    for pid, oldl, bl, src, fam in sorted(wins_vs_base, key=lambda x: (-(x[1] - x[2]), x[0])):
        print(f"  {pid} ({fam:14s}): m47={oldl} -> m48={bl} (-{oldl - bl}) [{src}]", flush=True)

    print(f"\nPuzzles where Model 48 strictly leads {pub_tot} public frontier ({len(leads_vs_pub)} puzzles, {vtot - pub_tot:+d} ops):", flush=True)
    for pid, fam, pub_l, bl, src in sorted(leads_vs_pub, key=lambda x: (-(x[2] - x[3]), x[0])):
        print(f"  {pid} ({fam:14s}): pub={pub_l} -> m48={bl} ({bl - pub_l:+d}) [{src}]", flush=True)

    fam_stats = collections.defaultdict(lambda: {
        "count": 0, "ops": 0, "m47_ops": 0, "imp_p": 0, "tgts": 0,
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
        st["m47_ops"] += base_lens[pid]
        if bl < base_lens[pid]:
            st["imp_p"] += 1
        st["tgts"] += len(p["targets"])
        if pk >= 47:
            st["ge47"] += 1
        if pk == 48:
            st["eq48"] += 1
        st["peaks"][pk] += 1

    print("\nPer-family CV/OOF breakdown (delta vs M47) + peak_live distribution:", flush=True)
    tot_ge47 = 0
    tot_eq48 = 0
    for fam in ("independent", "mixed", "multiplicative", "shared", "small"):
        st = fam_stats[fam]
        delta = st["ops"] - st["m47_ops"]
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

    print(f"\nLineage bank: avg={sum(lcnt)/len(lcnt):.2f}, >=2: {sum(c>=2 for c in lcnt)}/1000, ==20: {sum(c==20 for c in lcnt)}/1000", flush=True)


if __name__ == "__main__":
    main()
