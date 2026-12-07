import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "other")
from validator import validate_program, validate_submission

csv.field_size_limit(10**9)

M37_TOTAL = 127287


def compute_peak_live(starts, num_registers, program):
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


def main():
    puz_df = pd.read_csv("data/competition/puzzles.csv").set_index("id")
    m48_df = pd.read_csv("model/model_48/submission.csv").set_index("id")
    fams = json.loads(Path("data/external/rosswade/families.json").read_text())

    best = {}
    best_src = {}
    for pid in puz_df.index:
        best[pid] = json.loads(m48_df.loc[pid, "program"])
        best_src[pid] = "model_48"

    def offer_prog(pid, pr, src_name):
        if pid not in puz_df.index or not isinstance(pr, list):
            return False
        if len(pr) >= len(best[pid]):
            return False
        js = json.dumps(pr, separators=(",", ":"))
        if len(js.encode("utf-8")) > 131072:
            return False
        r = puz_df.loc[pid]
        ok, info = validate_program(
            json.loads(r["starting_values"]),
            json.loads(r["targets"]),
            int(r["value_limit"]),
            int(r["registers"]),
            pr,
        )
        if not ok:
            return False
        best[pid] = pr
        best_src[pid] = src_name
        return True

    # 1. Public Dec 7 125,061 frontier portfolio
    pub_dir = Path("data/external/kernels_p32")
    if pub_dir.exists():
        for csv_p in sorted(pub_dir.glob("*.csv")):
            df = pd.read_csv(csv_p).set_index("id")
            for pid in puz_df.index:
                if pid in df.index:
                    offer_prog(pid, json.loads(df.loc[pid, "program"]), f"public_p32:{csv_p.stem}")

    # 2. Local Stage-2 / v521 wins
    if Path("other/m49_local_wins.jsonl").exists():
        for ln in open("other/m49_local_wins.jsonl", "r", encoding="utf-8"):
            if not ln.strip():
                continue
            d = json.loads(ln)
            offer_prog(d["id"], d["program"], f"local:{d.get('tag', 'win')}")

    # 3. GPU D2 v3 Wave-2 Shard 3 wins (takes tie/better priority over public)
    if Path("other/m49_gpud2_wave2_wins.jsonl").exists():
        for ln in open("other/m49_gpud2_wave2_wins.jsonl", "r", encoding="utf-8"):
            if not ln.strip():
                continue
            d = json.loads(ln)
            offer_prog(d["id"], d["program"], f"gpu_d2_v3_s{d.get('shard', 3)}_g{d.get('gpu', 0)}")

    out_dir = Path("model/model_49")
    out_dir.mkdir(parents=True, exist_ok=True)
    sub_path = out_dir / "submission.csv"
    rows = [
        {"id": pid, "program": json.dumps(best[pid], separators=(",", ":"))}
        for pid in puz_df.index
    ]
    pd.DataFrame(rows).to_csv(sub_path, index=False)

    ok, msg, tot = validate_submission("data/competition/puzzles.csv", str(sub_path))
    assert ok and tot is not None, f"Validation failed: {msg}"

    m48_lens = {pid: len(json.loads(m48_df.loc[pid, "program"])) for pid in puz_df.index}
    regressions = sum(1 for pid in puz_df.index if len(best[pid]) > m48_lens[pid])
    assert regressions == 0, f"Unexpected regressions vs Model 48: {regressions}"

    deltas = [(pid, fams[pid], m48_lens[pid], len(best[pid]), best_src[pid]) for pid in puz_df.index if len(best[pid]) < m48_lens[pid]]
    fam_cur = collections.Counter()
    fam_m48 = collections.Counter()
    fam_tgt = collections.Counter()
    fam_changed = collections.Counter()
    peak47 = collections.Counter()
    peak48 = collections.Counter()
    max_ops = 0
    max_bytes = 0

    for pid in puz_df.index:
        r = puz_df.loc[pid]
        fam = fams[pid]
        pr = best[pid]
        fam_cur[fam] += len(pr)
        fam_m48[fam] += m48_lens[pid]
        fam_tgt[fam] += len(json.loads(r["targets"]))
        if len(pr) < m48_lens[pid]:
            fam_changed[fam] += 1
        pk = compute_peak_live(json.loads(r["starting_values"]), int(r["registers"]), pr)
        if pk >= 47:
            peak47[fam] += 1
        if pk == 48:
            peak48[fam] += 1
        max_ops = max(max_ops, len(pr))
        max_bytes = max(max_bytes, len(json.dumps(pr, separators=(",", ":")).encode("utf-8")))

    print(f"Model 49 built: {tot:,} (1000/1000 valid, delta vs M48 = {tot - sum(m48_lens.values())}, changed={len(deltas)})")
    print(f"Max ops={max_ops}, Max JSON bytes={max_bytes}, peak47={sum(peak47.values())}, peak48={sum(peak48.values())}")
    for fam in ("independent", "mixed", "multiplicative", "shared", "small"):
        print(f"  {fam:14s}: {fam_cur[fam]:6d} ({fam_cur[fam]-fam_m48[fam]:+4d}, {fam_changed[fam]:2d}p, {fam_cur[fam]/fam_tgt[fam]:.4f} ops/tgt) | p47={peak47[fam]:3d}, p48={peak48[fam]:3d}")
    print("\nChanged puzzles:")
    for pid, fam, old_n, new_n, src in deltas:
        print(f"  {pid} ({fam}): {old_n} -> {new_n} ({new_n - old_n:+d}) [{src}]")


if __name__ == "__main__":
    main()
