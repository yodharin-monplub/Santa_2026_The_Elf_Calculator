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
    m49_df = pd.read_csv("model/model_49/submission.csv").set_index("id")
    fams = json.loads(Path("data/external/rosswade/families.json").read_text())

    best = {}
    best_src = {}
    for pid in puz_df.index:
        best[pid] = json.loads(m49_df.loc[pid, "program"])
        best_src[pid] = "model_49"

    def offer_prog(pid, pr, src_name):
        if pid not in puz_df.index or not isinstance(pr, list):
            return False
        if len(pr) >= len(best[pid]):
            return False
        js = json.dumps(pr, separators=(",", ":"))
        if len(js.encode("utf-8")) > 131072:
            return False
        r = puz_df.loc[pid]
        ok, _ = validate_program(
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

    # 1. Public Dec 7 125,050 frontier portfolio
    pub_csv = Path("data/external/kernels_p33/goodpjw_125050_submission.csv")
    if pub_csv.exists():
        df = pd.read_csv(pub_csv).set_index("id")
        for pid in puz_df.index:
            if pid in df.index:
                offer_prog(pid, json.loads(df.loc[pid, "program"]), f"public_p33:{pub_csv.stem}")

    # 2. Local + ozertuu_125059 + harvested cloud wins in other/m49_local_wins.jsonl
    wins_p = Path("other/m49_local_wins.jsonl")
    if wins_p.exists():
        for ln in open(wins_p, "r", encoding="utf-8"):
            if not ln.strip():
                continue
            d = json.loads(ln)
            offer_prog(d["id"], d["program"], f"win:{d.get('tag', 'win')}")

    out_dir = Path("model/model_50")
    out_dir.mkdir(parents=True, exist_ok=True)
    sub_path = out_dir / "submission.csv"
    rows = [
        {"id": pid, "program": json.dumps(best[pid], separators=(",", ":"))}
        for pid in puz_df.index
    ]
    pd.DataFrame(rows).to_csv(sub_path, index=False)

    ok, msg, tot = validate_submission("data/competition/puzzles.csv", str(sub_path))
    assert ok and tot is not None, f"Validation failed: {msg}"

    m49_lens = {pid: len(json.loads(m49_df.loc[pid, "program"])) for pid in puz_df.index}
    regressions = sum(1 for pid in puz_df.index if len(best[pid]) > m49_lens[pid])
    assert regressions == 0, f"Unexpected regressions vs Model 49: {regressions}"
    assert tot == 125035, f"Expected 125035, got {tot}"

    deltas = [
        (pid, fams[pid], m49_lens[pid], len(best[pid]), best_src[pid])
        for pid in puz_df.index
        if len(best[pid]) < m49_lens[pid]
    ]
    fam_cur = collections.Counter()
    fam_m49 = collections.Counter()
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
        fam_m49[fam] += m49_lens[pid]
        fam_tgt[fam] += len(json.loads(r["targets"]))
        if len(pr) < m49_lens[pid]:
            fam_changed[fam] += 1
        pk = compute_peak_live(json.loads(r["starting_values"]), int(r["registers"]), pr)
        if pk >= 47:
            peak47[fam] += 1
        if pk == 48:
            peak48[fam] += 1
        max_ops = max(max_ops, len(pr))
        max_bytes = max(max_bytes, len(json.dumps(pr, separators=(",", ":")).encode("utf-8")))

    print(f"Model 50 built: {tot:,} (1000/1000 valid, delta vs M49 = {tot - sum(m49_lens.values())}, changed={len(deltas)})")
    print(f"Max ops={max_ops}, Max JSON bytes={max_bytes}, peak47={sum(peak47.values())}, peak48={sum(peak48.values())}")
    for fam in ("independent", "mixed", "multiplicative", "shared", "small"):
        print(
            f"  {fam:14s}: {fam_cur[fam]:6d} ({fam_cur[fam]-fam_m49[fam]:+4d}, {fam_changed[fam]:2d}p, {fam_cur[fam]/fam_tgt[fam]:.4f} ops/tgt) "
            f"| p47={peak47[fam]:3d}, p48={peak48[fam]:3d}"
        )
    print("\nChanged puzzles:")
    for pid, fam, old_n, new_n, src in deltas:
        print(f"  {pid} ({fam}): {old_n} -> {new_n} ({new_n - old_n:+d}) [{src}]")


if __name__ == "__main__":
    main()
