import collections
import glob
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "Other")
from validator import validate_program


def mids(starts, targets_set, prog, regs_n):
    regs = [None] * regs_n
    for i, v in enumerate(starts):
        regs[i] = int(v)
    out = set()
    for op, i, j, d in prog:
        a, b = regs[i], regs[j]
        v = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        regs[d] = v
        if v not in targets_set:
            out.add(v)
    return out


def main():
    puz_df = pd.read_csv("Data/competition/puzzles.csv").set_index("id")
    m34_df = pd.read_csv("Model/model34/submission.csv").set_index("id")
    m35_df = pd.read_csv("Model/model35/submission.csv").set_index("id")
    fams = json.loads(Path("Data/external/rosswade/families.json").read_text())

    best_map = {pid: json.loads(m35_df.loc[pid, "program"]) for pid in puz_df.index}
    m34_map = {pid: json.loads(m34_df.loc[pid, "program"]) for pid in puz_df.index}

    # 1. Fresh-changed puzzles: newly improved in m35 first, then m34_fresh_ids
    m35_changed = []
    for pid in puz_df.index:
        b34, b35 = len(m34_map[pid]), len(best_map[pid])
        if b35 < b34 or best_map[pid] != m34_map[pid]:
            m35_changed.append((b35 - b34, b35, pid))
    m35_changed.sort()
    fresh_ids = [x[2] for x in m35_changed]
    seen_f = set(fresh_ids)
    if Path("Other/m34_fresh_ids.json").exists():
        for pid in json.loads(Path("Other/m34_fresh_ids.json").read_text())["ids"]:
            if pid not in seen_f:
                seen_f.add(pid)
                fresh_ids.append(pid)
    Path("Other/m35_fresh_ids.json").write_text(
        json.dumps({"m35_changed_count": len(m35_changed), "count": len(fresh_ids), "ids": fresh_ids}, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote Other/m35_fresh_ids.json: {len(m35_changed)} m35-changed + {len(fresh_ids)-len(m35_changed)} earlier = {len(fresh_ids)} total")

    # 2. Refresh <70%-overlap diverse lineages against Model 34
    puz_meta = {}
    cand = collections.defaultdict(dict)
    for pid, row in puz_df.iterrows():
        starts = json.loads(row["starting_values"])
        targets = json.loads(row["targets"])
        puz_meta[pid] = {
            "starts": starts,
            "targets": targets,
            "tset": set(int(t) for t in targets),
            "limit": int(row["value_limit"]),
            "regs": int(row["registers"]),
            "fam": fams.get(pid, "unknown"),
            "best": len(best_map[pid]),
            "max_len": len(best_map[pid]) + max(8, int(0.08 * len(best_map[pid]))),
        }

    def offer(pid, prog, src):
        if pid not in puz_meta or not isinstance(prog, list):
            return
        if len(prog) > puz_meta[pid]["max_len"]:
            return
        key = json.dumps(prog, separators=(",", ":"))
        cand[pid].setdefault(key, (len(prog), prog, src))

    if Path("Other/lineage_bank.jsonl").exists():
        for ln in open("Other/lineage_bank.jsonl", "r", encoding="utf-8"):
            if not ln.strip():
                continue
            obj = json.loads(ln)
            for lin in obj.get("lineages", []):
                offer(obj["id"], lin["program"], lin.get("source", "lineage_bank"))

    csv_paths = sorted(glob.glob("Data/external/kernels_p17/**/*.csv", recursive=True))
    for mdir in ["Model/model30", "Model/model31", "Model/model32", "Model/model33", "Model/model34", "Model/model35"]:
        sp = Path(mdir) / "submission.csv"
        if sp.exists():
            csv_paths.append(str(sp))

    for cp in csv_paths:
        try:
            df = pd.read_csv(cp)
            if "id" not in df.columns or "program" not in df.columns:
                continue
            src = Path(cp).parent.name + "/" + Path(cp).name
            for row in df.itertuples():
                if row.id in puz_meta:
                    offer(row.id, json.loads(row.program), src)
        except Exception:
            continue

    tot_lin = 0
    cov = 0
    by_fam = collections.Counter()
    with open("Other/lineages_m35_diverse.jsonl", "w", encoding="utf-8") as fout:
        for pid in sorted(puz_df.index):
            pm = puz_meta[pid]
            base_m = mids(pm["starts"], pm["tset"], best_map[pid], pm["regs"])
            reps = [base_m]
            selected = []
            for L, prog, src in sorted(cand[pid].values(), key=lambda x: (x[0], x[2])):
                ok, _ = validate_program(pm["starts"], pm["targets"], pm["limit"], pm["regs"], prog)
                if not ok:
                    continue
                m = mids(pm["starts"], pm["tset"], prog, pm["regs"])
                if not m:
                    continue
                if all(len(m & r) / max(1, min(len(m), len(r))) < 0.70 for r in reps):
                    ov_base = len(m & base_m) / max(1, min(len(m), len(base_m)))
                    reps.append(m)
                    selected.append({"len": L, "ov": round(ov_base, 3), "src": src, "program": prog})
                    tot_lin += 1
                    by_fam[pm["fam"]] += 1
                    if len(selected) >= 8:
                        break
            if selected:
                cov += 1
            fout.write(json.dumps({"id": pid, "best": pm["best"], "lineages": selected}, separators=(",", ":")) + "\n")

    print(f"Wrote Other/lineages_m35_diverse.jsonl: {tot_lin} diverse lineages (<70% overlap), {cov}/1000 covered")
    print(f"Per-family: {dict(sorted(by_fam.items()))}")


if __name__ == "__main__":
    main()
