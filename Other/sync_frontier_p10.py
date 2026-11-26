import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "Other")
from env_loader import load_env
from validator import validate_program, validate_submission

csv.field_size_limit(10**9)

KBIN = "/home/agy2/venv/bin/kaggle"
OPF = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b, "/": lambda a, b: a // b}

OUTPUT_KERNELS = [
    "ozertuu/santa-2026-multi-engine-frontier-lb-128-025",
    "rosswade/santa-2026-value-set-walk-proved-128-025",
    "ishankarnick/santa-2026-frontier-programs-128-025",
    "alexchilton/rudolph-the-red-nosed-register-allocator",
]
PULL_KERNELS = [
    "alexchilton/rudolph-the-red-nosed-register-allocator",
    "rosswade/santa-2026-value-set-walk-proved-128-025",
]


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


def stage_copy_tree(src_dir: Path, dst_dir: Path):
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for f in src_dir.rglob("*"):
        if f.is_file():
            rel = f.relative_to(src_dir)
            target = dst_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, target)
            copied.append(target)
    return copied


def main():
    env = load_env("Other/.env")
    e = os.environ.copy()
    e["KAGGLE_API_TOKEN"] = env["KAGGLE_API_KEY_yodharinmonplub@actuarialtutor.org"]

    tmp_out = Path("/tmp/k_p10_out")
    tmp_pull = Path("/tmp/k_p10_pull")
    shutil.rmtree(tmp_out, ignore_errors=True)
    shutil.rmtree(tmp_pull, ignore_errors=True)

    for ref in OUTPUT_KERNELS:
        slug = ref.replace("/", "__")
        sdir = tmp_out / slug
        sdir.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([KBIN, "kernels", "output", ref, "-p", str(sdir)], env=e, capture_output=True, text=True)
        ddir = Path("Data/external/kernels_p10") / slug
        files = stage_copy_tree(sdir, ddir)
        print(f"Output {ref}: rc={r.returncode}, files={[str(f.name) for f in files]}", flush=True)

    for ref in PULL_KERNELS:
        slug = ref.replace("/", "__")
        sdir = tmp_pull / slug
        sdir.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([KBIN, "kernels", "pull", ref, "-p", str(sdir)], env=e, capture_output=True, text=True)
        ddir = Path("Other/public_ref") / slug
        files = stage_copy_tree(sdir, ddir)
        print(f"Pulled {ref}: rc={r.returncode}, files={[str(f.name) for f in files]}", flush=True)

    # Load puzzles & current Model 26 baseline + lineage bank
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

    m26_df = pd.read_csv("Model/model26/submission.csv")
    m26_lens = {}
    per_puz = {pid: {} for pid in puz_order}

    def add_cand(pid, prog_obj, src_label):
        p = puz_map.get(pid)
        if p is None:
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
        cur = per_puz[pid].get(vh)
        if cur is None or plen < cur[0]:
            per_puz[pid][vh] = (plen, src_label, prog)
        return True, plen

    for row in m26_df.itertuples():
        ok, plen = add_cand(row.id, row.program, "Model/model26/submission.csv")
        assert ok
        m26_lens[row.id] = plen

    if Path("Other/lineage_bank.jsonl").exists():
        for ln in open("Other/lineage_bank.jsonl", "r", encoding="utf-8"):
            if not ln.strip():
                continue
            obj = json.loads(ln)
            pid = obj["id"]
            for lin in obj["lineages"]:
                add_cand(pid, lin["program"], lin.get("source", "lineage_bank"))

    wins_vs_m26 = {}  # pid -> (old_len, new_len, src)
    for csv_path in sorted(Path("Data/external/kernels_p10").rglob("*.csv")):
        try:
            with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as f:
                rd = csv.reader(f)
                hdr = next(rd, None)
                if not hdr or "id" not in hdr or "program" not in hdr:
                    continue
                ii, pi = hdr.index("id"), hdr.index("program")
                tot = 0
                cnt = 0
                better = []
                for row in rd:
                    if len(row) <= max(ii, pi):
                        continue
                    pid = row[ii]
                    ok, plen = add_cand(pid, row[pi], str(csv_path))
                    if ok:
                        cnt += 1
                        tot += plen
                        if plen < m26_lens[pid]:
                            better.append((pid, m26_lens[pid], plen))
                            prev = wins_vs_m26.get(pid)
                            if prev is None or plen < prev[1]:
                                wins_vs_m26[pid] = (m26_lens[pid], plen, str(csv_path))
                print(f"Loaded {csv_path}: valid={cnt}/1000, sum={tot}, beats_m26={len(better)}", flush=True)
        except Exception as exc:
            print(f"Skipped {csv_path}: {exc}", flush=True)

    for jpath in ("Other/local_m28_wins.jsonl", "Other/local_m28_variants.jsonl"):
        if Path(jpath).exists():
            cnt = 0
            for ln in open(jpath, "r", encoding="utf-8"):
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                ok, plen = add_cand(rec["id"], rec["program"], jpath)
                if ok:
                    cnt += 1
                    if plen < m26_lens[rec["id"]]:
                        prev = wins_vs_m26.get(rec["id"])
                        if prev is None or plen < prev[1]:
                            wins_vs_m26[rec["id"]] = (m26_lens[rec["id"]], plen, jpath)
            print(f"Loaded {jpath}: valid={cnt}", flush=True)

    print(f"\n=== Diff vs Model/model26 ({sum(m26_lens.values())}) ===", flush=True)
    tot_saved = sum(o - n for o, n, _ in wins_vs_m26.values())
    print(f"Improvements found: {len(wins_vs_m26)} puzzles, total saved = -{tot_saved} -> {sum(m26_lens.values()) - tot_saved}", flush=True)
    for pid, (o, n, src) in sorted(wins_vs_m26.items(), key=lambda x: -(x[1][0] - x[1][1])):
        print(f"  {pid}: {o} -> {n} (-{o-n}) [{src}]", flush=True)

    # Always update lineage_bank.jsonl + save Other/best_p10.csv when >=1 gain
    best_total = 0
    out_csv = Path("Other/best_p10.csv")
    out_bank = Path("Other/lineage_bank.jsonl")
    with open(out_csv, "w", encoding="utf-8", newline="") as fsub, open(out_bank, "w", encoding="utf-8") as fbank:
        wr = csv.writer(fsub)
        wr.writerow(["id", "program"])
        lcnt = []
        for pid in puz_order:
            variants = sorted(
                ((plen, vh, src, prog) for vh, (plen, src, prog) in per_puz[pid].items()),
                key=lambda x: (x[0], x[1]),
            )
            bl, _, _, bprog = variants[0]
            best_total += bl
            wr.writerow([pid, json.dumps(bprog, separators=(",", ":"))])
            kept = [{"len": plen, "source": src, "val_hash": vh, "program": prog} for plen, vh, src, prog in variants if plen <= bl + 10][:12]
            lcnt.append(len(kept))
            fbank.write(json.dumps({"id": pid, "best_len": bl, "lineages": kept}, separators=(",", ":")) + "\n")
    ok, msg, val_tot = validate_submission("Data/competition/puzzles.csv", str(out_csv))
    print(f"Saved Other/best_p10.csv (ok={ok}, total={val_tot}) & updated Other/lineage_bank.jsonl (avg={sum(lcnt)/len(lcnt):.2f}, >=2: {sum(c>=2 for c in lcnt)}/1000)", flush=True)


if __name__ == "__main__":
    main()
