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


def sync_latest_public_outputs():
    env_keys = load_env("Other/.env")
    ey = os.environ.copy()
    ey["KAGGLE_API_TOKEN"] = env_keys["KAGGLE_API_KEY_yodharinmonplub@actuarialtutor.org"]
    stage = Path("/tmp/s26_p11_pub")
    shutil.rmtree(stage, ignore_errors=True)
    # Check top public kernels & download any <= 128024 CSVs
    r_list = subprocess.run([KBIN, "kernels", "list", "--competition", "santa-2026", "--sort-by", "scoreAscending", "--page-size", "8"], env=ey, capture_output=True, text=True)
    refs = []
    for ln in r_list.stdout.splitlines():
        toks = ln.split()
        if toks and "/" in toks[0] and not toks[0].startswith("-"):
            refs.append(toks[0])
    for ref in refs[:4]:
        slug = ref.replace("/", "__")
        td = stage / slug
        td.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([KBIN, "kernels", "output", ref, "-p", str(td)], env=ey, capture_output=True, text=True)
        if r.returncode == 0:
            dd = Path("Data/external/kernels_p11") / slug
            dd.mkdir(parents=True, exist_ok=True)
            cnt = 0
            for p in td.rglob("*.csv"):
                tgt = dd / p.relative_to(td)
                tgt.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, tgt)
                cnt += 1
            if cnt:
                print(f"Synced public {ref}: {cnt} csv(s)", flush=True)


def harvest_kaggle_shards():
    env_keys = load_env("Other/.env")
    ew = os.environ.copy()
    ew["KAGGLE_API_TOKEN"] = env_keys["KAGGLE_API_KEY_warinaeinwandee@actuarialtutor.org"]
    dst_root = Path("Other/kaggle_runs/m26_shards")
    stage = Path("/tmp/s26_p11_shards")
    shutil.rmtree(stage, ignore_errors=True)
    complete_cnt = 0
    for k in range(4):
        slug = f"krittanutsomtuas/s26-m20-shard-{k}"
        st = subprocess.run([KBIN, "kernels", "status", slug], env=ew, capture_output=True, text=True)
        txt = (st.stdout or st.stderr).strip()
        print(f"Shard {k} status: {txt}", flush=True)
        if "COMPLETE" not in txt.upper():
            continue
        complete_cnt += 1
        td = stage / f"shard-{k}"
        td.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([KBIN, "kernels", "output", slug, "-p", str(td)], env=ew, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"  warn output shard-{k}: {r.stderr.strip()[:200]}", flush=True)
            continue
        dd = dst_root / f"shard-{k}"
        dd.mkdir(parents=True, exist_ok=True)
        cnt = 0
        for p in td.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".jsonl", ".csv", ".log", ".txt"}:
                tgt = dd / p.relative_to(td)
                tgt.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, tgt)
                cnt += 1
        print(f"  harvested {cnt} files from shard-{k}", flush=True)
    return complete_cnt


def main():
    sync_latest_public_outputs()
    comp_cnt = harvest_kaggle_shards()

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

    m30_df = pd.read_csv("Model/model30/submission.csv").set_index("id")
    m30_lens = {pid: len(json.loads(m30_df.loc[pid, "program"])) for pid in puz_order}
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
        cur = per_puz[pid].get(vh)
        if cur is None or plen < cur[0]:
            per_puz[pid][vh] = (plen, src, prog)
        return True, plen

    for csv_path in [Path("Model/model30/submission.csv")] + sorted(Path("Data/external/kernels_p11").rglob("*.csv")):
        if not csv_path.exists():
            continue
        with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as f:
            rd = csv.reader(f)
            hdr = next(rd, None)
            if not hdr or "id" not in hdr or "program" not in hdr:
                continue
            ii, pi = hdr.index("id"), hdr.index("program")
            for row in rd:
                if len(row) > max(ii, pi):
                    add_cand(row[ii], row[pi], str(csv_path))

    if Path("Other/lineage_bank.jsonl").exists():
        for ln in open("Other/lineage_bank.jsonl", "r", encoding="utf-8"):
            if ln.strip():
                obj = json.loads(ln)
                for lin in obj["lineages"]:
                    add_cand(obj["id"], lin["program"], lin.get("source", "lineage_bank"))

    for jp in ("Other/local_m31_wins.jsonl", "Other/local_m31_variants.jsonl"):
        if Path(jp).exists():
            for ln in open(jp, "r", encoding="utf-8"):
                if ln.strip():
                    try:
                        rec = json.loads(ln)
                        add_cand(rec["id"], rec["program"], jp)
                    except Exception:
                        pass

    if Path("Other/kaggle_runs/m26_shards").exists():
        for jp in sorted(Path("Other/kaggle_runs/m26_shards").rglob("*.jsonl")):
            for ln in jp.read_text(encoding="utf-8", errors="replace").splitlines():
                if ln.strip():
                    try:
                        rec = json.loads(ln)
                        add_cand(rec.get("id"), rec.get("program"), str(jp))
                    except Exception:
                        pass

    for logp in [Path("/tmp/colab_m31_a.log"), Path("/tmp/colab_m31_b.log")]:
        if logp.exists():
            for ln in logp.read_text(encoding="utf-8", errors="replace").splitlines():
                if ln.startswith("M31_WIN:") or ln.startswith("M31_VAR:"):
                    pref = "M31_WIN:" if ln.startswith("M31_WIN:") else "M31_VAR:"
                    try:
                        rec = json.loads(ln[len(pref):])
                        add_cand(rec["id"], rec["program"], f"{logp.stem}_{pref[:-1].lower()}")
                    except Exception:
                        pass

    out_sub = Path("Model/model31/submission.csv")
    out_bank = Path("Other/lineage_bank.jsonl")
    out_sub.parent.mkdir(parents=True, exist_ok=True)
    wins = []
    tot = 0
    lcnt = []
    with open(out_sub, "w", encoding="utf-8", newline="") as fsub, open(out_bank, "w", encoding="utf-8") as fbank:
        wr = csv.writer(fsub)
        wr.writerow(["id", "program"])
        for pid in puz_order:
            variants = sorted(
                ((plen, vh, src, prog) for vh, (plen, src, prog) in per_puz[pid].items()),
                key=lambda x: (x[0], x[1]),
            )
            bl, _, src, bprog = variants[0]
            tot += bl
            wr.writerow([pid, json.dumps(bprog, separators=(",", ":"))])
            if bl < m30_lens[pid]:
                wins.append((pid, m30_lens[pid], bl, src))
            kept = [{"len": plen, "source": s, "val_hash": vh, "program": prog} for plen, vh, s, prog in variants if plen <= bl + 10][:12]
            lcnt.append(len(kept))
            fbank.write(json.dumps({"id": pid, "best_len": bl, "lineages": kept}, separators=(",", ":")) + "\n")

    ok, msg, vtot = validate_submission("Data/competition/puzzles.csv", str(out_sub))
    print(f"\nMerged Model/model31/submission.csv (shards_complete={comp_cnt}/4): ok={ok}, msg={msg}, total={vtot} (vs m30={sum(m30_lens.values())}, delta={vtot - sum(m30_lens.values()):+d})")
    print(f"Improvements vs model30 ({len(wins)} puzzles, saved -{sum(o-n for _,o,n,_ in wins)}):")
    for pid, o, n, src in sorted(wins, key=lambda x: -(x[1] - x[2]))[:50]:
        print(f"  {pid}: {o} -> {n} (-{o-n}) [{src}]")
    print(f"Lineage bank: avg={sum(lcnt)/len(lcnt):.2f}, >=2: {sum(c>=2 for c in lcnt)}/1000")
    if not ok:
        raise RuntimeError(f"Validation failed: {msg}")


if __name__ == "__main__":
    main()
