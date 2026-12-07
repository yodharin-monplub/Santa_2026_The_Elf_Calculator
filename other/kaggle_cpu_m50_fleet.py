import argparse
import collections
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "other")
from env_loader import load_env
from kaggle_gpu_m49_w2 import encode_p_block
from push_gpu_shard4 import select_80_shard4_puzzles
from validator import validate_program

KBIN = "/home/ai3/.venv_santa/bin/kaggle"
DS_SLUG = "santa-2026-m50-cpu-w3-bundle"

DEPLOY_PLAN = [
    # 6 shards (24 vCPUs) running cpu_d2_triwalk.cpp + sched_v2
    {"env_key": "KAGGLE_API_KEY_warinaeinwandee@actuarialtutor.org", "user": "krittanutsomtuas", "mode": "cputw", "shards": [0, 1, 2]},
    {"env_key": "KAGGLE_API_KEY_krittanutsomtung@actuarialtutor.org", "user": "actuarialtutor", "mode": "cputw", "shards": [3, 4, 5]},
    # 6 shards (24 vCPUs) running reg_triwalk + milp_merger + orchestrator (Yashanathaniel stack + M50 hybrids/alts)
    {"env_key": "KAGGLE_API_KEY_aikayui@actuarialtutor.org", "user": "aikayui", "mode": "yash", "shards": [0, 1, 2]},
    {"env_key": "KAGGLE_API_KEY_anthonysean@actuarialtutor.org", "user": "anthonysean", "mode": "yash", "shards": [3, 4, 5]},
]

CPUTW_RUNNER_TMPL = r'''import json
import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path
import pandas as pd

SHARD_ID = {shard_id}
WORK = Path("/kaggle/working")
BUILD = Path("/tmp/m50_cputw")
BUILD.mkdir(parents=True, exist_ok=True)


def extract_bundle():
    tgzs = sorted(Path("/kaggle/input").rglob("bundle.tar.gz"))
    if tgzs:
        with tarfile.open(tgzs[0], "r:gz") as tf:
            tf.extractall(BUILD)
        return
    copied = 0
    for p in sorted(Path("/kaggle/input").rglob("*")):
        if p.is_file():
            shutil.copyfile(p, BUILD / p.name)
            copied += 1
    if copied == 0:
        raise FileNotFoundError("No input files in /kaggle/input")


def validate_program(starts, targets, limit, regs_cnt, prog):
    if not isinstance(prog, list) or len(prog) > 4096:
        return False, 0
    regs = [None] * regs_cnt
    for i, v in enumerate(starts):
        regs[i] = int(v)
    seen = set(int(v) for v in starts)
    tset = set(int(t) for t in targets)
    for ins in prog:
        if not (isinstance(ins, list) and len(ins) == 4):
            return False, 0
        op, i, j, d = ins
        if not (0 <= i < regs_cnt and 0 <= j < regs_cnt and 0 <= d < regs_cnt):
            return False, 0
        a, b = regs[i], regs[j]
        if a is None or b is None:
            return False, 0
        v = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else (a // b if b and a % b == 0 else -1)
        if v < 1 or v > limit:
            return False, 0
        regs[d] = v
        seen.add(v)
    return tset.issubset(seen), len(prog)


def main():
    t0 = time.time()
    print(f"=== S26 M50 CPU_D2_TRIWALK Shard {{SHARD_ID}}/6 cpus={{os.cpu_count()}} ===", flush=True)
    extract_bundle()

    exe = BUILD / "cpu_d2_triwalk"
    sched = BUILD / "sched_v2"
    subprocess.run(
        ["g++", "-O3", "-march=native", "-std=c++20", "-fopenmp", f"-I{{BUILD}}", str(BUILD / "cpu_d2_triwalk.cpp"), "-o", str(exe)],
        check=True,
    )
    subprocess.run(
        ["g++", "-O3", "-march=native", "-std=c++20", "-pthread", str(BUILD / "sched_v2.cpp"), "-o", str(sched)],
        check=True,
    )
    print(f"Compiled cpu_d2_triwalk & sched_v2 in {{time.time()-t0:.1f}}s", flush=True)

    in_p = BUILD / f"cputw_shard_{{SHARD_ID}}.txt"
    out_p = WORK / f"cputw_wins_s{{SHARD_ID}}.txt"
    vs_p = WORK / f"cputw_vsets_s{{SHARD_ID}}.txt"

    cmd = [
        str(exe),
        "--in", str(in_p),
        "--out", str(out_p),
        "--vset", str(vs_p),
        "--chains", "4",
        "--time", "195",
        "--seed", str(50500 + SHARD_ID * 131),
    ]
    print("Running:", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for ln in p.stderr:
        print(" ", ln.rstrip(), flush=True)
    rc = p.wait()
    print(f"cpu_d2_triwalk finished rc={{rc}} elapsed={{time.time()-t0:.1f}}s", flush=True)

    puz_df = pd.read_csv(BUILD / "puzzles.csv").set_index("id")
    best_df = pd.read_csv(BUILD / "best.csv").set_index("id")
    pinfo = {{
        pid: (
            json.loads(r["starting_values"]),
            json.loads(r["targets"]),
            int(r["value_limit"]),
            int(r["registers"]),
        )
        for pid, r in puz_df.iterrows()
    }}
    progs = {{pid: json.loads(best_df.loc[pid, "program"]) for pid in puz_df.index}}

    wins_jsonl = WORK / "wins.jsonl"
    alts_jsonl = WORK / "alts.jsonl"
    wf = open(wins_jsonl, "w", encoding="utf-8")
    af = open(alts_jsonl, "w", encoding="utf-8")
    win_cnt = 0

    if out_p.exists():
        lines = out_p.read_text(encoding="utf-8", errors="replace").splitlines()
        i = 0
        while i < len(lines):
            toks = lines[i].split()
            i += 1
            if not toks or toks[0] != "R" or len(toks) < 4:
                continue
            pid, new_len = toks[1], int(toks[3])
            prog = []
            for _ in range(new_len):
                ot, a, b, d = lines[i].split()
                i += 1
                prog.append([ot, int(a), int(b), int(d)])
            ok, n = validate_program(*pinfo[pid], prog)
            if ok and n < len(progs[pid]):
                old_n = len(progs[pid])
                progs[pid] = prog
                win_cnt += 1
                wf.write(json.dumps({{"id": pid, "old": old_n, "len": n, "tag": f"cputw_s{{SHARD_ID}}", "program": prog}}, separators=(",", ":")) + "\n")

    v_reqs = []
    if vs_p.exists():
        vlines = vs_p.read_text(encoding="utf-8", errors="replace").splitlines()
        i = 0
        while i < len(vlines):
            toks = vlines[i].split()
            i += 1
            if not toks:
                continue
            if toks[0] == "V" and len(toks) >= 5:
                pid = toks[1]
                vals = [int(x) for x in toks[4:]]
                if pid in pinfo and len(vals) < len(progs[pid]):
                    st, tg, lim, regs = pinfo[pid]
                    v_reqs.append(json.dumps({{"id": pid, "starts": st, "targets": tg, "limit": lim, "regs": regs, "cur_best": len(progs[pid]), "values": vals}}, separators=(",", ":")))
            elif toks[0] == "A" and len(toks) >= 3:
                pid, alen = toks[1], int(toks[2])
                prog = []
                for _ in range(alen):
                    ot, a, b, d = vlines[i].split()
                    i += 1
                    prog.append([ot, int(a), int(b), int(d)])
                ok, n = validate_program(*pinfo[pid], prog)
                if ok and n <= len(progs[pid]) + 1:
                    af.write(json.dumps({{"id": pid, "len": n, "tag": f"cputw_alt_s{{SHARD_ID}}", "program": prog}}, separators=(",", ":")) + "\n")

    if v_reqs and (time.time() - t0) < 10800:
        print(f"Scheduling {{len(v_reqs)}} shorter V ValueSets via sched_v2...", flush=True)
        cp = subprocess.run([str(sched), "--threads", "4", "--time", "30", "--beam", "2048"], input="\n".join(v_reqs) + "\n", capture_output=True, text=True, timeout=600)
        for ln in cp.stdout.splitlines():
            if not ln.strip():
                continue
            try:
                res = json.loads(ln)
            except Exception:
                continue
            if res.get("status") == "OK":
                pid, prog = res["id"], res["program"]
                ok, n = validate_program(*pinfo[pid], prog)
                if ok and n < len(progs[pid]):
                    old_n = len(progs[pid])
                    progs[pid] = prog
                    win_cnt += 1
                    wf.write(json.dumps({{"id": pid, "old": old_n, "len": n, "tag": f"cputw_s{{SHARD_ID}}_schedv2", "program": prog}}, separators=(",", ":")) + "\n")

    wf.close()
    af.close()
    print(f"DONE CPUTW Shard {{SHARD_ID}} wins={{win_cnt}} elapsed={{time.time()-t0:.1f}}s", flush=True)


if __name__ == "__main__":
    main()
'''

YASH_RUNNER_TMPL = r'''import collections
import json
import os
import shutil
import sys
import tarfile
import time
from pathlib import Path
import pandas as pd

SHARD_ID = {shard_id}
WORK = Path("/kaggle/working")
BUILD = Path("/tmp/m50_yash")
BUILD.mkdir(parents=True, exist_ok=True)


def extract_bundle():
    tgzs = sorted(Path("/kaggle/input").rglob("bundle.tar.gz"))
    if tgzs:
        with tarfile.open(tgzs[0], "r:gz") as tf:
            tf.extractall(BUILD)
        return
    copied = 0
    for p in sorted(Path("/kaggle/input").rglob("*")):
        if p.is_file():
            shutil.copyfile(p, BUILD / p.name)
            copied += 1
    if copied == 0:
        raise FileNotFoundError("No input files in /kaggle/input")


def main():
    t0 = time.time()
    print(f"=== S26 M50 REG_TRIWALK + BRIDGE_MILP Shard {{SHARD_ID}}/6 cpus={{os.cpu_count()}} ===", flush=True)
    extract_bundle()
    sys.path.insert(0, str(BUILD))

    from milp_merger import extract_computed_values, replay_exact
    from orchestrator import (
        LineagePool,
        compile_engine,
        load_puzzles,
        load_submission_csv,
        run_cascade_campaign,
    )

    exe_path = compile_engine(BUILD / "reg_triwalk.cpp", BUILD / "reg_triwalk")
    puzzles = load_puzzles(BUILD / "puzzles.csv")
    best_progs = load_submission_csv(BUILD / "best.csv")
    init_lens = {{pid: len(pr) for pid, pr in best_progs.items()}}

    pool = LineagePool(max_per_puzzle=14)
    for ln in open(BUILD / "seeds_bank.jsonl", "r", encoding="utf-8"):
        if not ln.strip():
            continue
        d = json.loads(ln)
        pid = d["id"]
        if pid not in puzzles:
            continue
        if "values" in d:
            pool.add(pid, d["values"], init_lens[pid])
        elif "program" in d:
            vals = extract_computed_values(puzzles[pid], d["program"])
            pool.add(pid, vals, init_lens[pid])

    slice_pids = json.loads((BUILD / f"yash_slice_{{SHARD_ID}}.json").read_text())
    sub_puzzles = {{pid: puzzles[pid] for pid in slice_pids}}
    sub_progs = {{pid: best_progs[pid] for pid in slice_pids}}
    print(f"Loaded {{len(sub_puzzles)}} slice puzzles (total base ops={{sum(len(v) for v in sub_progs.values()):,}})", flush=True)

    # First prioritize any peak_live >= 47 puzzles in slice
    prio_pids = []
    for pid in slice_pids:
        prof = replay_exact(sub_puzzles[pid], sub_progs[pid])
        if prof["peak_live_regs"] >= 47 or prof["recompute_tax"] > 0 or pid == "scored_0450":
            prio_pids.append(pid)
    print(f"Slice Tier-0 priority puzzles (peak>=47 / tax / challenge): {{len(prio_pids)}}", flush=True)

    final_progs = run_cascade_campaign(
        puzzles=sub_puzzles,
        best_progs=sub_progs,
        lineage_pool=pool,
        exe_path=exe_path,
        total_budget_secs=8200.0,
        workers=4,
        mitm_secs=8.0,
        anneal_secs=20.0,
        milp_secs=10.0,
        min_len_filter=95,
        verbose=True,
        priority_pids=prio_pids,
        checkpoint_path=None,
    )

    wins_jsonl = WORK / "wins.jsonl"
    alts_jsonl = WORK / "alts.jsonl"
    wf = open(wins_jsonl, "w", encoding="utf-8")
    af = open(alts_jsonl, "w", encoding="utf-8")
    win_cnt = 0
    saved_tot = 0
    for pid in slice_pids:
        pr = final_progs[pid]
        chk = replay_exact(sub_puzzles[pid], pr)
        if chk["length"] < init_lens[pid]:
            diff = init_lens[pid] - chk["length"]
            win_cnt += 1
            saved_tot += diff
            wf.write(json.dumps({{"id": pid, "old": init_lens[pid], "len": chk["length"], "tag": f"yash_s{{SHARD_ID}}", "program": pr}}, separators=(",", ":")) + "\n")
    wf.close()
    af.close()
    print(f"DONE YASH Shard {{SHARD_ID}} wins={{win_cnt}} saved=-{{saved_tot}} elapsed={{time.time()-t0:.1f}}s", flush=True)


if __name__ == "__main__":
    main()
'''


def krun(args, env, timeout=180):
    for att in range(4):
        try:
            cp = subprocess.run(args, env=env, capture_output=True, text=True, timeout=timeout)
            if cp.returncode == 0:
                return cp
            msg = (cp.stdout or "") + (cp.stderr or "")
            if att < 3 and any(s in msg for s in ("ConnectTimeout", "timed out", "ReadTimeout", "502", "503")):
                time.sleep(8)
                continue
            return cp
        except subprocess.TimeoutExpired:
            if att == 3:
                return subprocess.CompletedProcess(args, 1, "", "TimeoutExpired")
            time.sleep(5)


def load_best_progs():
    puz_df = pd.read_csv("data/competition/puzzles.csv").set_index("id")
    m50_df = pd.read_csv("model/model_50/submission.csv").set_index("id")
    progs = {pid: json.loads(m50_df.loc[pid, "program"]) for pid in puz_df.index}
    for jp in ("other/m49_local_wins.jsonl", "other/m50_recomb_wins.jsonl", "other/colab_wins.jsonl"):
        p = Path(jp)
        if not p.exists():
            continue
        for ln in open(p, "r", encoding="utf-8"):
            if not ln.strip():
                continue
            d = json.loads(ln)
            pid, pr = d.get("id"), d.get("program")
            if pid in puz_df.index and pr:
                r = puz_df.loc[pid]
                ok, n = validate_program(json.loads(r["starting_values"]), json.loads(r["targets"]), int(r["value_limit"]), int(r["registers"]), pr)
                if ok and n < len(progs[pid]):
                    progs[pid] = pr
    return puz_df, m50_df, progs


def build_bundle(tmp_dir: Path):
    puz_df, m50_df, progs = load_best_progs()
    fams = json.loads(Path("data/external/rosswade/families.json").read_text())
    best_tot = sum(len(v) for v in progs.values())
    print(f"Building Kaggle CPU Wave 3 bundle from verified best={best_tot:,}...", flush=True)

    raw = tmp_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    shutil.copyfile("data/competition/puzzles.csv", raw / "puzzles.csv")
    shutil.copyfile("other/solvers/gpjw_engine_ts.hpp", raw / "gpjw_engine_ts.hpp")
    shutil.copyfile("other/solvers/cpu_d2_triwalk.cpp", raw / "cpu_d2_triwalk.cpp")
    shutil.copyfile("other/solvers/sched_v2.cpp", raw / "sched_v2.cpp")
    shutil.copyfile("/tmp/yash_src/reg_triwalk.cpp", raw / "reg_triwalk.cpp")
    shutil.copyfile("/tmp/yash_src/milp_merger.py", raw / "milp_merger.py")
    shutil.copyfile("/tmp/yash_src/orchestrator.py", raw / "orchestrator.py")

    best_df = m50_df.copy()
    for pid, pr in progs.items():
        best_df.loc[pid, "program"] = json.dumps(pr, separators=(",", ":"))
    best_df.reset_index().to_csv(raw / "best.csv", index=False)

    # Collect diverse <= best+3 programs & ValueSets per puzzle
    pinfo = {
        pid: (json.loads(r["starting_values"]), json.loads(r["targets"]), int(r["value_limit"]), int(r["registers"]))
        for pid, r in puz_df.iterrows()
    }
    bank = collections.defaultdict(list)
    seen = {pid: {json.dumps(progs[pid], separators=(",", ":"))} for pid in puz_df.index}

    def add_pr(pid, pr, limit_per=10):
        if pid not in pinfo or not pr or len(bank[pid]) >= limit_per or len(pr) > len(progs[pid]) + 3:
            return
        ks = json.dumps(pr, separators=(",", ":"))
        if ks not in seen[pid]:
            ok, _ = validate_program(*pinfo[pid], pr)
            if ok:
                seen[pid].add(ks)
                bank[pid].append(pr)

    for jp in ("other/m49_hybrids.jsonl", "other/m49_local_alts.jsonl"):
        if Path(jp).exists():
            for ln in open(jp, "r", encoding="utf-8"):
                if ln.strip():
                    d = json.loads(ln)
                    add_pr(d.get("id"), d.get("program"))

    for ln in open("other/lineage_bank.jsonl", "r", encoding="utf-8"):
        if ln.strip():
            obj = json.loads(ln)
            for lin in obj["lineages"]:
                add_pr(obj["id"], lin["program"])

    # Also write compact seeds_bank.jsonl including Viktor's scored_0450 258-step ValueSet!
    with open(raw / "seeds_bank.jsonl", "w", encoding="utf-8") as sf:
        for pid, prs in bank.items():
            for pr in prs:
                sf.write(json.dumps({"id": pid, "program": pr}, separators=(",", ":")) + "\n")
        vb_nb = Path("data/external/kernels_p34/viktorbarbarich__two-free-points-fit-it-into-48-registers/two-free-points-fit-it-into-48-registers.ipynb")
        if vb_nb.exists():
            nb = json.loads(vb_nb.read_text())
            c8 = "".join(nb["cells"][8]["source"])
            m = re.search(r'CHALLENGE = json\.loads\(\s*r"""(.*?)"""\s*\)', c8, re.S)
            if m:
                ch = json.loads(m.group(1))
                if "scored_0450" in ch:
                    vals258 = [int(st[0]) for st in ch["scored_0450"]["steps"]]
                    sf.write(json.dumps({"id": "scored_0450", "values": vals258}, separators=(",", ":")) + "\n")

    # 1. Build 6 cputw shards (240 priority puzzles: Shard 1 + Shard 4 + Shard 0/2)
    ordered_cputw = []
    seen_c = set()

    def add_c(pid):
        if pid in pinfo and pid not in seen_c:
            seen_c.add(pid)
            ordered_cputw.append(pid)

    w2_mf = Path("other/solvers/shard_manifest_w2.json")
    w2_entries = json.loads(w2_mf.read_text()) if w2_mf.exists() else []
    for m in w2_entries:
        if m.get("shard") == 1:
            add_c(m["pid"])
    for pid in select_80_shard4_puzzles(puz_df, progs):
        add_c(pid)
    for m in w2_entries:
        if m.get("shard") in (0, 2):
            add_c(m["pid"])
        if len(ordered_cputw) >= 240:
            break
    print(f"Selected {len(ordered_cputw)} cputw D2 puzzles across 6 shards (40/shard)", flush=True)
    for sid in range(6):
        spids = ordered_cputw[sid::6]
        blocks = [encode_p_block(pid, *pinfo[pid], progs[pid], bank[pid][:5]) for pid in spids]
        (raw / f"cputw_shard_{sid}.txt").write_text("".join(blocks), encoding="utf-8")

    # 2. Build 6 yash shards (top 360 puzzles prioritized by excess + ops + independent/mixed/shared + scored_0450)
    rows = []
    for pid, (st, tg, lim, regs) in pinfo.items():
        ops = len(progs[pid])
        nt = max(1, len(tg))
        med_b = float(np.median([int(t).bit_length() for t in tg]))
        rows.append({"pid": pid, "fam": fams[pid], "ops": ops, "nt": nt, "opt": ops / nt, "b_bin": (med_b // 6) * 6})
    df = pd.DataFrame(rows)
    df["med_opt"] = df.groupby(["fam", "b_bin"])["opt"].transform("median")
    df["excess"] = (df["opt"] - df["med_opt"]) * df["nt"]
    df["prio"] = df["excess"] + 0.06 * df["ops"] + np.where(df["fam"].isin(["independent", "mixed", "shared"]), 6.0, 0.0) + np.where(df["pid"] == "scored_0450", 200.0, 0.0)
    yash_pids = list(df[df["ops"] >= 95].sort_values("prio", ascending=False).head(360)["pid"])
    print(f"Selected {len(yash_pids)} yash reg_triwalk+MILP puzzles across 6 shards (60/shard)", flush=True)
    for sid in range(6):
        (raw / f"yash_slice_{sid}.json").write_text(json.dumps(yash_pids[sid::6]), encoding="utf-8")

    tgz_path = tmp_dir / "bundle.tar.gz"
    with tarfile.open(tgz_path, "w:gz") as tf:
        for fp in sorted(raw.iterdir()):
            tf.add(fp, arcname=fp.name)
    print(f"Packed {tgz_path} ({tgz_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    return tgz_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-upload", action="store_true")
    args = ap.parse_args()
    keys = load_env(".env")
    with tempfile.TemporaryDirectory(prefix="s26_m50_cpu_w3_") as tmp:
        tp = Path(tmp)
        tgz_path = None if args.skip_upload else build_bundle(tp)
        pushed = []

        for acc in DEPLOY_PLAN:
            env = os.environ.copy()
            env["KAGGLE_API_TOKEN"] = keys[acc["env_key"]]
            user = acc["user"]
            if not args.skip_upload:
                ds_dir = tp / f"ds_{user}"
                ds_dir.mkdir()
                shutil.copyfile(tgz_path, ds_dir / "bundle.tar.gz")
                (ds_dir / "dataset-metadata.json").write_text(
                    json.dumps({
                        "title": f"S26 M50 CPU W3 ({user})"[:50],
                        "id": f"{user}/{DS_SLUG}",
                        "licenses": [{"name": "CC0-1.0"}],
                        "isPrivate": True,
                    }, indent=2)
                )
                chk = krun([KBIN, "datasets", "files", f"{user}/{DS_SLUG}"], env, timeout=60)
                if chk.returncode == 0:
                    rd = krun([KBIN, "datasets", "version", "-p", str(ds_dir), "-m", "m50 cpu w3", "--dir-mode", "zip"], env, timeout=180)
                else:
                    rd = krun([KBIN, "datasets", "create", "-p", str(ds_dir), "--dir-mode", "zip"], env, timeout=180)
                print(f"[{user}] dataset rc={rd.returncode}: {(rd.stdout or rd.stderr).strip()[:160]}", flush=True)
                if rd.returncode != 0:
                    continue
                time.sleep(20)
            else:
                print(f"[{user}] Skipping dataset upload; using existing {user}/{DS_SLUG}", flush=True)
            for sid in acc["shards"]:
                kslug = f"s26-m50-{acc['mode']}-s{sid}"
                ktitle = f"S26 M50 {acc['mode'].upper()} S{sid}"
                kdir = tp / f"k_{user}_{kslug}"
                kdir.mkdir()
                code_fn = f"run_{acc['mode']}_s{sid}.py"
                tmpl = CPUTW_RUNNER_TMPL if acc["mode"] == "cputw" else YASH_RUNNER_TMPL
                (kdir / code_fn).write_text(tmpl.format(shard_id=sid), encoding="utf-8")
                (kdir / "kernel-metadata.json").write_text(
                    json.dumps({
                        "id": f"{user}/{kslug}",
                        "title": ktitle,
                        "code_file": code_fn,
                        "language": "python",
                        "kernel_type": "script",
                        "is_private": True,
                        "enable_gpu": False,
                        "enable_tpu": False,
                        "enable_internet": False,
                        "dataset_sources": [f"{user}/{DS_SLUG}"],
                        "competition_sources": [],
                        "kernel_sources": [],
                    }, indent=2)
                )
                rp = krun([KBIN, "kernels", "push", "-p", str(kdir)], env, timeout=90)
                print(f"  push {user}/{kslug}: rc={rp.returncode} {(rp.stdout or rp.stderr).strip()[:160]}", flush=True)
                pushed.append((acc["env_key"], f"{user}/{kslug}"))
                time.sleep(2)

        time.sleep(45)
        print("\n=== WAVE 3 CPU KERNEL STATUSES (48 cloud vCPUs) ===", flush=True)
        for env_key, slug in pushed:
            env = os.environ.copy()
            env["KAGGLE_API_TOKEN"] = keys[env_key]
            rs = krun([KBIN, "kernels", "status", slug], env, timeout=45)
            print(f"  {slug} -> {(rs.stdout or rs.stderr).strip()}", flush=True)


if __name__ == "__main__":
    main()
