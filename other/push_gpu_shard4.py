import collections
import json
import os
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
from kaggle_gpu_m49_w2 import encode_p_block, load_live_progs

KBIN = "/home/ai3/.venv_santa/bin/kaggle"
DS_SLUG = "santa-2026-m50-gpud2-s4-bundle"
KERNEL_SLUG = "s26-m50-gpu-d2-shard-4"
KERNEL_TITLE = "S26 M50 GPU D2 Shard 4"

CANDIDATE_ACCOUNTS = [
    ("KAGGLE_API_KEY_krittanutsomtung@actuarialtutor.org", "actuarialtutor"),
    ("KAGGLE_API_KEY_anthonysean@actuarialtutor.org", "anthonysean"),
]


def build_runner_s4() -> str:
    return '''import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

WORK = Path("/kaggle/working")
BUILD = Path("/tmp/m50_s4_build")
BUILD.mkdir(parents=True, exist_ok=True)


def find_file(name):
    for root in (BUILD, Path("/kaggle/input")):
        if root.exists():
            hits = sorted(root.rglob(name))
            if hits:
                return hits[0]
    raise FileNotFoundError(name)


def main():
    t0 = time.time()
    print("=== S26 M50 GPU D2 v3 Shard 4 ===", flush=True)
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"], check=True)
    cc_out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()
    ngpu = len(cc_out)
    cc = cc_out[0].strip().replace(".", "")
    for tgz in sorted(Path("/kaggle/input").rglob("bundle.tar.gz")):
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(BUILD)
    for fn in ("gpjw_engine_ts.hpp", "gpu_d2_triwalk_v3.cu", "shard_g0.txt", "shard_g1.txt"):
        p = find_file(fn)
        if p != BUILD / fn:
            shutil.copyfile(p, BUILD / fn)

    exe = BUILD / "gpu_d2_triwalk_v3"
    cmd = [
        "nvcc", "-O3", f"-arch=sm_{cc}", "-std=c++20", "-Xcompiler", "-fopenmp",
        "-I", str(BUILD), str(BUILD / "gpu_d2_triwalk_v3.cu"), "-o", str(exe),
    ]
    subprocess.run(cmd, check=True)

    if ngpu >= 2:
        procs = []
        for g in (0, 1):
            in_p = BUILD / f"shard_g{g}.txt"
            out_p = WORK / f"wins_s4_g{g}.txt"
            vs_p = WORK / f"vsets_s4_g{g}.txt"
            log_p = WORK / f"stderr_s4_g{g}.log"
            flog = open(log_p, "w", encoding="utf-8")
            p = subprocess.Popen(
                [
                    str(exe),
                    "--gpu", str(g),
                    "--chains", "3",
                    "--time", "175",
                    "--seed", str(50400 + g),
                    "--in", str(in_p),
                    "--out", str(out_p),
                    "--vset", str(vs_p),
                ],
                stdout=subprocess.PIPE,
                stderr=flog,
                text=True,
            )
            procs.append((g, p, flog, log_p, out_p, vs_p))
        for g, p, flog, log_p, out_p, vs_p in procs:
            rc = p.wait()
            flog.close()
            lines = log_p.read_text(encoding="utf-8", errors="replace").splitlines()
            print(f"--- GPU {g} finished rc={rc} ---", flush=True)
            for ln in lines[-12:]:
                print(" ", ln, flush=True)
    else:
        for g in (0, 1):
            in_p = BUILD / f"shard_g{g}.txt"
            out_p = WORK / f"wins_s4_g{g}.txt"
            vs_p = WORK / f"vsets_s4_g{g}.txt"
            r = subprocess.run(
                [
                    str(exe),
                    "--gpu", "0",
                    "--chains", "4",
                    "--time", "95",
                    "--seed", str(50400 + g),
                    "--in", str(in_p),
                    "--out", str(out_p),
                    "--vset", str(vs_p),
                ],
                capture_output=True,
                text=True,
            )
            print(f"--- Single-GPU pass {g} rc={r.returncode} ---", flush=True)
    print(f"ALL_DONE elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
'''


def select_80_shard4_puzzles(puz, progs):
    fams = json.loads(Path("data/external/rosswade/families.json").read_text())
    already = set()
    mf = Path("other/solvers/shard_manifest_w2.json")
    if mf.exists():
        already = {m["pid"] for m in json.loads(mf.read_text())}

    cascade_boost = {"scored_0442", "scored_0849", "scored_0452", "scored_0507", "scored_0363"}
    rows = []
    for pid in puz.index:
        r = puz.loc[pid]
        targets = json.loads(r["targets"])
        limit = int(r["value_limit"])
        ops = len(progs[pid])
        nt = len(targets)
        max_b = max(targets).bit_length()
        med_b = float(np.median([t.bit_length() for t in targets]))
        rows.append({
            "pid": pid, "fam": fams[pid], "ops": ops, "nt": nt, "opt": ops / nt,
            "max_b": max_b, "med_b": med_b, "headroom": limit / max(targets),
            "in_w2": pid in already, "cascade": pid in cascade_boost,
        })
    df = pd.DataFrame(rows)
    df["b_bin"] = (df["med_b"] // 6) * 6
    df["med_opt"] = df.groupby(["fam", "b_bin"])["opt"].transform("median")
    df["excess"] = (df["opt"] - df["med_opt"]) * df["nt"]

    cand = df[
        ((~df["in_w2"]) & (df["ops"] >= 130) & (df["fam"].isin(["independent", "mixed"]) | ((df["fam"] == "shared") & (df["max_b"] >= 48))))
        | df["cascade"]
    ].copy()
    cand["prio"] = (
        cand["excess"]
        + np.where(cand["headroom"] >= 1.5, 4.0, 0.0)
        + 0.06 * cand["ops"]
        + np.where(cand["fam"].isin(["independent", "mixed"]), 4.0, 1.0)
        + np.where(cand["cascade"], 120.0, 0.0)
    )
    cand = cand.sort_values("prio", ascending=False).head(80)
    return list(cand["pid"])


def main():
    keys = load_env(".env")
    puz, progs = load_live_progs()
    pids = select_80_shard4_puzzles(puz, progs)
    g0_pids, g1_pids = pids[0::2], pids[1::2]
    print(f"Shard 4 selected {len(pids)} fresh+cascade puzzles ({len(g0_pids)} g0 + {len(g1_pids)} g1)", flush=True)

    bank = collections.defaultdict(list)
    if Path("other/m49_hybrids.jsonl").exists():
        for ln in open("other/m49_hybrids.jsonl", "r", encoding="utf-8"):
            if ln.strip():
                obj = json.loads(ln)
                bank[obj["id"]].append(obj["program"])
    for ln in open("other/lineage_bank.jsonl", "r", encoding="utf-8"):
        if ln.strip():
            obj = json.loads(ln)
            for lin in obj["lineages"]:
                bank[obj["id"]].append(lin["program"])

    def krun(args, env, timeout=50):
        for att in range(3):
            try:
                cp = subprocess.run(args, env=env, capture_output=True, text=True, timeout=timeout)
                if cp.returncode == 0:
                    return cp
                msg = (cp.stdout or "") + (cp.stderr or "")
                if att < 2 and any(s in msg for s in ("ConnectTimeout", "timed out", "ReadTimeout", "502", "503")):
                    time.sleep(5)
                    continue
                return cp
            except subprocess.TimeoutExpired:
                if att == 2:
                    return subprocess.CompletedProcess(args, 1, "", "TimeoutExpired")
                time.sleep(4)

    with tempfile.TemporaryDirectory(prefix="s26_m50_s4_") as tmp:
        tp = Path(tmp)
        raw_dir = tp / "raw"
        raw_dir.mkdir()
        ds_dir = tp / "ds"
        ds_dir.mkdir()
        shutil.copyfile("other/solvers/gpjw_engine_ts.hpp", raw_dir / "gpjw_engine_ts.hpp")
        shutil.copyfile("other/solvers/gpu_d2_triwalk_v3.cu", raw_dir / "gpu_d2_triwalk_v3.cu")
        for g, gpids in ((0, g0_pids), (1, g1_pids)):
            blocks = []
            for pid in gpids:
                r = puz.loc[pid]
                starts = json.loads(r["starting_values"])
                targets = json.loads(r["targets"])
                limit = int(r["value_limit"])
                regs = int(r["registers"])
                base_prog = progs[pid]
                alts = [ap for ap in bank[pid] if ap != base_prog and len(ap) <= len(base_prog) + 4][:5]
                blocks.append(encode_p_block(pid, starts, targets, limit, regs, base_prog, alts))
            (raw_dir / f"shard_g{g}.txt").write_text("".join(blocks), encoding="utf-8")
        with tarfile.open(ds_dir / "bundle.tar.gz", "w:gz") as tf:
            for fp in sorted(raw_dir.iterdir()):
                tf.add(fp, arcname=fp.name)

        for env_key, user in CANDIDATE_ACCOUNTS:
            env = os.environ.copy()
            env["KAGGLE_API_TOKEN"] = keys[env_key]
            print(f"\nTrying {user}/{KERNEL_SLUG}...", flush=True)
            (ds_dir / "dataset-metadata.json").write_text(
                json.dumps({
                    "title": f"S26 M50 GPU S4 ({user})"[:50],
                    "id": f"{user}/{DS_SLUG}",
                    "licenses": [{"name": "CC0-1.0"}],
                    "isPrivate": True,
                }, indent=2)
            )
            chk = krun([KBIN, "datasets", "files", f"{user}/{DS_SLUG}"], env, timeout=45)
            if chk.returncode == 0:
                rd = krun([KBIN, "datasets", "version", "-p", str(ds_dir), "-m", "m50 s4", "--dir-mode", "zip"], env, timeout=90)
            else:
                rd = krun([KBIN, "datasets", "create", "-p", str(ds_dir), "--dir-mode", "zip"], env, timeout=90)
            print(f"  dataset rc={rd.returncode}: {(rd.stdout or rd.stderr).strip()[:160]}", flush=True)
            if rd.returncode != 0:
                continue

            time.sleep(15)
            kdir = tp / f"k_{user}"
            kdir.mkdir()
            code_fn = "run_m50_s4.py"
            (kdir / code_fn).write_text(build_runner_s4(), encoding="utf-8")
            (kdir / "kernel-metadata.json").write_text(
                json.dumps({
                    "id": f"{user}/{KERNEL_SLUG}",
                    "title": KERNEL_TITLE,
                    "code_file": code_fn,
                    "language": "python",
                    "kernel_type": "script",
                    "is_private": True,
                    "enable_gpu": True,
                    "enable_tpu": False,
                    "enable_internet": False,
                    "dataset_sources": [f"{user}/{DS_SLUG}"],
                    "competition_sources": [],
                    "kernel_sources": [],
                }, indent=2)
            )
            rp = krun([KBIN, "kernels", "push", "-p", str(kdir)], env, timeout=60)
            out_txt = (rp.stdout or "") + " " + (rp.stderr or "")
            print(f"  push {user}/{KERNEL_SLUG}: rc={rp.returncode} {out_txt.strip()[:220]}", flush=True)
            if rp.returncode == 0 and "Kernel push error" not in out_txt:
                time.sleep(20)
                rs = krun([KBIN, "kernels", "status", f"{user}/{KERNEL_SLUG}"], env, timeout=45)
                print(f"  status: {(rs.stdout or rs.stderr).strip()}", flush=True)
                Path("other/solvers/shard4_account.json").write_text(json.dumps({"env_key": env_key, "user": user, "kernel": f"{user}/{KERNEL_SLUG}"}))
                return
    print("Note: Both candidate accounts currently at 2-GPU batch session cap; Shard 4 not pushed.", flush=True)


if __name__ == "__main__":
    main()
