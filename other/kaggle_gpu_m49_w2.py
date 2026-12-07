import collections
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "other")
from env_loader import load_env
from validator import validate_program

KBIN = "/home/ai3/.venv_santa/bin/kaggle"
DS_SLUG = "santa-2026-m49-w2-gpud2-bundle"

ACCOUNTS = [
    ("KAGGLE_API_KEY_warinaeinwandee@actuarialtutor.org", "krittanutsomtuas", 0),
    ("KAGGLE_API_KEY_krittanutsomtung@actuarialtutor.org", "actuarialtutor", 1),
    ("KAGGLE_API_KEY_aikayui@actuarialtutor.org", "aikayui", 2),
    ("KAGGLE_API_KEY_anthonysean@actuarialtutor.org", "anthonysean", 3),
]


def encode_p_block(pid, starts, targets, limit, regs, prog, alts):
    lines = []
    s = ["P", pid, str(len(starts))] + [str(x) for x in starts]
    s += [str(len(targets))] + [str(x) for x in targets]
    s += [str(limit), str(regs), str(len(prog))]
    lines.append(" ".join(s))
    for op, i, j, d in prog:
        lines.append(f"{op} {i} {j} {d}")
    for ap in alts:
        lines.append(f"A {pid} {len(ap)}")
        for op, i, j, d in ap:
            lines.append(f"{op} {i} {j} {d}")
    return "\n".join(lines) + "\n"


def build_runner_script(shard_id: int) -> str:
    return f'''import os
import shutil
import subprocess
import time
from pathlib import Path

SHARD_ID = {shard_id}
WORK = Path("/kaggle/working")
BUILD = Path("/tmp/m49_w2_build")
BUILD.mkdir(parents=True, exist_ok=True)


def find_file(name):
    hits = sorted(Path("/kaggle/input").rglob(name))
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def main():
    t0 = time.time()
    print(f"=== S26 M49 W2 GPU D2 v3 Shard {{SHARD_ID}} ===", flush=True)
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv"], check=True)
    cc_out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()
    ngpu = len(cc_out)
    cc = cc_out[0].strip().replace(".", "")
    print(f"Detected {{ngpu}} GPU(s), compute_cap={{cc}}", flush=True)

    for fn in ("gpjw_engine_ts.hpp", "gpu_d2_triwalk_v3.cu", "shard_g0.txt", "shard_g1.txt"):
        shutil.copyfile(find_file(fn), BUILD / fn)

    exe = BUILD / "gpu_d2_triwalk_v3"
    cmd = [
        "nvcc", "-O3", f"-arch=sm_{{cc}}", "-std=c++20", "-Xcompiler", "-fopenmp",
        "-I", str(BUILD), str(BUILD / "gpu_d2_triwalk_v3.cu"), "-o", str(exe),
    ]
    print("Compiling:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    print(f"Compiled in {{time.time()-t0:.1f}}s", flush=True)

    if ngpu >= 2:
        procs = []
        for g in (0, 1):
            in_p = BUILD / f"shard_g{{g}}.txt"
            out_p = WORK / f"wins_s{{SHARD_ID}}_g{{g}}.txt"
            vs_p = WORK / f"vsets_s{{SHARD_ID}}_g{{g}}.txt"
            log_p = WORK / f"stderr_s{{SHARD_ID}}_g{{g}}.log"
            flog = open(log_p, "w", encoding="utf-8")
            p = subprocess.Popen(
                [
                    str(exe),
                    "--gpu", str(g),
                    "--chains", "3",
                    "--time", "175",
                    "--seed", str(49200 + SHARD_ID * 100 + g),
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
            print(f"--- GPU {{g}} finished rc={{rc}} (tail 15 lines) ---", flush=True)
            for ln in lines[-15:]:
                print(" ", ln, flush=True)
            w_cnt = sum(1 for ln in out_p.read_text().splitlines() if ln.startswith("R ")) if out_p.exists() else 0
            v_cnt = sum(1 for ln in vs_p.read_text().splitlines() if ln.startswith("V ")) if vs_p.exists() else 0
            a_cnt = sum(1 for ln in vs_p.read_text().splitlines() if ln.startswith("A ")) if vs_p.exists() else 0
            print(f"GPU {{g}} summary: wins={{w_cnt}}, vsets={{v_cnt}}, alts={{a_cnt}}", flush=True)
    else:
        for g in (0, 1):
            in_p = BUILD / f"shard_g{{g}}.txt"
            out_p = WORK / f"wins_s{{SHARD_ID}}_g{{g}}.txt"
            vs_p = WORK / f"vsets_s{{SHARD_ID}}_g{{g}}.txt"
            r = subprocess.run(
                [
                    str(exe),
                    "--gpu", "0",
                    "--chains", "4",
                    "--time", "95",
                    "--seed", str(49200 + SHARD_ID * 100 + g),
                    "--in", str(in_p),
                    "--out", str(out_p),
                    "--vset", str(vs_p),
                ],
                capture_output=True,
                text=True,
            )
            print(f"--- Single-GPU pass {{g}} rc={{r.returncode}} ---", flush=True)
            for ln in r.stderr.splitlines()[-15:]:
                print(" ", ln, flush=True)

    print(f"ALL_DONE elapsed={{time.time()-t0:.1f}}s", flush=True)


if __name__ == "__main__":
    main()
'''


def load_live_progs():
    puz = pd.read_csv("data/competition/puzzles.csv").set_index("id")
    base_csv = "model/model_49/submission.csv" if Path("model/model_49/submission.csv").exists() else "model/model_48/submission.csv"
    m_df = pd.read_csv(base_csv).set_index("id")
    progs = {pid: json.loads(m_df.loc[pid, "program"]) for pid in puz.index}
    for jpath in ("other/m49_local_wins.jsonl", "other/m49_gpud2_wave1_wins.jsonl", "other/m49_gpud2_wave2_wins.jsonl"):
        if not Path(jpath).exists():
            continue
        for ln in open(jpath, "r", encoding="utf-8"):
            if not ln.strip():
                continue
            d = json.loads(ln)
            pid = d["id"]
            pr = d.get("program")
            if pid not in puz.index or not pr:
                continue
            r = puz.loc[pid]
            ok, info = validate_program(json.loads(r["starting_values"]), json.loads(r["targets"]), int(r["value_limit"]), int(r["registers"]), pr)
            if ok and info < len(progs[pid]):
                progs[pid] = pr
    return puz, progs


def select_top_320_puzzles(puz, progs):
    m46 = pd.read_csv("model/model_46/submission.csv").set_index("id")
    fams = json.loads(Path("data/external/rosswade/families.json").read_text())

    w1_g1_pids = set()
    mf = Path("other/solvers/shard_manifest.json")
    if mf.exists():
        for entry in json.loads(mf.read_text()):
            if entry.get("gpu") == 1:
                w1_g1_pids.add(entry["pid"])

    rows = []
    for pid in puz.index:
        r = puz.loc[pid]
        starts = json.loads(r["starting_values"])
        targets = json.loads(r["targets"])
        limit = int(r["value_limit"])
        regs = int(r["registers"])
        prog = progs[pid]
        ops = len(prog)
        nt = len(targets)
        max_t = max(targets)
        max_b = max_t.bit_length()
        med_b = float(np.median([t.bit_length() for t in targets]))
        headroom = limit / max_t
        m46_ops = len(json.loads(m46.loc[pid, "program"]))
        rows.append({
            "pid": pid, "fam": fams[pid], "starts": starts, "targets": targets,
            "limit": limit, "regs": regs, "prog": prog, "ops": ops, "nt": nt,
            "opt": ops / nt, "max_b": max_b, "med_b": med_b, "headroom": headroom,
            "changed_m48": (ops < m46_ops),
            "w1_g1": (pid in w1_g1_pids),
        })
    df = pd.DataFrame(rows)
    df["b_bin"] = (df["med_b"] // 6) * 6
    df["med_opt"] = df.groupby(["fam", "b_bin"])["opt"].transform("median")
    df["excess"] = (df["opt"] - df["med_opt"]) * df["nt"]

    cand = df[
        (df["ops"] >= 130)
        & (df["fam"].isin(["independent", "mixed"]) | ((df["fam"] == "shared") & (df["max_b"] >= 48)))
    ].copy()
    cand["prio"] = (
        cand["excess"]
        + np.where(cand["headroom"] >= 1.5, 4.0, 0.0)
        + 0.06 * cand["ops"]
        + np.where(cand["fam"].isin(["independent", "mixed"]), 4.0, 1.0)
        + np.where(cand["changed_m48"], 50.0, 0.0)
        + np.where(cand["w1_g1"], 50.0, 0.0)
    )
    cand = cand.sort_values("prio", ascending=False).head(320)
    return cand


def main():
    keys = load_env(".env")
    puz, progs = load_live_progs()
    print(f"Live baseline sum: {sum(len(v) for v in progs.values()):,}", flush=True)
    cand = select_top_320_puzzles(puz, progs)
    print(
        f"Selected {len(cand)} Wave-2 GPU priority puzzles (fam counts: {dict(cand['fam'].value_counts())}, "
        f"changed_m48={int(cand['changed_m48'].sum())}, w1_g1={int(cand['w1_g1'].sum())})",
        flush=True,
    )
    print("Top 12:", list(zip(cand["pid"].head(12), cand["fam"].head(12), cand["ops"].head(12), cand["prio"].round(1).head(12))), flush=True)

    bank = collections.defaultdict(list)
    if Path("other/m49_hybrids.jsonl").exists():
        for ln in open("other/m49_hybrids.jsonl", "r", encoding="utf-8"):
            if ln.strip():
                obj = json.loads(ln)
                bank[obj["id"]].append(obj["program"])
    for ln in open("other/lineage_bank.jsonl", "r", encoding="utf-8"):
        if not ln.strip():
            continue
        obj = json.loads(ln)
        pid = obj["id"]
        for lin in obj["lineages"]:
            bank[pid].append(lin["program"])

    records = cand.to_dict("records")
    Path("other/solvers/shard_manifest_w2.json").write_text(
        json.dumps([{"pid": r["pid"], "fam": r["fam"], "ops": r["ops"], "shard": i % 4, "gpu": (i // 4) % 2} for i, r in enumerate(records)], indent=2)
    )

    pushed = []
    for env_key, user, shard_id in ACCOUNTS:
        env = os.environ.copy()
        env["KAGGLE_API_TOKEN"] = keys[env_key]
        slug = f"s26-m49-w2-gpu-d2-shard-{shard_id}"
        title = f"S26 M49 W2 GPU D2 Shard {shard_id}"
        shard_recs = [records[i] for i in range(shard_id, len(records), 4)]
        g0_recs = shard_recs[0::2]
        g1_recs = shard_recs[1::2]
        print(f"\n=== Deploying {user}/{slug}: {len(g0_recs)} (g0) + {len(g1_recs)} (g1) = {len(shard_recs)} puzzles ===", flush=True)

        with tempfile.TemporaryDirectory(prefix=f"s26_m49w2_{shard_id}_") as tmp:
            tp = Path(tmp)
            ds_dir = tp / "ds"
            ds_dir.mkdir()
            shutil.copyfile("other/solvers/gpjw_engine_ts.hpp", ds_dir / "gpjw_engine_ts.hpp")
            shutil.copyfile("other/solvers/gpu_d2_triwalk_v3.cu", ds_dir / "gpu_d2_triwalk_v3.cu")

            for g, grecs in ((0, g0_recs), (1, g1_recs)):
                blocks = []
                for r in grecs:
                    pid = r["pid"]
                    base_prog = r["prog"]
                    alts = [ap for ap in bank[pid] if ap != base_prog and len(ap) <= len(base_prog) + 4][:5]
                    blocks.append(encode_p_block(pid, r["starts"], r["targets"], r["limit"], r["regs"], base_prog, alts))
                (ds_dir / f"shard_g{g}.txt").write_text("".join(blocks), encoding="utf-8")

            (ds_dir / "dataset-metadata.json").write_text(
                json.dumps({
                    "title": f"Santa 2026 M49 W2 GPU D2 Bundle ({user})",
                    "id": f"{user}/{DS_SLUG}",
                    "licenses": [{"name": "CC0-1.0"}],
                    "isPrivate": True,
                }, indent=2)
            )
            chk = subprocess.run([KBIN, "datasets", "files", f"{user}/{DS_SLUG}"], env=env, capture_output=True, text=True)
            if chk.returncode == 0:
                rd = subprocess.run([KBIN, "datasets", "version", "-p", str(ds_dir), "-m", "m49 w2 gpu d2 bundle", "--dir-mode", "zip"], env=env, capture_output=True, text=True)
            else:
                rd = subprocess.run([KBIN, "datasets", "create", "-p", str(ds_dir), "--dir-mode", "zip"], env=env, capture_output=True, text=True)
            print(f"  dataset rc={rd.returncode}: {(rd.stdout or rd.stderr).strip()[:180]}", flush=True)
            if rd.returncode != 0:
                continue

            time.sleep(20)
            kdir = tp / "k"
            kdir.mkdir()
            code_fn = f"run_m49_w2_s{shard_id}.py"
            (kdir / code_fn).write_text(build_runner_script(shard_id), encoding="utf-8")
            (kdir / "kernel-metadata.json").write_text(
                json.dumps({
                    "id": f"{user}/{slug}",
                    "title": title,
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
            rp = subprocess.run([KBIN, "kernels", "push", "-p", str(kdir)], env=env, capture_output=True, text=True)
            out_txt = (rp.stdout or "") + " " + (rp.stderr or "")
            print(f"  push {user}/{slug}: rc={rp.returncode} {out_txt.strip()[:220]}", flush=True)
            if rp.returncode == 0 and "Kernel push error" not in out_txt:
                pushed.append((env_key, f"{user}/{slug}"))

    print("\n=== Checking M49 W2 GPU D2 shard status after 25s ===", flush=True)
    time.sleep(25)
    for env_key, kref in pushed:
        env = os.environ.copy()
        env["KAGGLE_API_TOKEN"] = keys[env_key]
        rs = subprocess.run([KBIN, "kernels", "status", kref], env=env, capture_output=True, text=True)
        print(f"  {kref}: {(rs.stdout or rs.stderr).strip()}", flush=True)


if __name__ == "__main__":
    main()
