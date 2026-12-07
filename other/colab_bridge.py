import argparse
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

import pandas as pd

sys.path.insert(0, "other")
from env_loader import load_env
from push_gpu_shard4 import select_80_shard4_puzzles
from validator import validate_program

KBIN = "/home/ai3/.venv_santa/bin/kaggle"
USER = "anthonysean"
ENV_KEY = "KAGGLE_API_KEY_anthonysean@actuarialtutor.org"
QUEUE_SLUG = "santa-2026-colab-queue"


def krun(args, env, timeout=240):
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


def load_live_best():
    puz = pd.read_csv("data/competition/puzzles.csv").set_index("id")
    base_csv = "model/model_49/submission.csv" if Path("model/model_49/submission.csv").exists() else "model/model_48/submission.csv"
    df_b = pd.read_csv(base_csv).set_index("id")
    progs = {pid: json.loads(df_b.loc[pid, "program"]) for pid in puz.index}

    for jpath in (
        "other/m49_gpud2_wave1_wins.jsonl",
        "other/m49_gpud2_wave2_wins.jsonl",
        "other/m49_local_wins.jsonl",
        "other/colab_wins.jsonl",
    ):
        if not Path(jpath).exists():
            continue
        for ln in open(jpath, "r", encoding="utf-8"):
            if not ln.strip():
                continue
            try:
                d = json.loads(ln)
            except Exception:
                continue
            pid, pr = d.get("id"), d.get("program")
            if pid not in puz.index or not pr:
                continue
            r = puz.loc[pid]
            ok, info = validate_program(
                json.loads(r["starting_values"]),
                json.loads(r["targets"]),
                int(r["value_limit"]),
                int(r["registers"]),
                pr,
            )
            if ok and info < len(progs[pid]):
                progs[pid] = pr
    return puz, df_b, progs


def push_queue():
    keys = load_env(".env")
    env = os.environ.copy()
    env["KAGGLE_API_TOKEN"] = keys[ENV_KEY]

    puz, df_b, progs = load_live_best()
    fams = json.loads(Path("data/external/rosswade/families.json").read_text())
    best_tot = sum(len(v) for v in progs.values())
    print(f"Building Colab queue from live best={best_tot:,}...", flush=True)

    # Order 320 priority puzzles: Shard 1 (0..79) -> Shard 4 (80..159) -> Shard 0 & 2 (160..319)
    ordered = []
    seen_p = set()

    def add_pid(pid, bucket):
        if pid in puz.index and pid not in seen_p:
            seen_p.add(pid)
            ordered.append({"id": pid, "fam": fams[pid], "ops": len(progs[pid]), "bucket": bucket})

    w2_mf = Path("other/solvers/shard_manifest_w2.json")
    w2_entries = json.loads(w2_mf.read_text()) if w2_mf.exists() else []
    for m in w2_entries:
        if m.get("shard") == 1:
            add_pid(m["pid"], "shard1")
    for pid in select_80_shard4_puzzles(puz, progs):
        add_pid(pid, "shard4")
    for m in w2_entries:
        if m.get("shard") in (0, 2):
            add_pid(m["pid"], f"shard{m['shard']}")

    # Top up to 320 if needed with highest ops independent/mixed/shared
    if len(ordered) < 320:
        rest = sorted(
            [pid for pid in puz.index if pid not in seen_p and fams[pid] in ("independent", "mixed", "shared")],
            key=lambda pid: -len(progs[pid]),
        )
        for pid in rest[: 320 - len(ordered)]:
            add_pid(pid, "extra")

    print(f"Ordered {len(ordered)} priority puzzles (buckets: {dict(collections.Counter(x['bucket'] for x in ordered))})", flush=True)

    with tempfile.TemporaryDirectory(prefix="s26_colab_q_") as tmp:
        btp = Path(tmp)
        best_out = df_b.copy()
        for pid, pr in progs.items():
            best_out.loc[pid, "program"] = json.dumps(pr, separators=(",", ":"))
        best_out.reset_index().to_csv(btp / "best.csv", index=False)

        shutil.copyfile("data/competition/puzzles.csv", btp / "puzzles.csv")
        shutil.copyfile("data/external/rosswade/families.json", btp / "families.json")
        shutil.copyfile("other/solvers/gpjw_engine_ts.hpp", btp / "gpjw_engine_ts.hpp")
        shutil.copyfile("other/solvers/gpu_d2_triwalk_v3.cu", btp / "gpu_d2_triwalk_v3.cu")
        shutil.copyfile("other/solvers/triwalk_v8.cpp", btp / "triwalk_v8.cpp")
        shutil.copyfile("data/external/datasets_dec6/sefacicek46_hyperwalk/hyperwalk.cpp", btp / "hyperwalk.cpp")
        shutil.copyfile("data/external/datasets_dec6/sefacicek46_hyperwalk/rb_wrs.cpp", btp / "rb_wrs.cpp")
        for fn in Path("data/external/datasets_dec6/goodpjw2008_dag_lns/wangjakie_strategies").iterdir():
            if fn.suffix in (".cpp", ".inc"):
                shutil.copyfile(fn, btp / fn.name)

        # Compact seeds_bank.jsonl: hybrids + up to 6 diverse excess<=3 lineages per puzzle
        seen_s = {pid: {json.dumps(progs[pid], separators=(",", ":"))} for pid in puz.index}
        cand = collections.defaultdict(list)
        if Path("other/m49_hybrids.jsonl").exists():
            for ln in open("other/m49_hybrids.jsonl", "r", encoding="utf-8"):
                if not ln.strip():
                    continue
                d = json.loads(ln)
                pid, pr = d["id"], d["program"]
                ks = json.dumps(pr, separators=(",", ":"))
                if ks not in seen_s[pid] and len(pr) <= len(progs[pid]) + 3:
                    seen_s[pid].add(ks)
                    cand[pid].append((len(pr) - len(progs[pid]) - 2, True, pr))
        if Path("other/lineage_bank.jsonl").exists():
            for ln in open("other/lineage_bank.jsonl", "r", encoding="utf-8"):
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                pid = obj["id"]
                Lb = len(progs[pid])
                for lin in obj["lineages"]:
                    pr = lin["program"]
                    if len(pr) <= Lb + 3:
                        ks = json.dumps(pr, separators=(",", ":"))
                        if ks not in seen_s[pid]:
                            seen_s[pid].add(ks)
                            cand[pid].append((len(pr) - Lb, False, pr))
        n_lin = 0
        with open(btp / "seeds_bank.jsonl", "w", encoding="utf-8") as sf:
            for pid in puz.index:
                cand[pid].sort(key=lambda x: x[0])
                for _, is_hyb, pr in cand[pid][:6]:
                    sf.write(json.dumps({"id": pid, "hybrid": is_hyb, "program": pr}, separators=(",", ":")) + "\n")
                    n_lin += 1

        manifest = {"version": int(time.time()), "best_total": best_tot, "puzzles": ordered}
        (btp / "colab_manifest.json").write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")

        up_dir = Path(tempfile.mkdtemp(prefix="s26_colab_up_"))
        try:
            tgz = up_dir / "bundle.tar.gz"
            with tarfile.open(tgz, "w:gz") as tf:
                for fp in sorted(btp.iterdir()):
                    if fp.is_file():
                        tf.add(fp, arcname=fp.name)
            (up_dir / "dataset-metadata.json").write_text(
                json.dumps({
                    "title": "S26 Colab Queue",
                    "id": f"{USER}/{QUEUE_SLUG}",
                    "licenses": [{"name": "CC0-1.0"}],
                    "isPrivate": True,
                }, indent=2),
                encoding="utf-8",
            )
            print(f"Prepared bundle ({n_lin} lineages, {tgz.stat().st_size/1e6:.2f} MB single tar.gz). Uploading to {USER}/{QUEUE_SLUG}...", flush=True)
            chk = krun([KBIN, "datasets", "files", f"{USER}/{QUEUE_SLUG}"], env, timeout=60)
            if chk.returncode == 0:
                rd = krun([KBIN, "datasets", "version", "-p", str(up_dir), "-m", f"queue tot={best_tot}", "--dir-mode", "zip"], env, timeout=300)
            else:
                rd = krun([KBIN, "datasets", "create", "-p", str(up_dir), "--dir-mode", "zip"], env, timeout=300)
            print(f"Upload rc={rd.returncode}: {(rd.stdout or rd.stderr).strip()[:300]}", flush=True)
            if rd.returncode != 0:
                sys.exit(rd.returncode)
        finally:
            shutil.rmtree(up_dir, ignore_errors=True)


def pull_results():
    keys = load_env(".env")
    env = os.environ.copy()
    env["KAGGLE_API_TOKEN"] = keys[ENV_KEY]

    puz, _, progs = load_live_best()
    base_tot = sum(len(v) for v in progs.values())
    seen_alts = set()
    if Path("other/m49_local_alts.jsonl").exists():
        for ln in open("other/m49_local_alts.jsonl", "r", encoding="utf-8"):
            if ln.strip():
                try:
                    d = json.loads(ln)
                    seen_alts.add((d["id"], json.dumps(d["program"], separators=(",", ":"))))
                except Exception:
                    pass

    total_new_wins = 0
    total_saved = 0
    total_new_alts = 0

    for wid in range(4):
        ds_ref = f"{USER}/santa-2026-colab-results-w{wid}"
        chk = krun([KBIN, "datasets", "files", ds_ref], env, timeout=45)
        if chk.returncode != 0:
            continue

        tmp_dir = Path(f"/tmp/colab_pull_w{wid}")
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        rd = krun([KBIN, "datasets", "download", ds_ref, "-p", str(tmp_dir), "--unzip"], env, timeout=180)
        if rd.returncode != 0:
            print(f"Worker w{wid}: download failed rc={rd.returncode}", flush=True)
            continue

        hb_p = next(tmp_dir.rglob(f"heartbeat_w{wid}.json"), None)
        if hb_p:
            hb = json.loads(hb_p.read_text())
            print(f"[Worker w{wid}] gpu={hb.get('gpu_name')} solved={hb.get('solved')} wins={hb.get('wins')} saved={hb.get('saved')} updated={hb.get('updated_at')}", flush=True)

        local_copy = Path(f"other/kaggle_runs/colab_w{wid}")
        local_copy.mkdir(parents=True, exist_ok=True)
        for fp in tmp_dir.rglob("*"):
            if fp.is_file():
                shutil.copyfile(fp, local_copy / fp.name)

        def offer(pid, pr, tag):
            nonlocal total_new_wins, total_saved, total_new_alts
            if pid not in puz.index or not isinstance(pr, list):
                return
            r = puz.loc[pid]
            ok, info = validate_program(json.loads(r["starting_values"]), json.loads(r["targets"]), int(r["value_limit"]), int(r["registers"]), pr)
            if not ok:
                return
            if info < len(progs[pid]):
                gain = len(progs[pid]) - info
                print(f"  >>> [COLAB w{wid} WIN -{gain}] {pid}: {len(progs[pid])} -> {info} ({tag})", flush=True)
                rec = json.dumps({"id": pid, "old": len(progs[pid]), "len": info, "tag": tag, "program": pr}, separators=(",", ":")) + "\n"
                with open("other/colab_wins.jsonl", "a", encoding="utf-8") as cw, open("other/m49_local_wins.jsonl", "a", encoding="utf-8") as lw:
                    cw.write(rec)
                    lw.write(rec)
                progs[pid] = pr
                total_new_wins += 1
                total_saved += gain
            elif info <= len(progs[pid]) + 2:
                ks = json.dumps(pr, separators=(",", ":"))
                if (pid, ks) not in seen_alts:
                    seen_alts.add((pid, ks))
                    with open("other/m49_local_alts.jsonl", "a", encoding="utf-8") as af:
                        af.write(json.dumps({"id": pid, "len": info, "program": pr}, separators=(",", ":")) + "\n")
                    total_new_alts += 1

        for jf in tmp_dir.rglob("wins_w*.jsonl"):
            for ln in jf.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    d = json.loads(ln)
                    offer(d["id"], d["program"], d.get("tag", f"colab_w{wid}"))

        for rf in list(tmp_dir.rglob("wins_w*.txt")) + list(tmp_dir.rglob("vsets_w*.txt")):
            lines = rf.read_text(encoding="utf-8", errors="replace").splitlines()
            k = 0
            while k < len(lines):
                toks = lines[k].split()
                if len(toks) >= 3 and toks[0] in ("R", "A"):
                    pid = toks[1]
                    n = int(toks[3]) if toks[0] == "R" else int(toks[2])
                    pr = [[l.split()[0], int(l.split()[1]), int(l.split()[2]), int(l.split()[3])] for l in lines[k + 1 : k + 1 + n]]
                    if len(pr) == n:
                        offer(pid, pr, f"colab_w{wid}_{toks[0]}")
                    k += n + 1
                else:
                    k += 1

        for af in tmp_dir.rglob("alts_w*.jsonl"):
            for ln in af.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    d = json.loads(ln)
                    offer(d["id"], d["program"], f"colab_w{wid}_alt")

    print(f"Pull complete: new_wins={total_new_wins} (-{total_saved} ops, live_total={base_tot - total_saved:,}), new_alts={total_new_alts}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["push-queue", "pull-results"])
    args = ap.parse_args()
    if args.cmd == "push-queue":
        push_queue()
    else:
        pull_results()


if __name__ == "__main__":
    main()
