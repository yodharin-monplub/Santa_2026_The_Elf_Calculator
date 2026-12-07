import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, "Other")
from env_loader import load_env

KBIN = "/home/agy2/venv/bin/kaggle"
DS_SLUG = "santa-2026-m42-gpu-bundle"

ACCOUNTS = [
    ("KAGGLE_API_KEY_warinaeinwandee@actuarialtutor.org", "krittanutsomtuas", 0),
    ("KAGGLE_API_KEY_krittanutsomtung@actuarialtutor.org", "actuarialtutor", 1),
    ("KAGGLE_API_KEY_aikayui@actuarialtutor.org", "aikayui", 2),
    ("KAGGLE_API_KEY_anthonysean@actuarialtutor.org", "anthonysean", 3),
]


def build_mitm6_script(base_script: str, shard_id: int) -> str:
    # Upgrade lns_gpu_v2.py to load GPUMITM6 (exact depth-6 GPU MITM) and search kmax=5, maxc=6
    # across ALL families >= 50 ops (independent, mixed, shared, multiplicative)
    s = base_script
    s = s.replace("WALL_BUDGET = 7200.0  # 2 hours", "WALL_BUDGET = 14400.0  # 4 hours")
    # Inject gpu_mitm6 loading right after gpu_mitm2
    old_exec = '    exec(gpu_mitm_path.read_text(encoding="utf-8"), _g)\n    exec(lns_gpu_path.read_text(encoding="utf-8"), _l)\n    GPUMITM2 = _g["GPUMITM2"]'
    new_exec = (
        '    exec(gpu_mitm_path.read_text(encoding="utf-8"), _g)\n'
        '    exec(find_file("gpu_mitm6.py").read_text(encoding="utf-8"), _g)\n'
        '    exec(lns_gpu_path.read_text(encoding="utf-8"), _l)\n'
        '    GPUMITM6 = _g["GPUMITM6"]'
    )
    assert old_exec in s, "gpu_mitm2 exec block not found"
    s = s.replace(old_exec, new_exec)
    s = s.replace("eng = GPUMITM2(dev)", "eng = GPUMITM6(dev)")
    # Expand target selection to ALL families >= 50 ops, prioritized by ops/target and family
    old_order = '''    # Prioritize independent & mixed puzzles
    targets_order = [
        pid for pid in PUZ
        if families.get(pid) in ("independent", "mixed") and len(BEST[pid]) >= 100
    ]
    targets_order.sort(key=lambda k: (0 if families.get(k) == "independent" else 1, -len(BEST[k]), k))'''
    new_order = f'''    # Target ALL families >= 50 ops (independent, mixed, shared, multiplicative), sharded across 4 worker accounts
    targets_order = [
        pid for pid in PUZ
        if len(BEST[pid]) >= 50
    ]
    fam_prio = {{"mixed": 0, "independent": 1, "shared": 2, "multiplicative": 3, "small": 4}}
    targets_order.sort(key=lambda k: (fam_prio.get(families.get(k), 5), -len(BEST[k]) / max(1, len(PUZ[k]["targets"])), -len(BEST[k]), k))
    targets_order = targets_order[{shard_id}::4]'''
    assert old_order in s, "targets_order block not found"
    s = s.replace(old_order, new_order)
    # Upgrade LNS parameters: depth-6 MITM (maxc=6), kmax=5, higher plateau acceptance (0.45), 240s/puzzle
    s = s.replace("t_slice = time.time() + 180.0", "t_slice = time.time() + 240.0")
    s = s.replace(
        "nn, d = lns_iteration(p, nodes, eng, rng, kmax=4, maxshare=10, p_plateau=0.35, maxc=5)",
        "nn, d = lns_iteration(p, nodes, eng, rng, kmax=5, maxshare=12, p_plateau=0.45, maxc=6)"
    )
    s = s.replace("rng = random.Random(35000 + dev)", f"rng = random.Random(42000 + {shard_id} * 10 + dev)")
    return s


def main():
    keys = load_env("Other/.env")
    best_csv = Path("Model/model41/submission.csv")
    assert best_csv.exists(), "Model/model41/submission.csv missing"
    base_script = Path("Model/model35/lns_gpu_v2.py").read_text(encoding="utf-8")

    # Save canonical source copy into Model/model42/
    Path("Model/model42").mkdir(parents=True, exist_ok=True)
    Path("Model/model42/lns_gpu_v3_mitm6.py").write_text(build_mitm6_script(base_script, 0), encoding="utf-8")

    pushed = []
    for env_key, user, shard_id in ACCOUNTS:
        env = os.environ.copy()
        env["KAGGLE_API_TOKEN"] = keys[env_key]
        slug = f"s26-m42-gpu6-shard-{shard_id}"
        print(f"\n=== Deploying GPU MITM-6 Shard {shard_id} on {user} ===", flush=True)

        with tempfile.TemporaryDirectory(prefix=f"s26_m42_gpu6_{shard_id}_") as tmp:
            tp = Path(tmp)
            ds_dir = tp / "ds"
            ds_dir.mkdir()
            shutil.copyfile("Data/competition/puzzles.csv", ds_dir / "puzzles.csv")
            shutil.copyfile(str(best_csv), ds_dir / "best.csv")
            shutil.copyfile("Data/external/rosswade/families.json", ds_dir / "families.json")
            shutil.copyfile("Data/external/rosswade/gpu_mitm2.py", ds_dir / "gpu_mitm2.py")
            shutil.copyfile("Model/model36/gpu_mitm6.py", ds_dir / "gpu_mitm6.py")
            shutil.copyfile("Data/external/rosswade/lns_gpu.py", ds_dir / "lns_gpu.py")
            (ds_dir / "dataset-metadata.json").write_text(
                json.dumps({
                    "title": f"Santa 2026 M42 GPU MITM6 Bundle ({user})",
                    "id": f"{user}/{DS_SLUG}",
                    "licenses": [{"name": "CC0-1.0"}],
                    "isPrivate": True,
                }, indent=2)
            )
            chk = subprocess.run([KBIN, "datasets", "files", f"{user}/{DS_SLUG}"], env=env, capture_output=True, text=True)
            if chk.returncode == 0:
                rd = subprocess.run([KBIN, "datasets", "version", "-p", str(ds_dir), "-m", "m42 gpu mitm6 bundle", "--dir-mode", "zip"], env=env, capture_output=True, text=True)
            else:
                rd = subprocess.run([KBIN, "datasets", "create", "-p", str(ds_dir), "--dir-mode", "zip"], env=env, capture_output=True, text=True)
            print(f"  dataset rc={rd.returncode}: {(rd.stdout or rd.stderr).strip()[:180]}", flush=True)
            if rd.returncode != 0:
                continue

            time.sleep(15)
            kdir = tp / "k"
            kdir.mkdir()
            s = build_mitm6_script(base_script, shard_id)
            (kdir / f"lns_gpu_m42_s{shard_id}.py").write_text(s, encoding="utf-8")
            (kdir / "kernel-metadata.json").write_text(
                json.dumps({
                    "id": f"{user}/{slug}",
                    "title": f"S26 M42 GPU MITM6 Shard {shard_id}",
                    "code_file": f"lns_gpu_m42_s{shard_id}.py",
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
            print(f"  push {user}/{slug}: rc={rp.returncode} {out_txt.strip()[:200]}", flush=True)
            if rp.returncode == 0 and "Kernel push error" not in out_txt:
                pushed.append((env_key, f"{user}/{slug}"))

    print("\n=== Checking GPU MITM6 shard status after 15s ===", flush=True)
    time.sleep(15)
    for env_key, kref in pushed:
        env = os.environ.copy()
        env["KAGGLE_API_TOKEN"] = keys[env_key]
        rs = subprocess.run([KBIN, "kernels", "status", kref], env=env, capture_output=True, text=True)
        print(f"  {kref}: {(rs.stdout or rs.stderr).strip()}", flush=True)


if __name__ == "__main__":
    main()
