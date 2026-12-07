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
DS_SLUG = "santa-2026-m40-gpu-bundle"

ACCOUNTS = [
    ("KAGGLE_API_KEY_warinaeinwandee@actuarialtutor.org", "krittanutsomtuas", 0),
    ("KAGGLE_API_KEY_krittanutsomtung@actuarialtutor.org", "actuarialtutor", 1),
    ("KAGGLE_API_KEY_aikayui@actuarialtutor.org", "aikayui", 2),
    ("KAGGLE_API_KEY_anthonysean@actuarialtutor.org", "anthonysean", 3),
]


def main():
    keys = load_env("Other/.env")
    best_csv = Path("Model/model40/submission.csv")
    assert best_csv.exists(), "Model/model40/submission.csv missing"
    base_script = Path("Model/model35/lns_gpu_v2.py").read_text(encoding="utf-8")

    pushed = []
    for env_key, user, shard_id in ACCOUNTS:
        env = os.environ.copy()
        env["KAGGLE_API_TOKEN"] = keys[env_key]
        slug = f"s26-m40-gpu-shard-{shard_id}"
        print(f"\n=== Deploying GPU Shard {shard_id} on {user} ===", flush=True)

        with tempfile.TemporaryDirectory(prefix=f"s26_m40_gpu_{shard_id}_") as tmp:
            tp = Path(tmp)
            ds_dir = tp / "ds"
            ds_dir.mkdir()
            shutil.copyfile("Data/competition/puzzles.csv", ds_dir / "puzzles.csv")
            shutil.copyfile(str(best_csv), ds_dir / "best.csv")
            shutil.copyfile("Data/external/rosswade/families.json", ds_dir / "families.json")
            shutil.copyfile("Data/external/rosswade/gpu_mitm2.py", ds_dir / "gpu_mitm2.py")
            shutil.copyfile("Data/external/rosswade/lns_gpu.py", ds_dir / "lns_gpu.py")
            (ds_dir / "dataset-metadata.json").write_text(
                json.dumps({
                    "title": f"Santa 2026 M40 GPU Bundle ({user})",
                    "id": f"{user}/{DS_SLUG}",
                    "licenses": [{"name": "CC0-1.0"}],
                    "isPrivate": True,
                }, indent=2)
            )
            chk = subprocess.run([KBIN, "datasets", "files", f"{user}/{DS_SLUG}"], env=env, capture_output=True, text=True)
            if chk.returncode == 0:
                rd = subprocess.run([KBIN, "datasets", "version", "-p", str(ds_dir), "-m", "m40 gpu bundle", "--dir-mode", "zip"], env=env, capture_output=True, text=True)
            else:
                rd = subprocess.run([KBIN, "datasets", "create", "-p", str(ds_dir), "--dir-mode", "zip"], env=env, capture_output=True, text=True)
            print(f"  dataset rc={rd.returncode}: {(rd.stdout or rd.stderr).strip()[:180]}", flush=True)
            if rd.returncode != 0:
                continue

            time.sleep(15)
            kdir = tp / "k"
            kdir.mkdir()
            # Shard targets_order and update seed/wall budget
            s = base_script.replace("WALL_BUDGET = 7200.0  # 2 hours", "WALL_BUDGET = 10800.0  # 3 hours")
            s = s.replace(
                "targets_order.sort(key=lambda k: (0 if families.get(k) == \"independent\" else 1, -len(BEST[k]), k))",
                f"targets_order.sort(key=lambda k: (0 if families.get(k) == 'independent' else 1, -len(BEST[k]), k))\n    targets_order = targets_order[{shard_id}::4]"
            )
            s = s.replace("rng = random.Random(35000 + dev)", f"rng = random.Random(40900 + {shard_id} * 10 + dev)")
            (kdir / f"lns_gpu_m40_s{shard_id}.py").write_text(s, encoding="utf-8")
            (kdir / "kernel-metadata.json").write_text(
                json.dumps({
                    "id": f"{user}/{slug}",
                    "title": f"S26 M40 GPU Shard {shard_id}",
                    "code_file": f"lns_gpu_m40_s{shard_id}.py",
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

    print("\n=== Checking GPU shard status after 15s ===", flush=True)
    time.sleep(15)
    for env_key, kref in pushed:
        env = os.environ.copy()
        env["KAGGLE_API_TOKEN"] = keys[env_key]
        rs = subprocess.run([KBIN, "kernels", "status", kref], env=env, capture_output=True, text=True)
        print(f"  {kref}: {(rs.stdout or rs.stderr).strip()}", flush=True)


if __name__ == "__main__":
    main()
