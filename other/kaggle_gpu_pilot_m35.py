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
DS_SLUG = "santa-2026-m35-gpu-bundle"
KERNEL_SLUG = "s26-m35-gpu-lns"
KERNEL_TITLE = "S26 M35 GPU LNS"

CAND_ACCOUNTS = [
    ("KAGGLE_API_KEY_warinaeinwandee@actuarialtutor.org", "krittanutsomtuas"),
    ("KAGGLE_API_KEY_krittanutsomtung@actuarialtutor.org", "actuarialtutor"),
    ("KAGGLE_API_KEY_aikayui@actuarialtutor.org", "aikayui"),
    ("KAGGLE_API_KEY_anthonysean@actuarialtutor.org", "anthonysean"),
]


def main():
    keys = load_env("Other/.env")
    best_csv = Path("Model/model35/submission.csv")
    if not best_csv.exists():
        best_csv = Path("Model/model34/submission.csv")

    for env_key, user in CAND_ACCOUNTS:
        env = os.environ.copy()
        env["KAGGLE_API_TOKEN"] = keys[env_key]
        print(f"Trying GPU pilot on worker account {user} using {best_csv}...", flush=True)

        with tempfile.TemporaryDirectory(prefix="s26_m35_gpu_") as tmp:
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
                    "title": f"Santa 2026 M35 GPU Bundle ({user})",
                    "id": f"{user}/{DS_SLUG}",
                    "licenses": [{"name": "CC0-1.0"}],
                    "isPrivate": True,
                }, indent=2)
            )
            chk = subprocess.run([KBIN, "datasets", "files", f"{user}/{DS_SLUG}"], env=env, capture_output=True, text=True)
            if chk.returncode == 0:
                rd = subprocess.run([KBIN, "datasets", "version", "-p", str(ds_dir), "-m", "m35 gpu bundle", "--dir-mode", "zip"], env=env, capture_output=True, text=True)
            else:
                rd = subprocess.run([KBIN, "datasets", "create", "-p", str(ds_dir), "--dir-mode", "zip"], env=env, capture_output=True, text=True)
            print(f"  dataset rc={rd.returncode}: {(rd.stdout or rd.stderr).strip()[:180]}", flush=True)
            if rd.returncode != 0:
                continue

            time.sleep(15)
            kdir = tp / "k"
            kdir.mkdir()
            shutil.copyfile("Model/model35/lns_gpu_v2.py", kdir / "lns_gpu_v2.py")
            (kdir / "kernel-metadata.json").write_text(
                json.dumps({
                    "id": f"{user}/{KERNEL_SLUG}",
                    "title": KERNEL_TITLE,
                    "code_file": "lns_gpu_v2.py",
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
            print(f"  push {user}/{KERNEL_SLUG}: rc={rp.returncode} {out_txt.strip()[:200]}", flush=True)
            if rp.returncode == 0 and "Kernel push error" not in out_txt:
                time.sleep(12)
                rs = subprocess.run([KBIN, "kernels", "status", f"{user}/{KERNEL_SLUG}"], env=env, capture_output=True, text=True)
                st = (rs.stdout or rs.stderr).strip()
                print(f"  status: {st}", flush=True)
                if "ERROR" not in st and "404" not in st:
                    return
    print("WARNING: Could not launch GPU pilot on any worker account.", flush=True)


if __name__ == "__main__":
    main()
