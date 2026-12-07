import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from env_loader import load_env

env = os.environ.copy()
env["KAGGLE_API_TOKEN"] = load_env("Other/.env")["KAGGLE_API_KEY_yodharinmonplub@actuarialtutor.org"]

DATASETS = [
    ("goodpjw2008/santa-2026-dag-lns-programs", "Data/external/goodpjw2008"),
    ("ishankarnick/santa-2026-frontier-programs", "Data/external/ishankarnick"),
    ("ozertuu/santa-2026-verified-programs", "Data/external/ozertuu"),
    ("rosswade/santa-2026-elf-calculator-proved", "Data/external/rosswade"),
    ("alexchilton/santa-2026-rudolph-programs", "Data/external/alexchilton"),
    ("asteriospanoras/santa-2026-elf-programs-and-experiments", "Data/external/asteriospanoras"),
    ("georgymamarin/santa-2026-two-program-lineages", "Data/external/georgymamarin"),
    ("konbu17/santa-2026-elf-calculator-programs", "Data/external/konbu17"),
]

KERNELS = [
    "goodpjw2008/santa-2026-fresh-program-re-search-lb-128-140",
    "ishankarnick/santa-2026-frontier-programs-128-141",
    "ozertuu/santa-2026-multi-engine-frontier-lb-128-142",
    "rosswade/santa-2026-value-set-walk-proved-128-143",
    "alexchilton/rudolph-the-red-nosed-register-allocator",
    "asteriospanoras/santa-2026-early-gifts-shorter-programs",
    "avazaku/elf-calc-live-range-compactor",
    "flexonafft/s26-verified-frontier-local-program-rewrites",
    "kindasomethin/santa-2026-exact-portfolio-frontier-128173",
]


def copy_tree(src: Path, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.rglob("*"):
        if item.is_dir():
            continue
        rel = item.relative_to(src)
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(item, target)


with tempfile.TemporaryDirectory(prefix="s26_dl_") as tmp_root:
    tmp_path = Path(tmp_root)

    # Clean partial files from earlier failed mount attempt
    ext_dir = Path("Data/external")
    if ext_dir.exists():
        for p in ext_dir.rglob("*.kaggle-partial"):
            p.unlink(missing_ok=True)
        for p in ext_dir.rglob("*.zip"):
            p.unlink(missing_ok=True)

    for ds, out_dir in DATASETS:
        stage = tmp_path / "ds" / Path(out_dir).name
        stage.mkdir(parents=True, exist_ok=True)
        print(f"Downloading dataset {ds} -> {out_dir}", flush=True)
        r = subprocess.run(
            ["kaggle", "datasets", "download", "-d", ds, "-p", str(stage), "--unzip"],
            env=env,
            capture_output=True,
            text=True,
        )
        print("  rc=", r.returncode, (r.stdout or "").strip()[:200], flush=True)
        if r.returncode != 0:
            # Check if zip landed anyway
            for zf in stage.glob("*.zip"):
                with zipfile.ZipFile(zf, "r") as z:
                    z.extractall(stage)
                zf.unlink()
            if r.stderr:
                print("  STDERR:", r.stderr.strip()[:300], flush=True)
        copy_tree(stage, Path(out_dir))

    for kref in KERNELS:
        slug = kref.split("/")[1]
        stage = tmp_path / "kn" / slug
        stage.mkdir(parents=True, exist_ok=True)
        out_dir = Path("Data/external/kernels") / slug
        print(f"Downloading kernel output {kref} -> {out_dir}", flush=True)
        r = subprocess.run(
            ["kaggle", "kernels", "output", kref, "-p", str(stage)],
            env=env,
            capture_output=True,
            text=True,
        )
        print("  rc=", r.returncode, (r.stdout or "").strip()[:200], flush=True)
        if r.returncode != 0 and r.stderr:
            print("  STDERR:", r.stderr.strip()[:300], flush=True)
        copy_tree(stage, out_dir)
