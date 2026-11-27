import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "Other")
from env_loader import load_env

KBIN = "/home/agy2/venv/bin/kaggle"

OUTPUT_KERNELS = [
    "ozertuu/santa-2026-multi-engine-frontier-lb-127-442",
    "goodpjw2008/santa-2026-triwalk-live-annealing-lb-127-442",
    "ishankarnick/santa-2026-frontier-programs-127-442",
    "viktorbarbarich/santa-2026-value-graph-lns-in-c-127-512",
    "rosswade/santa-2026-spare-value-annealing-127-799",
    "alexchilton/rudolph-the-red-nosed-register-allocator",
    "bytetraveller/santa-2026-127466-verified-frontier",
    "b05204047elias/santa-2026-division-overflow-physics-127-469",
]

PULL_KERNELS = [
    "goodpjw2008/santa-2026-triwalk-live-annealing-lb-127-442",
    "viktorbarbarich/santa-2026-value-graph-lns-in-c-127-512",
    "rosswade/santa-2026-spare-value-annealing-127-799",
    "b05204047elias/santa-2026-division-overflow-physics-127-469",
    "eldlabl0/elf-calculato-structural-analysis",
    "alexchilton/rudolph-the-red-nosed-register-allocator",
    "avazaku/elf-calc-live-range-compactor",
    "ozertuu/santa-2026-multi-engine-frontier-lb-127-442",
]


def copy_tree_stage(src: Path, dst: Path):
    cnt = 0
    for p in src.rglob("*"):
        if p.is_file():
            tgt = dst / p.relative_to(src)
            tgt.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, tgt)
            cnt += 1
    return cnt


def main():
    env_keys = load_env("Other/.env")
    ew = os.environ.copy()
    ew["KAGGLE_API_TOKEN"] = env_keys["KAGGLE_API_KEY_warinaeinwandee@actuarialtutor.org"]
    ey = os.environ.copy()
    ey["KAGGLE_API_TOKEN"] = env_keys["KAGGLE_API_KEY_yodharinmonplub@actuarialtutor.org"]

    stage = Path("/tmp/s26_p16_dl")
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True, exist_ok=True)

    print("=== 1. Harvesting 4 Kaggle shards (krittanutsomtuas/s26-m20-shard-0..3) ===", flush=True)
    for i in range(4):
        ref = f"krittanutsomtuas/s26-m20-shard-{i}"
        sd = stage / f"shard_{i}"
        sd.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([KBIN, "kernels", "output", ref, "-p", str(sd)], env=ew, capture_output=True, text=True)
        dst = Path(f"Other/kaggle_runs/m31_shards/shard-{i}")
        shutil.rmtree(dst, ignore_errors=True)
        dst.mkdir(parents=True, exist_ok=True)
        if r.returncode == 0:
            n = copy_tree_stage(sd, dst)
            files = sorted(p.name for p in dst.rglob("*") if p.is_file())
            print(f"  shard-{i}: OK ({n} files: {files})", flush=True)
        else:
            print(f"  shard-{i}: ERR rc={r.returncode} {r.stderr.strip()[:200]}", flush=True)

    print("\n=== 2. Downloading overnight public kernel outputs -> Data/external/kernels_p16 ===", flush=True)
    for ref in OUTPUT_KERNELS:
        slug = ref.replace("/", "__")
        sd = stage / "out" / slug
        sd.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([KBIN, "kernels", "output", ref, "-p", str(sd)], env=ey, capture_output=True, text=True)
        dst = Path("Data/external/kernels_p16") / slug
        dst.mkdir(parents=True, exist_ok=True)
        if r.returncode == 0:
            n = copy_tree_stage(sd, dst)
            csvs = [p.name for p in dst.rglob("*.csv")]
            print(f"  OUT {ref}: {n} files (csvs={csvs})", flush=True)
        else:
            print(f"  OUT {ref}: SKIP/ERR ({r.stderr.strip()[:160]})", flush=True)

    print("\n=== 3. Pulling overnight kernel source notebooks -> Data/external/kernels_p16 ===", flush=True)
    for ref in PULL_KERNELS:
        slug = ref.replace("/", "__")
        sd = stage / "src" / slug
        sd.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([KBIN, "kernels", "pull", ref, "-p", str(sd), "-m"], env=ey, capture_output=True, text=True)
        dst = Path("Data/external/kernels_p16") / slug / "_source"
        dst.mkdir(parents=True, exist_ok=True)
        if r.returncode == 0:
            n = copy_tree_stage(sd, dst)
            files = sorted(p.name for p in dst.rglob("*") if p.is_file())
            print(f"  SRC {ref}: {n} files ({files})", flush=True)
        else:
            print(f"  SRC {ref}: SKIP/ERR ({r.stderr.strip()[:160]})", flush=True)


if __name__ == "__main__":
    main()
