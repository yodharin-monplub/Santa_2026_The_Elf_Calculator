import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "Other")
from env_loader import load_env

KBIN = "/home/agy2/venv/bin/kaggle"

SHARD_GROUPS = [
    ("KAGGLE_API_KEY_warinaeinwandee@actuarialtutor.org", "krittanutsomtuas", "a"),
    ("KAGGLE_API_KEY_krittanutsomtung@actuarialtutor.org", "actuarialtutor", "b"),
    ("KAGGLE_API_KEY_aikayui@actuarialtutor.org", "aikayui", "c"),
    ("KAGGLE_API_KEY_anthonysean@actuarialtutor.org", "anthonysean", "d"),
]

TARGET_AUTHORS = [
    "goodpjw2008/",
    "ozertuu/",
    "ishankarnick/",
    "eldlabl0/",
    "alexchilton/",
    "viktorbarbarich/",
    "rosswade/",
    "bytetraveller/",
    "b05204047elias/",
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
    ey = os.environ.copy()
    ey["KAGGLE_API_TOKEN"] = env_keys["KAGGLE_API_KEY_yodharinmonplub@actuarialtutor.org"]

    stage = Path("/tmp/s26_p17_dl")
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True, exist_ok=True)

    print("=== 1. Checking & Harvesting 16 Kaggle M34 Shards ===", flush=True)
    for env_key, user, grp in SHARD_GROUPS:
        ek = os.environ.copy()
        ek["KAGGLE_API_TOKEN"] = env_keys[env_key]
        for s in range(4):
            ref = f"{user}/s26-m34-{grp}-shard-{s}"
            rs = subprocess.run([KBIN, "kernels", "status", ref], env=ek, capture_output=True, text=True)
            st = (rs.stdout or rs.stderr).strip()
            print(f"  {ref}: {st}", flush=True)
            if "COMPLETE" in st:
                sd = stage / f"{grp}_{s}"
                sd.mkdir(parents=True, exist_ok=True)
                ro = subprocess.run([KBIN, "kernels", "output", ref, "-p", str(sd)], env=ek, capture_output=True, text=True)
                dst = Path(f"Other/kaggle_runs/m34_shards/{grp}-shard-{s}")
                shutil.rmtree(dst, ignore_errors=True)
                dst.mkdir(parents=True, exist_ok=True)
                if ro.returncode == 0:
                    n = copy_tree_stage(sd, dst)
                    files = sorted(p.name for p in dst.rglob("*") if p.is_file())
                    print(f"    -> pulled {n} files: {files}", flush=True)

    print("\n=== 2. Discovering & Downloading Latest Public Outputs -> Data/external/kernels_p17 ===", flush=True)
    rk = subprocess.run(
        [KBIN, "kernels", "list", "--competition", "santa-2026", "--sort-by", "dateRun", "--page-size", "20"],
        env=ey,
        capture_output=True,
        text=True,
    )
    refs = []
    seen_prefix = set()
    for ln in rk.stdout.splitlines()[2:]:
        parts = ln.split()
        if not parts:
            continue
        ref = parts[0]
        for pref in TARGET_AUTHORS:
            if ref.startswith(pref) and pref not in seen_prefix:
                seen_prefix.add(pref)
                refs.append(ref)
    for ref in refs:
        slug = ref.replace("/", "__")
        sd = stage / "out" / slug
        sd.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([KBIN, "kernels", "output", ref, "-p", str(sd)], env=ey, capture_output=True, text=True)
        dst = Path("Data/external/kernels_p17") / slug
        dst.mkdir(parents=True, exist_ok=True)
        if r.returncode == 0:
            n = copy_tree_stage(sd, dst)
            csvs = [p.name for p in dst.rglob("*.csv")]
            print(f"  OUT {ref}: {n} files (csvs={csvs})", flush=True)
        else:
            print(f"  OUT {ref}: SKIP ({r.stderr.strip()[:120]})", flush=True)


if __name__ == "__main__":
    main()
