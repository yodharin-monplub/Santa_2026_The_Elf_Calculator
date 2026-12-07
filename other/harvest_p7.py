import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "Other")
from env_loader import load_env

KAGGLE_BIN = str(Path(sys.executable).parent / "kaggle")

OUTPUT_KERNELS = [
    "ozertuu/santa-2026-multi-engine-frontier-lb-128-032",
    "ishankarnick/santa-2026-frontier-programs-128-032",
    "rosswade/santa-2026-value-set-walk-proved-128-032",
    "alexchilton/rudolph-the-red-nosed-register-allocator",
    "bytetraveller/santa-2026-128051-verified-frontier",
    "hboyang/santa-2026-order-preserving-cone-lns-128063",
    "viktorbarbarich/santa-2026-value-graph-lns-in-c-128-092",
]

SOURCE_KERNELS = [
    "hboyang/santa-2026-order-preserving-cone-lns-128063",
    "viktorbarbarich/santa-2026-value-graph-lns-in-c-128-092",
    "rosswade/santa-2026-value-set-walk-proved-128-032",
    "alexchilton/rudolph-the-red-nosed-register-allocator",
]

OUT_EXTS = {".csv", ".json", ".jsonl", ".txt", ".md"}
SRC_EXTS = {".ipynb", ".py", ".cpp", ".h", ".hpp", ".sh", ".md"}


def copy_tree_filtered(src_dir: Path, dst_dir: Path, exts: set[str]) -> int:
    count = 0
    for p in sorted(src_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            rel = p.relative_to(src_dir)
            out_p = dst_dir / rel
            out_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, out_p)
            count += 1
    return count


def run_cmd(cmd, env):
    cmd = [KAGGLE_BIN if cmd[0] == "kaggle" else cmd[0]] + cmd[1:]
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=240)


def main():
    env_keys = load_env("Other/.env")
    stage = Path("/tmp/s26_p7")
    if stage.exists():
        shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True, exist_ok=True)

    # 1. Harvest completed Kaggle CPU shards on warinaeinwandee
    print("=== Harvesting Completed Kaggle Shards (krittanutsomtuas/s26-m20-shard-0..3) ===")
    env_w = os.environ.copy()
    env_w["KAGGLE_API_TOKEN"] = env_keys["KAGGLE_API_KEY_warinaeinwandee@actuarialtutor.org"]
    shard_root = Path("Other/kaggle_runs/m20_shards")
    shard_root.mkdir(parents=True, exist_ok=True)

    total_wins = 0
    total_vars = 0
    for k in range(4):
        slug = f"krittanutsomtuas/s26-m20-shard-{k}"
        tmp_d = stage / "shards" / f"shard-{k}"
        tmp_d.mkdir(parents=True, exist_ok=True)
        try:
            r = run_cmd(["kaggle", "kernels", "output", slug, "-p", str(tmp_d)], env_w)
            if r.returncode != 0:
                print(f"[WARN] {slug}: rc={r.returncode} {r.stderr.strip()[:250]}")
                continue
            dst_d = shard_root / f"shard-{k}"
            n = copy_tree_filtered(tmp_d, dst_d, OUT_EXTS)
            w_cnt = 0
            v_cnt = 0
            for wf in sorted(dst_d.rglob("wins_shard*.jsonl")):
                w_cnt += sum(1 for ln in wf.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip())
            for vf in sorted(dst_d.rglob("variants_shard*.jsonl")):
                v_cnt += sum(1 for ln in vf.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip())
            total_wins += w_cnt
            total_vars += v_cnt
            print(f"[OK] {slug} -> copied {n} files | wins={w_cnt}, variants={v_cnt}")
        except Exception as e:
            print(f"[ERR] {slug}: {e}")
    print(f"Total across 4 Kaggle shards: wins={total_wins}, variants={total_vars}")

    # 2. Download 128,032 public frontier kernel outputs
    print("\n=== Downloading 128,032 Public Frontier Outputs ===")
    env_y = os.environ.copy()
    env_y["KAGGLE_API_TOKEN"] = env_keys["KAGGLE_API_KEY_yodharinmonplub@actuarialtutor.org"]
    out_root = Path("Data/external/kernels_p7")
    out_root.mkdir(parents=True, exist_ok=True)
    for slug in OUTPUT_KERNELS:
        tag = slug.replace("/", "__")
        tmp_d = stage / "out" / tag
        tmp_d.mkdir(parents=True, exist_ok=True)
        try:
            r = run_cmd(["kaggle", "kernels", "output", slug, "-p", str(tmp_d)], env_y)
            if r.returncode != 0:
                print(f"[WARN] output {slug}: rc={r.returncode} {r.stderr.strip()[:250]}")
                continue
            n = copy_tree_filtered(tmp_d, out_root / tag, OUT_EXTS)
            print(f"[OK] output {slug} -> copied {n} files")
        except Exception as e:
            print(f"[ERR] output {slug}: {e}")

    # 3. Pull public notebook source code
    print("\n=== Pulling Public Notebook Source Code -> Other/public_ref/ ===")
    ref_root = Path("Other/public_ref")
    ref_root.mkdir(parents=True, exist_ok=True)
    for slug in SOURCE_KERNELS:
        tag = slug.replace("/", "__")
        tmp_d = stage / "src" / tag
        tmp_d.mkdir(parents=True, exist_ok=True)
        try:
            r = run_cmd(["kaggle", "kernels", "pull", slug, "-p", str(tmp_d)], env_y)
            if r.returncode != 0:
                print(f"[WARN] pull {slug}: rc={r.returncode} {r.stderr.strip()[:250]}")
                continue
            n = copy_tree_filtered(tmp_d, ref_root / tag, SRC_EXTS)
            print(f"[OK] pull {slug} -> copied {n} files")
        except Exception as e:
            print(f"[ERR] pull {slug}: {e}")


if __name__ == "__main__":
    main()
