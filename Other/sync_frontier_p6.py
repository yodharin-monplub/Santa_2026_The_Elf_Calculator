import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "Other")
from env_loader import load_env

OUTPUT_KERNELS = [
    "ozertuu/santa-2026-multi-engine-frontier-lb-128-117",
    "goodpjw2008/santa-2026-fresh-program-re-search-lb-128-119",
    "ishankarnick/santa-2026-frontier-programs-128-120",
    "rosswade/santa-2026-value-set-walk-proved-128-128",
    "b05204047elias/santa-2026-value-dag-tutorial-128-117",
]

SOURCE_KERNELS = [
    "komurase/santa-2026-shared-intermediate-values",
    "johntaylorai/santa-2026-gpu-io",
    "avazaku/elf-calc-live-range-compactor",
    "ozertuu/santa-2026-multi-engine-frontier-lb-128-117",
    "atakanaldemir/santa-2026-joint-recipes-for-large-puzzles",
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


KAGGLE_BIN = str(Path(sys.executable).parent / "kaggle")

def run_cmd(cmd, env):
    cmd = [KAGGLE_BIN if cmd[0] == "kaggle" else cmd[0]] + cmd[1:]
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)


def main():
    env = os.environ.copy()
    env["KAGGLE_API_TOKEN"] = load_env("Other/.env")["KAGGLE_API_KEY_yodharinmonplub@actuarialtutor.org"]

    stage = Path("/tmp/s26_sync")
    if stage.exists():
        shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True, exist_ok=True)

    print("=== Downloading Kernel Outputs (128,117 frontier) ===")
    out_root = Path("Data/external/kernels_p6")
    out_root.mkdir(parents=True, exist_ok=True)
    for slug in OUTPUT_KERNELS:
        tag = slug.replace("/", "__")
        tmp_d = stage / "out" / tag
        tmp_d.mkdir(parents=True, exist_ok=True)
        try:
            r = run_cmd(["kaggle", "kernels", "output", slug, "-p", str(tmp_d)], env)
            if r.returncode != 0:
                print(f"[WARN] output {slug}: rc={r.returncode} {r.stderr.strip()[:250]}")
                continue
            n = copy_tree_filtered(tmp_d, out_root / tag, OUT_EXTS)
            print(f"[OK] output {slug} -> copied {n} files to {out_root / tag}")
        except Exception as e:
            print(f"[ERR] output {slug}: {e}")

    print("\n=== Pulling Kernel Source Code -> Other/public_ref/ ===")
    ref_root = Path("Other/public_ref")
    ref_root.mkdir(parents=True, exist_ok=True)
    for slug in SOURCE_KERNELS:
        tag = slug.replace("/", "__")
        tmp_d = stage / "src" / tag
        tmp_d.mkdir(parents=True, exist_ok=True)
        try:
            r = run_cmd(["kaggle", "kernels", "pull", slug, "-p", str(tmp_d)], env)
            if r.returncode != 0:
                print(f"[WARN] pull {slug}: rc={r.returncode} {r.stderr.strip()[:250]}")
                continue
            n = copy_tree_filtered(tmp_d, ref_root / tag, SRC_EXTS)
            print(f"[OK] pull {slug} -> copied {n} files to {ref_root / tag}")
        except Exception as e:
            print(f"[ERR] pull {slug}: {e}")


if __name__ == "__main__":
    main()
