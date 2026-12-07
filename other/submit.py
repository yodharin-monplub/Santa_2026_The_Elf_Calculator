import os
import shutil
import subprocess
import sys
from pathlib import Path
from env_loader import load_env


def _find_kaggle():
    for cand in ["/home/ai3/.venv_santa/bin/kaggle", "/tmp/ntl-venv/bin/kaggle", shutil.which("kaggle")]:
        if cand and Path(cand).exists():
            return cand
    return "kaggle"


def submit(file_path, message):
    env = os.environ.copy()
    env["KAGGLE_API_TOKEN"] = load_env(".env")["KAGGLE_API_KEY_yodharinmonplub@actuarialtutor.org"]
    kbin = _find_kaggle()
    cmd = [kbin, "competitions", "submit", "-c", "santa-2026", "-f", file_path, "-m", message]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    print("Return code:", res.returncode)
    print("STDOUT:", res.stdout)
    if res.stderr:
        print("STDERR:", res.stderr)

    cmd2 = [kbin, "competitions", "submissions", "-c", "santa-2026"]
    res2 = subprocess.run(cmd2, env=env, capture_output=True, text=True)
    print("\nRecent submissions:")
    print(res2.stdout[:1500])


if __name__ == "__main__":
    submit(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "Automated submission")
