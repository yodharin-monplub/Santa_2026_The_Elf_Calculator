import os
import subprocess
import zipfile
from pathlib import Path
from env_loader import load_env

def get_kaggle_env(key_name="KAGGLE_API_KEY_yodharinmonplub@actuarialtutor.org"):
    env = os.environ.copy()
    custom = load_env("Other/.env")
    token = custom.get(key_name)
    if not token:
        raise ValueError(f"Missing {key_name} in Other/.env")
    env["KAGGLE_API_TOKEN"] = token
    return env

if __name__ == "__main__":
    env = get_kaggle_env()
    out_dir = Path("Data/competition")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["kaggle", "competitions", "download", "-c", "santa-2026", "-p", str(out_dir)]
    print("Running:", " ".join(cmd))
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    print("Return code:", res.returncode)
    print("STDOUT:", res.stdout)
    print("STDERR:", res.stderr)
    zip_path = out_dir / "santa-2026.zip"
    if zip_path.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(out_dir)
        zip_path.unlink()
        print("Extracted and removed zip. Files:", [p.name for p in out_dir.iterdir()])
