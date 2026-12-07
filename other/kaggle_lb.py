import os, subprocess
from env_loader import load_env

env = os.environ.copy()
env["KAGGLE_API_TOKEN"] = load_env("Other/.env")["KAGGLE_API_KEY_yodharinmonplub@actuarialtutor.org"]
res = subprocess.run(["kaggle", "competitions", "leaderboard", "santa-2026", "--show"], env=env, capture_output=True, text=True)
print(res.stdout[:3000])
if res.stderr:
    print("STDERR:", res.stderr[:500])
