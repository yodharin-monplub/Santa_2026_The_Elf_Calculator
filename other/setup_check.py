import os
from pathlib import Path

env_path = Path("Other/.env")
env = {}
if env_path.exists():
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip().strip('"').strip("'")
        env[k.strip()] = v
        print(f"ENV {k.strip()}: len={len(v)}, prefix={v[:5]}..., has_colon={':' in v}, is_json={v.startswith('{')}")
else:
    print("Other/.env not found!")

for pkg in ["numpy", "pandas", "ortools", "numba", "scipy", "requests", "dotenv", "discord"]:
    try:
        __import__(pkg)
        print(f"PKG {pkg}: installed")
    except ImportError:
        print(f"PKG {pkg}: NOT installed")
