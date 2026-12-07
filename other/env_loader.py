from pathlib import Path


def load_env(path=".env"):
    env = {}
    p = Path(path)
    if not p.exists():
        # Fall back to workspace root .env
        p = Path(__file__).resolve().parent.parent / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env
