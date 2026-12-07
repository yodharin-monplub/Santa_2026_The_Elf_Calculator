import time
import requests
from pathlib import Path
from env_loader import load_env

env = load_env("Other/.env")
key = env["VAST_AI_API_KEY"]
headers = {"Authorization": f"Bearer {key}"}

# 1. Ensure SSH key is registered
pub_path = Path.home() / ".ssh" / "id_rsa.pub"
if not pub_path.exists():
    pub_path = Path.home() / ".ssh" / "id_ed25519.pub"
pub_key = pub_path.read_text().strip()
r_keys = requests.get("https://console.vast.ai/api/v0/ssh/", headers=headers, timeout=15)
existing = [k.get("public_key", "").strip() for k in r_keys.json()] if r_keys.status_code == 200 and isinstance(r_keys.json(), list) else []
if pub_key not in existing:
    rk = requests.post("https://console.vast.ai/api/v0/ssh/", headers=headers, json={"ssh_key": pub_key}, timeout=15)
    print("Added SSH key:", rk.status_code)

# 2. Check if we already have a running instance
r_inst = requests.get("https://console.vast.ai/api/v0/instances/", headers=headers, timeout=15)
instances = r_inst.json().get("instances", []) if r_inst.status_code == 200 else []
inst_id = None
for inst in instances:
    if inst.get("intended_status") == "running":
        inst_id = inst["id"]
        print("Reusing existing running instance:", inst_id)
        break

if inst_id is None:
    q = {
        "verified": {"eq": True},
        "rentable": {"eq": True},
        "cpu_cores_effective": {"gte": 32},
        "dph_total": {"lte": 0.30},
        "disk_space": {"gte": 15},
        "order": [["cpu_cores_effective", "desc"], ["dph_total", "asc"]],
        "limit": 10,
    }
    offers = requests.post("https://console.vast.ai/api/v0/bundles/", headers=headers, json=q, timeout=15).json().get("offers", [])
    if not offers:
        raise RuntimeError("No Vast.ai offers found!")
    for o in offers[:5]:
        print(f"Trying offer id={o['id']} cpus={o.get('cpu_cores_effective')} $/hr={o.get('dph_total'):.3f}")
        rc = requests.put(
            f"https://console.vast.ai/api/v0/asks/{o['id']}/",
            headers=headers,
            json={"client_id": "me", "image": "ubuntu:22.04", "disk": 15, "onstart": "apt-get update && apt-get install -y g++"},
            timeout=15,
        )
        print("Create status:", rc.status_code, rc.text[:200])
        if rc.status_code == 200 and rc.json().get("success"):
            inst_id = rc.json()["new_contract"]
            break

if inst_id is None:
    raise RuntimeError("Failed to rent Vast.ai instance")

# 3. Wait for running + SSH ready
for _ in range(40):
    ri = requests.get(f"https://console.vast.ai/api/v0/instances/{inst_id}/", headers=headers, timeout=15).json()
    inst = ri.get("instances", ri)
    st = inst.get("actual_status")
    host = inst.get("ssh_host")
    port = inst.get("ssh_port")
    print(f"Instance {inst_id}: status={st} ssh={host}:{port}", flush=True)
    if st == "running" and host and port:
        Path("Other/vast_instance.txt").write_text(f"{inst_id}\n{host}\n{port}\n", encoding="utf-8")
        break
    time.sleep(5)
