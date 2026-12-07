import requests
from env_loader import load_env

env = load_env("Other/.env")
key = env.get("VAST_AI_API_KEY")
headers = {"Authorization": f"Bearer {key}"}

r = requests.get("https://console.vast.ai/api/v0/users/current/", headers=headers, timeout=15)
print("User status:", r.status_code)
if r.status_code == 200:
    u = r.json()
    print("Balance / credit:", u.get("credit"), "email:", u.get("email"))

# Search for cheap high-CPU-core instances (>= 32 cores, < $0.40/hr)
q = {
    "verified": {"eq": True},
    "rentable": {"eq": True},
    "cpu_cores_effective": {"gte": 32},
    "dph_total": {"lte": 0.40},
    "disk_space": {"gte": 15},
    "order": [["dph_total", "asc"]],
    "limit": 10,
}
r2 = requests.post("https://console.vast.ai/api/v0/bundles/", headers=headers, json=q, timeout=15)
print("Bundles status:", r2.status_code)
if r2.status_code == 200:
    offers = r2.json().get("offers", [])
    for o in offers[:8]:
        print(f"id={o['id']} | cpus={o.get('cpu_cores_effective')} | ram={o.get('cpu_ram',0)/1024:.0f}GB | gpu={o.get('gpu_name')} | $/hr={o.get('dph_total'):.3f} | inet_down={o.get('inet_down',0):.0f}")
