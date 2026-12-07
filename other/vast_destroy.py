import requests
from pathlib import Path
from env_loader import load_env

env = load_env("Other/.env")
key = env["VAST_AI_API_KEY"]
headers = {"Authorization": f"Bearer {key}"}

r_inst = requests.get("https://console.vast.ai/api/v0/instances/", headers=headers, timeout=15)
if r_inst.status_code == 200:
    for inst in r_inst.json().get("instances", []):
        iid = inst["id"]
        rd = requests.delete(f"https://console.vast.ai/api/v0/instances/{iid}/", headers=headers, timeout=15)
        print(f"Destroyed Vast.ai instance {iid}: {rd.status_code}")
