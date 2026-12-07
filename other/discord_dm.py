import requests
import sys
from env_loader import load_env

env = load_env(".env")
token = env.get("Discord_BOT")
headers = {"Authorization": f"Bot {token}", "Content-Type": "application/json"}

def find_user_id(username="yodharin"):
    # Check existing DM channels
    r = requests.get("https://discord.com/api/v10/users/@me/channels", headers=headers, timeout=10)
    if r.status_code == 200:
        for ch in r.json():
            for u in ch.get("recipients", []):
                if u.get("username") == username:
                    return u["id"], ch["id"]
    # Check guilds
    r = requests.get("https://discord.com/api/v10/users/@me/guilds", headers=headers, timeout=10)
    if r.status_code == 200:
        for g in r.json():
            gid = g["id"]
            rm = requests.get(f"https://discord.com/api/v10/guilds/{gid}/members/search?query={username}&limit=5", headers=headers, timeout=10)
            if rm.status_code == 200:
                for m in rm.json():
                    u = m.get("user", {})
                    if u.get("username") == username:
                        return u["id"], None
    return None, None

def send_dm(message, username="yodharin"):
    uid, ch_id = find_user_id(username)
    if not uid:
        print(f"Could not find Discord user '{username}' in DMs or shared guilds.")
        return False
    if not ch_id:
        rc = requests.post("https://discord.com/api/v10/users/@me/channels", headers=headers, json={"recipient_id": uid}, timeout=10)
        if rc.status_code not in (200, 201):
            print("Failed to create DM channel:", rc.status_code, rc.text)
            return False
        ch_id = rc.json()["id"]
    rm = requests.post(f"https://discord.com/api/v10/channels/{ch_id}/messages", headers=headers, json={"content": message[:1990]}, timeout=10)
    print("DM send status:", rm.status_code)
    return rm.status_code in (200, 201)

def read_recent_dms(username="yodharin", limit=5):
    uid, ch_id = find_user_id(username)
    if not uid:
        print("User not found.")
        return []
    if not ch_id:
        rc = requests.post("https://discord.com/api/v10/users/@me/channels", headers=headers, json={"recipient_id": uid}, timeout=10)
        if rc.status_code not in (200, 201):
            print("No DM channel found.")
            return []
        ch_id = rc.json()["id"]
    r = requests.get(f"https://discord.com/api/v10/channels/{ch_id}/messages?limit={limit}", headers=headers, timeout=10)
    if r.status_code == 200:
        msgs = r.json()
        for m in reversed(msgs):
            print(f"[{m['timestamp']}] {m['author']['username']}: {m['content']}")
        return msgs
    return []

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "read":
        read_recent_dms()
    elif len(sys.argv) > 1:
        send_dm(" ".join(sys.argv[1:]))
    else:
        uid, ch_id = find_user_id()
        print("Found user:", uid, "DM channel:", ch_id)
