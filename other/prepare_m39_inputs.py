import json
import pandas as pd
m38 = pd.read_csv("Model/model38/submission.csv").set_index("id")["program"]
m39 = pd.read_csv("Model/model39/submission.csv").set_index("id")["program"]
changed = [pid for pid in m39.index if m39[pid] != m38[pid]]
changed.sort(key=lambda p: -len(json.loads(m39[p])))
json.dump({"ids": changed}, open("Other/m39_fresh_ids.json", "w"))
print(f"m39 fresh ids: {len(changed)}")
