import json, math
import pandas as pd

prac = pd.read_csv("Data/competition/practice_puzzles.csv")
for idx in [0, 1, 3, 4]:
    r = prac.iloc[idx]
    starts = json.loads(r["starting_values"])
    targets = sorted(json.loads(r["targets"]))
    print(f"\n=== {r['id']} ({r['family']}, starts={starts}) ===")
    for t in targets[:4]:
        # Check small prime factors
        x = t
        facs = []
        for p in [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]:
            while x % p == 0:
                facs.append(p)
                x //= p
        print(f"  t={t} | small_facs={facs} | rem={x}")
