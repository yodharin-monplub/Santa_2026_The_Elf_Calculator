import json
import pandas as pd

prac = pd.read_csv("Data/competition/practice_puzzles.csv")
for idx in [0, 1, 3, 4]:
    r = prac.iloc[idx]
    starts = json.loads(r["starting_values"])
    targets = sorted(json.loads(r["targets"]))
    vlim = int(r["value_limit"])
    print(f"\n=== {r['id']} ({r['family']}, lb={r['lower_bound']}) starts={starts} ===")
    # Check 1-step, 2-step, 3-step reachable values (only keeping a beam)
    # Specifically, for target[0] and target[-1], how close can we get?
    # Let's do 2-step exact set from starts (+ 1)
    s0 = set(starts) | {1}
    s1 = set(s0)
    for a in s0:
        for b in s0:
            if a + b <= vlim: s1.add(a + b)
            if a > b: s1.add(a - b)
            if a * b <= vlim: s1.add(a * b)
            if b > 0 and a % b == 0: s1.add(a // b)
    print(f"  |s1| = {len(s1)}, hits in s1 = {sum(1 for t in targets if t in s1)}")
    # Check if any target t = a * b + c or a * b - c with a in s1, b in s1, c in s1
    # Or check t % a for a in s1!
    for t in targets[:3]:
        best_r = min((min(t % a, a - (t % a)), a) for a in s1 if a >= 2)
        print(f"  target {t}: best (rem, div) in s1 = {best_r}")
