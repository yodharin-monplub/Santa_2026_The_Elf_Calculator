import json
import math
import pandas as pd
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Model" / "model1"))
from solver import solve_puzzle

prac = pd.read_csv("Data/competition/practice_puzzles.csv")
print("=== Practice Puzzles Analysis ===")
for fam in prac["family"].unique():
    sub = prac[prac["family"] == fam]
    steps = []
    lbs = []
    for r in sub.to_dict("records")[:10]:
        _, _, st = solve_puzzle(r)
        steps.append(st)
        lbs.append(r["lower_bound"])
    print(f"Family={fam:15s} n={len(sub):3d} | sample(10) avg_steps={sum(steps)/len(steps):.1f} vs avg_lb={sum(lbs)/len(lbs):.1f}")

print("\n=== Inspecting 1 puzzle from each family ===")
for fam in ["multiplicative", "shared", "mixed", "independent"]:
    r = prac[prac["family"] == fam].iloc[0]
    starts = json.loads(r["starting_values"])
    targets = sorted(json.loads(r["targets"]))
    print(f"\n[{fam}] id={r['id']} starts={starts} lb={r['lower_bound']} n_targets={len(targets)}")
    print("  first 5 targets:", targets[:5])
    diffs = [targets[i+1] - targets[i] for i in range(len(targets)-1)]
    print("  min diff:", min(diffs), "max diff:", max(diffs))
    gcds = [math.gcd(targets[i], targets[j]) for i in range(len(targets)) for j in range(i+1, len(targets))]
    print("  max gcd:", max(gcds) if gcds else 0, "gcds > 1000:", sum(1 for g in gcds if g > 1000))
    # Check how many targets are divisible by starting values or small primes
    div_by_start = sum(1 for t in targets if any(t % s == 0 for s in starts if s > 1))
    print("  targets divisible by a start > 1:", div_by_start)
