import json
import pandas as pd
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Model" / "model6"))
from solver import solve_puzzle

prac = pd.read_csv("Data/competition/practice_puzzles.csv")
for fam in prac["family"].unique():
    sub = prac[prac["family"] == fam]
    steps = [solve_puzzle(r)[2] for r in sub.to_dict("records")[:15]]
    lbs = list(sub["lower_bound"][:15])
    print(f"Family={fam:15s} | avg_steps={sum(steps)/len(steps):6.1f} | avg_lb={sum(lbs)/len(lbs):5.1f} | ratio={sum(steps)/sum(lbs):.2f}x")
