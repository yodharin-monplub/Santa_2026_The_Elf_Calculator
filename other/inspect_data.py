import pandas as pd
import json

for fname in ["practice_puzzles.csv", "puzzles.csv", "sample_submission.csv"]:
    df = pd.read_csv(f"Data/competition/{fname}")
    print(f"=== {fname}: shape={df.shape}, cols={list(df.columns)} ===")
    print(df.head(3).to_string())
    print()

puz = pd.read_csv("Data/competition/puzzles.csv")
n_starts = puz["starting_values"].apply(lambda s: len(json.loads(s)))
n_targets = puz["targets"].apply(lambda s: len(json.loads(s)))
max_target = puz["targets"].apply(lambda s: max(json.loads(s)))
min_target = puz["targets"].apply(lambda s: min(json.loads(s)))
print("puzzles.csv stats:")
print("  n_starts value counts:", n_starts.value_counts().to_dict())
print("  n_targets min/median/max:", n_targets.min(), n_targets.median(), n_targets.max())
print("  min_target min:", min_target.min(), "max_target max:", max_target.max())
print("  sample_submission id == puzzles id:", (pd.read_csv("Data/competition/sample_submission.csv")["id"] == puz["id"]).all())

sub = pd.read_csv("Data/competition/sample_submission.csv")
print("Sample submission program[0] len:", len(json.loads(sub["program"].iloc[0])))
print("Sample submission total steps:", sub["program"].apply(lambda s: len(json.loads(s))).sum())
