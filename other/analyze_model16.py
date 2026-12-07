import json
import pandas as pd

puz = pd.read_csv("Data/competition/puzzles.csv")
sub = pd.read_csv("Model/model16/submission.csv")
puz["steps"] = sub["program"].apply(lambda s: len(json.loads(s)))
puz["n_targets"] = puz["targets"].apply(lambda s: len(json.loads(s)))
puz["max_t"] = puz["targets"].apply(lambda s: max(json.loads(s)))
puz["n_starts"] = puz["starting_values"].apply(lambda s: len(json.loads(s)))

print("model16 stats: sum=", puz["steps"].sum(), "mean=", puz["steps"].mean(), "median=", puz["steps"].median())
print("By max_t scale:")
print("  max_t < 1e9  (n=%d): sum=%d, mean=%.1f" % ((puz["max_t"] < 1e9).sum(), puz[puz["max_t"] < 1e9]["steps"].sum(), puz[puz["max_t"] < 1e9]["steps"].mean()))
print("  1e9..1e14    (n=%d): sum=%d, mean=%.1f" % (((puz["max_t"] >= 1e9) & (puz["max_t"] < 1e14)).sum(), puz[(puz["max_t"] >= 1e9) & (puz["max_t"] < 1e14)]["steps"].sum(), puz[(puz["max_t"] >= 1e9) & (puz["max_t"] < 1e14)]["steps"].mean()))
print("  >= 1e14      (n=%d): sum=%d, mean=%.1f" % ((puz["max_t"] >= 1e14).sum(), puz[puz["max_t"] >= 1e14]["steps"].sum(), puz[puz["max_t"] >= 1e14]["steps"].mean()))
print("\nTop 5 highest-step puzzles:")
print(puz.sort_values("steps", ascending=False)[["id", "n_starts", "n_targets", "max_t", "steps"]].head(5).to_string(index=False))
