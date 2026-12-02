Model 46 - Evening Harvest (kernels_p29 + M46 GPU Bank Shards 0 & 2: 125,250 -> 125,246, Kaggle LB verified ref 59257034)

Method:
- Model/model46/merge_p30.py merges Model 45 (125,250), Data/external/kernels_p29/
  (public frontier 125,251), completed Kaggle M46 GPU Bank shards 0 & 2, and
  Other/lineage_bank.jsonl (avg 8.93 lineages/puzzle, 998/1000 with >=2).
- Note: Kaggle M46 GPU Bank shards 1 & 3 finish shortly and will be harvested into Model 47.

Result:
- Total instructions: 125,246 (1000/1000 valid, 0 errors) — strictly -5 ahead of 125,251 public frontier!
- Delta vs Model 45 (125,250): -4 across 4 puzzles (0 regressions):
  - scored_0281 (independent): 166 -> 165 (-1) [public_p29]
  - scored_0528 (mixed): 123 -> 122 (-1) [public_p29]
  - scored_0924 (multiplicative): 102 -> 101 (-1) [public_p29]
  - scored_0960 (multiplicative): 108 -> 107 (-1) [public_p29]

Reproduce: /home/agy2/venv/bin/python Model/model46/merge_p30.py
