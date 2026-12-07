Model 45 - GPUMITM6-SA v4 (Indep/Mixed + Low-Jaccard Bank) + kernels_p28 Harvest (125,254 -> 125,250, Kaggle LB verified ref 59247500)

Method:
- Ran GPUMITM6-SA v4 (exact depth-6 GPU MITM + private-cost-weighted cone sampling +
  35% independent target-pair destruction + 8% +1 SA uphill moves + 3-lineage low-Jaccard
  bank restarts) on Kaggle dual-T4 GPUs targeting independent & mixed puzzles >= 80 ops.
- Model/model45/merge_p29.py merges Model 44 (125,254), Data/external/kernels_p28/
  (public frontier 125,255), completed Kaggle M45 GPU Bank shards 0 & 2, and
  Other/lineage_bank.jsonl (avg 8.92 lineages/puzzle, 998/1000 with >=2).
- Note: Kaggle M45 GPU Bank shards 1 & 3 finish around 16:45 and will be harvested into Model 46.

Result:
- Total instructions: 125,250 (1000/1000 valid, 0 errors) — strictly -5 ahead of 125,255 public frontier!
- Delta vs Model 44 (125,254): -4 across 4 puzzles (0 regressions):
  - scored_0706 (mixed): 168 -> 167 (-1) [kaggle_m45_gpu_bank GPUMITM6-SA v4]
  - scored_0015 (independent): 206 -> 205 (-1) [public_p28]
  - scored_0444 (independent): 230 -> 229 (-1) [public_p28]
  - scored_0802 (mixed): 160 -> 159 (-1) [public_p28]

Reproduce: /home/agy2/venv/bin/python Model/model45/merge_p29.py
