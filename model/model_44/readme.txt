Model 44 - GPUMITM6-SA v4 + Low-Jaccard Lineage Bank + kernels_p27 Harvest (125,256 -> 125,254, Kaggle LB verified ref 59237855)

Method:
- Enriched Other/lineage_bank.jsonl with +1,403 low-Jaccard alternative lineages from
  georgymamarin/santa-2026-two-program-lineages (bank.csv), bringing bank coverage to
  avg 8.92 lineages/puzzle (998/1000 with >=2).
- Ran GPUMITM6-SA v4 (exact depth-6 GPU MITM + private-cost-weighted cone sampling +
  35% independent pair destruction + 8% +1 SA uphill moves + 3-lineage restarts) on
  Kaggle dual-T4 GPUs (aikayui/s26-m44-gpu-bank-shard-2 complete; shards 0, 1, 3 finishing ~12:15).
- Model/model44/merge_p28.py merges Model 43 (125,256), Data/external/kernels_p27/
  (public frontier 125,258), completed Kaggle GPU Bank shard-2, and Other/lineage_bank.jsonl.

Result:
- Total instructions: 125,254 (1000/1000 valid, 0 errors) — strictly -4 ahead of 125,258 public frontier!
- Delta vs Model 43 (125,256): -2 across 2 puzzles (0 regressions):
  - scored_0115 (independent): 196 -> 195 (-1) [kaggle_m44_gpu_bank GPUMITM6-SA v4]
  - scored_0895 (multiplicative): 107 -> 106 (-1) [public_p27]

Reproduce: /home/agy2/venv/bin/python Model/model44/merge_p28.py
