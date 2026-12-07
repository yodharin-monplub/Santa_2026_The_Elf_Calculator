Model 42 - Exact Depth-6 GPU MITM LNS (GPUMITM6) + kernels_p25 Harvest (125,262 -> 125,259, Kaggle LB verified ref 59218728)

Method:
- Model/model42/lns_gpu_v3_mitm6.py upgrades lns_gpu_v2.py to load Model/model36/gpu_mitm6.py
  (exact depth-6 GPU MITM: shape6_r1_r1_r2 + shape6_p_r2_r2) with kmax=5, maxc=6, p_plateau=0.45
  and 48/320 beam register scheduling across ALL families >= 50 ops.
- Deployed across 4 Kaggle worker accounts (8x T4 GPUs, 4h budget; yodharinmonplub untouched),
  Colab GPU T4 MITM-6 (2 waves, 3h total, 862 depth-6 hits), 11 Kaggle CPU shards (triwalk_v7
  high-temp + lns_p34 hot), and Local 6-core M42 fleet.
- Model/model42/merge_p26.py merges Model 41 (125,262), Data/external/kernels_p25/ (public
  frontier 125,262), completed GPU MITM-6 shard-2 + Colab GPU MITM-6, 11 Kaggle CPU shards,
  and Other/lineage_bank.jsonl (now avg 7.36 lineages/puzzle, 988/1000 with >=2).
- Note: Kaggle GPU MITM-6 shards 0, 1, 3 are finishing their 4h run (~02:00) and will be
  harvested into Model 43.

Result:
- Total instructions: 125,259 (1000/1000 valid, 0 errors) — strictly -3 ahead of 125,262 public frontier!
- Delta vs Model 41 (125,262): -3 across 2 puzzles (0 regressions):
  - scored_0294 (mixed): 143 -> 141 (-2) [public_p25]
  - scored_0060 (independent): 241 -> 240 (-1) [kaggle_m42_gpu6 & colab_gpu6 GPUMITM6]

Reproduce: /home/agy2/venv/bin/python Model/model42/merge_p26.py
