Model 41 - GPU MITM LNS + kernels_p24 Harvest Merge (125,269 -> 125,262, Kaggle LB verified ref 59210081)

Method:
- Model/model41/merge_p25.py merges Model 40 (125,269), all 8 updated public kernels in
  Data/external/kernels_p24/ (public frontier 125,264), our 20 completed Kaggle M40 shards
  (16 CPU shards on triwalk_v7 + prv_lns --deep 1, plus 4 dual-T4 GPU shards on lns_gpu_v2),
  Colab Wave O/P, Local 6-core M40 fleet, and Other/lineage_bank.jsonl.
- Also tested full-1000 relink2.py (0 wins), 500-puzzle pure-0/1 OR-Tools CP-SAT Steiner-DAG
  recombiner (Model/model41/cpsat_recombine.py, 0 wins on existing pool), Rudolph cold-start
  sitting-duck sweep (Model/model41/rudolph_sweep.py), and CF-Hub-seeded Rudolph
  (Model/model41/cf_hub_rudolph.py).
- Every candidate is replay-validated via Other/validator.py; shortest valid program wins.

Result:
- Total instructions: 125,262 (1000/1000 valid, 0 errors) — strictly -2 ahead of 125,264 public frontier!
- Delta vs Model 40 (125,269): -7 across 6 puzzles (0 regressions):
  - public_p24: 4 puzzles, -5 ops (scored_0238 -2, scored_0076 -1, scored_0273 -1, scored_0316 -1)
  - kaggle_m40_gpu (our GPU MITM LNS): 2 puzzles, -2 ops (scored_0345 mixed 187->186, scored_0688 independent 150->149)
- Lineage bank: avg 6.91 lineages/puzzle (965/1000 with >=2 lineages).

Reproduce: /home/agy2/venv/bin/python Model/model41/merge_p25.py
