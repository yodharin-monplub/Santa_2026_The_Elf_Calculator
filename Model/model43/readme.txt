Model 43 - Morning Harvest (kernels_p26 + GPUMITM6-SA v4 Shard 2: 125,259 -> 125,256, Kaggle LB verified ref 59229705)

Method:
- Model/model43/merge_p27.py merges Model 42 (125,259), overnight public kernels in
  Data/external/kernels_p26/ (public frontier 125,259), completed Kaggle GPU MITM6-SA v4
  shard-2 (Model/model43/lns_gpu_v4_sa.py), and Other/lineage_bank.jsonl.
- Note: Kaggle dual-T4 GPU MITM6-SA v4 shards 0, 1, 3 finish around 07:55 and will be
  harvested into Model 44 along with georgymamarin's 2,111-program low-Jaccard lineage bank.

Result:
- Total instructions: 125,256 (1000/1000 valid, 0 errors) — strictly -3 ahead of 125,259 public frontier!
- Delta vs Model 42 (125,259): -3 across 1 puzzle (0 regressions):
  - scored_0205 (mixed): 120 -> 117 (-3) [public_p26]
- Lineage bank: avg 7.36 lineages/puzzle (988/1000 with >=2).

Reproduce: /home/agy2/venv/bin/python Model/model43/merge_p27.py
