Model 47 - Public p30 Portfolio Harvest + GPU Bank Merge (125,246 -> 125,103)

Method:
- Model/model47/model.py merges Model 46 (125,246), all 15 valid id,program CSVs in
  Data/external/kernels_p30/ (public frontier 125,105), Other/kaggle_runs/m46_shards/ &
  m47_shards/ (0 new .jsonl wins produced by shards), and Other/lineage_bank.jsonl
  (updated to avg 9.01 lineages/puzzle, 1000/1000 with >=2).
- Every candidate program is replay-validated via Other/validator.py (validate_program)
  and checked for JSON byte length <= 131,072; ties break in favor of non-public
  sources over public_p30.

Result:
- Total instructions: 125,103 (1000/1000 valid, 0 errors) — strictly -2 ahead of 125,105 public frontier!
- Strict leads vs 125,105 public frontier (non-public Model 46 GPU wins):
  - scored_0060 (independent): pub=241 -> m47=240 (-1) [Model/model46/submission.csv]
  - scored_0115 (independent): pub=196 -> m47=195 (-1) [Model/model46/submission.csv]
- Delta vs Model 46 (125,246): -143 across 83 puzzles (0 regressions), all from public_p30:
  - Largest gains: scored_0645 (-8), scored_0712 (-6), scored_0026 (-5),
    scored_0023 (-4), scored_0154 (-4), scored_0397 (-4), scored_0745 (-4).
- Peak register occupancy (peak_live): 259/1000 at >=47, 188/1000 at ==48
  (independent: 149 >=47 / 124 ==48; mixed: 84 / 53; shared: 26 / 11; mult: 0 / 0; small: 0 / 0).

Reproduce: /home/ai3/.venv_santa/bin/python Model/model47/model.py
