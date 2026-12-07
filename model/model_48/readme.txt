Model 48 - GPU D2 v2 Wave 1 + Public p31 Portfolio Harvest & Low-Jaccard Bank (125,103 -> 125,058)

Method:
- model/model_48/model.py merges Model 47 (125,103), our 8 verified GPU D2 v2 Wave 1 wins
  (other/m49_gpud2_wave1_wins.jsonl, -9 ops), all valid id,program CSVs in
  data/external/kernels_p31/ (Dec 7 public frontier 125,068 including patch_ours.csv),
  data/external/datasets_dec6/, data/external/georgymamarin_bank/, and
  other/lineage_bank.jsonl.
- Every candidate program is replay-validated via other/validator.py (validate_program)
  and checked for JSON byte length <= 131,072; ties break in favor of our non-public
  sources (gpu_d2_wave1, model_47, lineage_bank) over public_p31 / datasets_dec6.
- Updated other/lineage_bank.jsonl keeping up to 20 diverse lineages per puzzle within
  <= bl + 8 (lowest-length first, then lowest-Jaccard distinct val_hash lineages;
  avg=10.17 lineages/puzzle, 1000/1000 with >=2).

Result:
- Total instructions: 125,058 (1000/1000 valid, 0 errors) — strictly -10 ahead of 125,068 public frontier!
- Delta vs Model 47 (125,103): -45 across 35 puzzles (0 regressions):
  - public_p31:   27 puzzles, -36 ops (largest: scored_0878 -4, scored_0332 -3, scored_0424 -3,
    scored_0154 -2, scored_0531 -2)
  - gpu_d2_wave1:  8 puzzles, -9 ops (scored_0508 -2, scored_0074 -1, scored_0398 -1,
    scored_0530 -1, scored_0677 -1, scored_0859 -1, scored_0902 -1, scored_0944 -1)
- Strict leads vs 125,068 Dec 7 public frontier (9 puzzles, -10 ops):
  - scored_0508 (mixed): 182 -> 180 (-2) [gpu_d2_wave1]
  - scored_0074 (independent): 198 -> 197 (-1) [gpu_d2_wave1]
  - scored_0115 (independent): 196 -> 195 (-1) [model_47]
  - scored_0398 (independent): 195 -> 194 (-1) [gpu_d2_wave1]
  - scored_0530 (mixed): 147 -> 146 (-1) [gpu_d2_wave1]
  - scored_0677 (independent): 213 -> 212 (-1) [gpu_d2_wave1]
  - scored_0859 (independent): 207 -> 206 (-1) [gpu_d2_wave1]
  - scored_0902 (independent): 201 -> 200 (-1) [gpu_d2_wave1]
  - scored_0944 (mixed): 192 -> 191 (-1) [gpu_d2_wave1]
- Peak register occupancy (peak_live): 271/1000 at >=47, 198/1000 at ==48
  (independent: 155 >=47 / 127 ==48; mixed: 90 / 59; shared: 26 / 12; mult: 0 / 0; small: 0 / 0).

Reproduce: /home/ai3/.venv_santa/bin/python model/model_48/model.py
