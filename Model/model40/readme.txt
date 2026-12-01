Model 40 - Dec 1 Harvest Merge (127,166 -> 125,269, Kaggle LB verified ref 59198278)

Method:
- Model/model40/merge_p24.py loads Model 39 (127,166), all 14 Dec-1 public kernels in
  Data/external/kernels_p23/ (including alexchilton/rudolph 125,269, goodpjw2008 125,269,
  ozertuu 125,269, prvsiyan 125,269, hillsidecollective 125,270, kalidenaiarys 125,270),
  our completed Colab Wave M/N triwalk_v7 logs, Local M39 wins, 15 Kaggle M39 shards
  (Other/kaggle_runs/m39_shards/), and Other/lineage_bank.jsonl.
- Every candidate program is replay-validated via Other/validator.py; shortest valid program
  wins per puzzle, and diverse lineages (up to 8 per puzzle within +8 ops) are saved to
  Other/lineage_bank.jsonl (avg 6.87 lineages/puzzle, 962/1000 with >=2 lineages).

Result:
- Total instructions: 125,269 (1000/1000 valid, 0 errors)
- Delta vs Model 39 (127,166): -1,897 across 502 puzzles (0 regressions)
- Attribution: public_p23 (-1,895 across 500p), colab_wave_m (-1 on 1p), colab_wave_n (-1 on 1p)

Reproduce: /home/agy2/venv/bin/python Model/model40/merge_p24.py
