Model 38 - Harvest merge on top of Model 37 (127,287 -> 127,281, Kaggle LB verified ref 59017867)

Method:
- merge_p22.py loads every candidate program (Model 37, public kernels_p21, lineage bank,
  Colab Wave K/L triwalk_v7 logs, Local 6-core M38 fleet wins, all 16 Kaggle M35 shards A-D),
  validates each with Other/validator.py, dedups by value-set hash, and picks the shortest valid program per puzzle.
- Solver used for the new wins: triwalk_v7.cpp (two-phase Spare->Cold walk + 48/320 beam +
  10-op subset-DP peak retiming), built to Other/bin/triwalk_v7.

Wins vs Model 37 (-6 ops, 5 puzzles):
  scored_0105 (mixed)          144 -> 142  Colab Wave L
  scored_0319 (shared)         207 -> 206  Local M38
  scored_0547 (multiplicative) 102 -> 101  Colab Wave K
  scored_0743 (multiplicative)  95 ->  94  Colab Wave K
  scored_0758 (multiplicative) 101 -> 100  Colab Wave K
Kaggle M35 shards (16) contributed 0 strict wins (only alternative lineages).

Reproduce: /home/agy2/venv/bin/python Model/model38/merge_p22.py
