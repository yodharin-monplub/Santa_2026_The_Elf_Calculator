Model 39 - Public-kernel harvest (kernels_p22) on top of Model 38 (127,281 -> 127,166, Kaggle LB verified ref 59018011)

Method:
- merge_p23.py: same validated min-length union as merge_p22.py, but on top of Model 38 and adding
  17 overnight public kernels in Data/external/kernels_p22 (farshidamira 127,197, ozertuu 127,199,
  dennis6886 127,201, goodpjw2008 127,202, b05204047elias 127,222/127,280, viktorbarbarich 127,263, ...)
  plus the full lineage bank, Kaggle M35 shards, and any partial M39 wave logs.
- Every candidate is replayed with Other/validator.py; shortest valid program wins per puzzle.

Result: 127,166 (-115 vs M38 across 62 puzzles: mostly mixed/independent -2/-3 wins,
mainly from b05204047elias "why merging hits 0 steps" and dennis6886 kernels).

Reproduce: /home/agy2/venv/bin/python Model/model39/merge_p23.py
