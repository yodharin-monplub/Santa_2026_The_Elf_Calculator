Model 24: Frontier Sync (128,116-128,120) + Model 20 Private Wins Portfolio Merge -> 128,113

Source: Model/model24/merge_p6.py
Sync script: Other/sync_frontier_p6.py

Method:
- Pulled updated public frontier kernel outputs into Data/external/kernels_p6/:
  - ozertuu/santa-2026-multi-engine-frontier-lb-128-117 (128,116)
  - b05204047elias/santa-2026-value-dag-tutorial-128-117 (128,117)
  - goodpjw2008/santa-2026-fresh-program-re-search-lb-128-119 (128,119)
  - ishankarnick/santa-2026-frontier-programs-128-120 (128,120)
- Merged Model/model20/submission.csv (128,136) + all Data/external/ + kernels_p6 CSVs, validating every puzzle via Other/validator.py and UTF-8 cell size <= 131072 bytes.
- Rebuilt Other/lineage_bank.jsonl (948/1,000 puzzles with >=2 distinct lineages within best_len + 10, avg 3.19, max 8).
