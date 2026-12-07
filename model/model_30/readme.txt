Model 30 — `triwalk_v3` (Fixed Crossover + Relaxed Scheduler) + Local Sweep + Colab 8-Core Wave + 128,024 Frontier Merge

1. Engine Upgrades (`Model/model30/triwalk_v3.cpp` -> `Other/bin/triwalk_v3`):
   - Fixed the `--cycles 1` crossover starvation bug: added `--xover-every` periodic crossover during the melting phase + cycle transitions, and generalized `doCrossover()` to sample random `30..70%` subsets of alternative lineages while preserving hybrids within `best + maxUp + 4`.
   - Upgraded `onState()` strict-improvement scheduler budget from `schedule(out, 3, 60000, best)` to `schedule(out, 10, 180000, best)`, and relaxed `chkEvery` (`800 -> 1200`) / `minOv` (`3 -> 6`) to prevent premature resets on high-register puzzles.
   - 12-puzzle A/B benchmark (`Other/ab_test_m30.py`) verified `xover 1..3/0`, `fail 0`, higher `rbGain`, and 100% valid outputs.

2. Combined Harvest & Merge (`Model/model30/merge_p10.py`):
   - Local 6-core `triwalk_v2` high-yield sweep (`Other/run_local_m28_sweep.py`, 596 `multiplicative`/`mixed`/`shared` puzzles `70..195` steps): **14 wins, -15 steps saved** (`scored_0339`, `0522`, `0657`, `0821` -2, `0889`, `0259`, `0924`, `0679`, `0089`, `0479`, `0297`, `0691`, `0709`, `0341`).
   - Colab 8-core AMD EPYC `triwalk_v3` Wave 1 (`Other/prepare_colab_m30.py`, 184 puzzles, `0.18` CU): **scored_0826: 189 -> 187 (-2)** + new variants.
   - Public frontier sync (`ozertuu`/`rosswade` `128,024` + `ishankarnick` `128,025` via `Other/sync_frontier_p10.py` & `merge_p10.py`): additional improvements merged cleanly.
   - Rebuilt `Other/lineage_bank.jsonl` (`avg = 3.55`, `956/1,000` with `>=2` lineages).

3. Verified Score (`Model/model30/submission.csv`):
   - Exact validator total: **127,958** (`-36` vs Model 26's `127,994`, and `-66` below the `128,024` public frontier).
   - Submitted to Kaggle (`yodharinmonplub`, ref `58936183`).
