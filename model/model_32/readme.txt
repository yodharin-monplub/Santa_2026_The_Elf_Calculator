Model 32 — Colab Waves A/B (16 Xeon Cores, triwalk_v3) + Local Shared/Mult Sweep + Public 127,992 Sync

1. Engine A/B Experiment (`Other/triwalk_fast_exp.cpp`, `Other/ab_test_m32.py`):
   - Benchmarked lazy `PairTable::has` + `verifyInS1K` against `triwalk_v3`'s L2-cache-resident `bits_` bitset across 12 `independent`/`mixed` puzzles (`30s/puz`): lazy verification was ~2.3x slower (`prop/s = 2.0k-3.8k` vs `5.6k-8.8k`) with lower `rbGain`. Kept `triwalk_v3` for production waves.

2. Harvest & Merge (`Model/model32/merge_p12.py`):
   - Colab Wave A (`run-40c4a2`, 8 Xeon cores, 60 min, `0.26` CU): 15 wins (`-16` steps total; 10 net new beyond `model31` in `multiplicative`: `scored_0077, 0199, 0298, 0404, 0812, 0835, 0846, 0884, 0889, 0999`).
   - Colab Wave B (`run-ab23b7`, 8 Xeon cores, 60 min, `0.27` CU): `scored_0747 (mixed): 147 -> 146 (-1)`.
   - Local 6-core `triwalk_v3` sweep (`Other/run_local_m31_sweep.py`): `scored_0852 (shared): 117 -> 116 (-1)` (and continuing).
   - Synced public `127,992` frontier (`ozertuu`, `rosswade`) + `ishankarnick` `127,994` + `alexchilton/rudolph`: 2 additional wins (`scored_0605: 157->156`, `scored_0743: 98->97`).
   - Rebuilt `Other/lineage_bank.jsonl` (`avg = 3.83`, `962/1,000` puzzles with `>=2` lineages).

3. Verified Score (`Model/model32/submission.csv`):
   - Validated total (`Other/validator.py`): **127,904** (`-14` vs Model 31's `127,918`, and `-88` below the `127,992` public frontier).
