Model 31 — Kaggle 4-Shard Harvest + Colab Xeon Wave A + Public 127,995 Sync + triwalk_v3 Fleet Relaunch

1. Experimental Note (`triwalk_v4` discarded):
   - Tested `triwalk_v4` (`up1` uphill `rebuildMove` fix) in a 12-puzzle 20s/puzzle A/B benchmark (`Other/ab_test_m31.py`); observed a ~12-18% regression in `prop/s` and ~30% lower `rbGain` due to `+1` net-additions bloating `nal`. Reverted and standardized on proven `Model/model30/triwalk_v3.cpp` (`--cycles 2 --xover-every 0`).

2. Harvest & Merge (`Model/model31/merge_p11.py`):
   - Harvested all 4 completed Kaggle CPU shards (`krittanutsomtuas/s26-m20-shard-0..3` on `warinaeinwandee`) -> 29 puzzles improved (-30 steps), including `scored_0891 (-2)` and `scored_0873 (35->34)`.
   - Merged early Colab 8-core Wave A wins (`/tmp/colab_m31_a.log`: `scored_0522 83->81 (-2)`, `scored_0503 78->77`, `scored_0753 87->86`; -4 steps) while Colab Waves A/B and local 6-core `triwalk_v3` continue running.
   - Synced public `127,995` frontier outputs (`ozertuu`, `rosswade`, `ishankarnick` -> `Data/external/kernels_p11/`): 3 additional wins (`scored_0657 -3`, `scored_0207 -2`, `scored_0658 -1`; -6 steps).
   - Rebuilt `Other/lineage_bank.jsonl` (`avg = 3.80`, `962/1,000` puzzles with `>=2` lineages).

3. Verified Score (`Model/model31/submission.csv`):
   - Validated total (`Other/validator.py`): **127,918** (`-40` vs Model 30's `127,958`, and `-77` below the `127,995` public frontier).
   - Submitted to Kaggle (`yodharinmonplub`) and relaunched all 4 free Kaggle CPU shards (`Other/kaggle_fleet_m31.py`) with `triwalk_v3` starting from `127,918`.
