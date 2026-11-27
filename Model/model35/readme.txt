# Model 35 — 16-Shard M34 Harvest + Two-Phase Spare->Cold `triwalk_v6`

## Result Summary
- **Kaggle Public LB**: `127,315` (`Submission ref: 58997973`, `SubmissionStatus.COMPLETE`)
- **Local Verification**: `127,315` (`validate_submission -> ok=True, msg=OK`)
- **Gain vs Model 34 (`127,394`)**: `-79` instructions across `57` puzzles
- **Gain vs Public P18 Frontier (`127,333`)**: `-18` instructions (`15` strictly shorter puzzles, `985` ties)

## Files in `Model/model35/`
- `triwalk_v6.cpp`: Two-phase Spare->Cold hybrid engine extending `Model/model34/triwalk_v5.cpp`:
  - Hot phase (`0 <= f < spareFrac`, quadratic cooling `pow(1 - f/spareFrac, 1.5)`) explores redundant supersets with `fastShrinkCheck`.
  - At `f = spareFrac`, `fastShrinkCheck(..., applyBest=true)` collapses the working set and transitions into full-speed (`29k-34k prop/s` on mult) `triwalk_v3` exponential annealing (`pu0 -> pu1`) + `rebuildMove` + `48/320` topological beam scheduling.
- `lns_gpu_v2.py`: Multi-GPU T4x2 exact depth-4/5 MITM LNS (`GPUMITM2`) augmented with a C++ `48/320`-wide topological beam register scheduler (`/tmp/beam_sched`) fallback for 49–50+ register near-misses.
- `merge_p18.py`: Harvests all 16 Kaggle M34 shards (`Other/kaggle_runs/m34_shards/{a,b,c,d}-shard-{0..3}`), `Model/model34/submission.csv`, and `Data/external/kernels_p17/` into `submission.csv`, rebuilding `Other/lineage_bank.jsonl` (`avg=5.32`, `>=2: 990/1000`).
- `submission.csv`: Validated submission (`127,315`).
- `score.txt`: Verified submission & per-family breakdown.

## 16-Shard M34 Harvest Attribution
All 4 Kaggle engine groups contributed unique wins beyond `Model 34` and `public_p18`:
- `kaggle_m34_b` (`actuarialtutor`, `triwalk_v5` high-spare): `3` puzzles, `-4` ops (`scored_0624: 101->99`, `scored_0549: 107->106`, etc.)
- `kaggle_m34_a` (`krittanutsomtuas`, `triwalk_v5` spare=32): `2` puzzles, `-2` ops (`scored_0337: 112->111`, etc.)
- `kaggle_m34_d` (`anthonysean`, `<70%` lineage polishing): `1` puzzle, `-1` op
- `kaggle_m34_c` (`aikayui`, `lns_p34` multi-root plateau LNS): `1` puzzle, `-1` op
- `public_p18` (`b05204047elias/where-3-000-steps-hide`, `goodpjw2008`, `ozertuu`): `50` puzzles, `-71` ops

## Reproducibility
```bash
/home/agy2/venv/bin/python Other/sync_p17.py
/home/agy2/venv/bin/python Model/model35/merge_p18.py
```
