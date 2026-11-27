# Model 34 — Spare-Value Triwalk v5 + 48/320 Topological Beam + Multi-Root Plateau LNS

## Result Summary
- **Kaggle Public LB**: `127,394` (`Submission ref: 58984965`, `SubmissionStatus.COMPLETE`)
- **Local Verification**: `127,394` (`validate_submission -> ok=True, msg=OK`)
- **Gain vs Model 33 (`127,416`)**: `-22` instructions across `20` puzzles (breaking the `127,400` barrier)
- **Gain vs Public P17 Frontier (`127,420`)**: `-26` instructions (`22` strictly shorter puzzles, `978` ties)

## Files in `Model/model34/`
- `triwalk_v5.cpp`: Upgraded from `Model/model30/triwalk_v3.cpp` with:
  1. **5-Stage Register Scheduler** adding exact `48/320`-wide Zobrist-deduplicated topological beam search (`beamSchedule`) for hard 48-register and 49–50 near-miss DAGs (`10/10` pass on `--sched-only` across the hardest `264–273` independent puzzles).
  2. **Spare-Value Annealing (`--spare`, `--shrink-every`, `--shrink-trials`)** with read-only Theorem 5 bit-parallel greedy shrink checks (`fastShrinkCheck`) yielding `4.5x–6.5x` higher accepted `swap/s` (`929–1,433/s` mult, `287–368/s` indep) and `4x–6x` higher accepted rebuilds.
- `lns_p34.cpp`: Multi-root (`1–2` roots, `3–24`-node private cone) plateau/uphill (`PUP=0.02`, `SLACK=2`) LNS ported with standardized `P/R/V` I/O, exact `verifyProgram()` referee, quotient-remainder `u = q*d +/- r` repair, and `48/320`-wide topological beam fallback (`regfix=2 beamfix=6` observed on `scored_0369` in 10s test).
- `merge_p17.py`: Merges Model 33 baseline, local M34 wins/variants, Colab Wave E/F logs, Kaggle M34 shards (`Other/kaggle_runs/m34_shards/`), and `Data/external/kernels_p17/` into `submission.csv`, and rebuilds `Other/lineage_bank.jsonl` (`avg=4.22`, `>=2: 961/1000`).
- `submission.csv`: Validated submission (`127,394`).
- `score.txt`: Verified submission & per-family breakdown.

## Phase 17 Fleet Execution & Status
1. **Local 6-core M34 Fleet (`Other/local_fleet_m34.py`)**: Completed `5505.4s`, `312` alternating `triwalk_v5`/`lns_p34` runs, `4` wins (`scored_0758: 102->101`, `scored_0907: 109->108`, `scored_0270: 110->109`, `scored_0601: 113->112`) + `308` variants.
2. **Colab 16-Core High-Mem Xeon Fleet (`Other/prepare_colab_m34.py`)**:
   - Wave E (`mult/shared/fresh`, `180s/puz`, `--spare 36`): Completed `5572.9s`, `247` runs, `233` variants, `0` wins (`err=0`).
   - Wave F (`indep/mixed`, `300s/puz`, `--spare 28`): Completed `5674.5s`, `178` runs, `130` variants, `0` wins (`err=0`).
   - Colab CU remaining: `197.35` (`0` active sessions).
3. **Kaggle 64-Core Multi-Account Fleet (`Other/kaggle_fleet_m34.py`)**:
   - **Still `RUNNING`** (`3.5h` budget, started ~`11:34+07:00`) across 4 non-submission accounts (`s26-m34-{a,b,c,d}-shard-{0..3}` on `krittanutsomtuas`, `actuarialtutor`, `aikayui`, `anthonysean`) and to be harvested cleanly in Phase 18 (`Other/sync_p17.py`).
4. **Public P17 Sync (`Other/sync_p17.py`, `Data/external/kernels_p17/`)**:
   - Synced latest `goodpjw2008` / `ozertuu` / `ishankarnick` (`127,420`) and `eldlabl0` (`-19` ops contributed across 17 puzzles vs Model 33).

## Reproducibility
Compile locally with `/home/agy2/venv/bin/python-zig c++ -O3 -std=c++20` (or `g++ -O3 -std=c++20 -march=native` on Linux/Kaggle/Colab):
```bash
/home/agy2/venv/bin/python Other/prepare_m34_inputs.py
/home/agy2/venv/bin/python Other/sync_p17.py
/home/agy2/venv/bin/python Model/model34/merge_p17.py
```
