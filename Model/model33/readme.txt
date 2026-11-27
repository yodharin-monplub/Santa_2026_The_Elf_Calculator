# Model 33 — Compute Fleet Harvest + Public P16 Frontier Merge + Bilinear Solver Research

## Result Summary
- **Kaggle Public LB**: `127,416` (`Submission ref: 58980975`, `SubmissionStatus.COMPLETE`)
- **Local Verification**: `127,416` (`validate_submission -> ok=True, msg=OK`)
- **Gain vs Model 32 (`127,904`)**: `-488` instructions across `283` puzzles
- **Gain vs Overnight Public Frontier (`127,442`)**: `-26` instructions (`22` strictly shorter puzzles, `978` ties)

## Files in `Model/model33/`
- `merge_p16.py`: Harvests and validates all compute-fleet outputs (`local_m31_wins.jsonl`, `colab_m32_c.log`, `colab_m32_d.log`, `Other/kaggle_runs/m31_shards/shard-{0..3}/`), Model 32 baseline, and overnight `Data/external/kernels_p16/` submissions, selects the shortest valid program per puzzle into `submission.csv`, and rebuilds `Other/lineage_bank.jsonl` (`avg=3.96`, `>=2: 959/1000`).
- `bilin_lns.cpp`: Structural bilinear LNS & fresh DAG/remat synthesizer prototype (compiled via `/home/agy2/venv/bin/python-zig c++` to `Other/bin/bilin_lns`).
- `bilin_wide.cpp`: Wide bilinear `4M-5M` R2 solver with `forb_mask` LNS, incremental-`R2` cheapest-next Suffix & Fresh modes, and Sethi-Ullman Belady remat (compiled to `Other/bin/bilin_wide`).
- `submission.csv`: Submitted optimal merged programs totaling `127,416` instructions.
- `score.txt`: Verified submission & per-family score breakdown.

## Compute Fleet Harvested
1. **Local 6-core `triwalk_v4` sweep** (`8688.2s`, `431` puzzles): `17` wins (`-18` ops), `401` variants (`5` wins survived into Model 33 vs Model 32).
2. **Colab Wave C** (`mult+shared`, `8` Xeon cores, `5410.4s`, `240/320` runs): `18` wins (`-21` ops), `240` programs (`10` wins `-13` ops survived into Model 33).
3. **Colab Wave D** (`indep+mixed`, `8` Xeon cores, `5407.5s`, `144/240` runs): `1` win (`-1` op), `37` variants (`1` win `-1` op survived).
4. **Kaggle 4-shard fleet** (`krittanutsomtuas/s26-m20-shard-0..3`): `16` wins + `641` variants (`8` wins `-8` ops survived).
5. **Public Phase 16 Kernels** (`Data/external/kernels_p16/`): `ozertuu`, `goodpjw2008`, `ishankarnick` (`127,442`), `bytetraveller` (`127,466`), `b05204047elias` (`127,469`), `viktorbarbarich` (`127,512`), `rosswade` (`127,799`), plus `alexchilton`, `avazaku`, `eldlabl0` (`259` puzzles `-461` ops contributed vs Model 32).

## Structural Solver Research & Overnight Public Breakthrough Forensics
- **Bilinear LNS (`bilin_lns`, `bilin_wide`)**:
  - `bilin_lns --mode fresh` beat `konbu_ref` at `k0=56` (`260 vs 279` on `scored_0647`, `+triwalk30s = 256`).
  - `bilin_wide --mode fresh` reached `219` (`+tri60 = 217` on `scored_0647`), vs `konbu_ref_k110=237`, `konbu17=212`; `bilin_wide --mode suffix` reached `209 -> +tri30 = 206` vs `m32=205`. Pass A in `belady_remat_compile()` still lacks start-register protection (`dced[old].op < 0`), causing `-1` compiles on 5 other tested puzzles.
  - Both `--mode lns` runs produced `0` DAG wins, confirming narrow 1-3-hub LNS is suboptimal without larger spare-value / plateau exploration.
- **Forensic Findings on Overnight `-462` Public Drop (`127,992 -> 127,442`)**:
  1. `goodpjw2008` ("Triwalk Live Annealing", `-528` ops in `18.5h`): hot->cold schedule (`pu0=0.02 -> pu1=0.0005`), cone rebuild moves (`1..4` new values via pairs + `A*B +/- R`), order/register annealing, and **multi-lineage polishing** (`<= +8%` length and `< 70%` intermediate-value overlap).
  2. `rosswade` ("Spare-Value Annealing"): maintains a **spare-value budget (`25..40` while hot, cooling linearly to `0`)** + periodic greedy shrinks + **48-wide (320-wide on 50-reg near-misses) topological beam register scheduler**.
  3. `viktorbarbarich` (`lns.cpp` v3): `1..2`-root (`cap=3..24`) private-cone LNS keeping equal-length plateaus 50% of the time + occasional uphill (`+1..+2`, `PUP=0.02`) + 3-value MITM repair + greedy peak-`<=48` reorder (`reorder(4)`).

## Reproducibility
Run from workspace root:
```bash
/home/agy2/venv/bin/python Other/sync_p16.py
/home/agy2/venv/bin/python Model/model33/merge_p16.py
```
