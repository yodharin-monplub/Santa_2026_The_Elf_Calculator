Model 27 — Colab L4 GPU Unconstrained-DAG Quotient-Ladder & Joint Bridge Synthesizer (+ hboyang cone_lns Pilot)

1. GPU Joint Quotient-Ladder Pilot (`Model/model27/gpu_joint_synth.py`, staged by `Other/prepare_m27_gpu.py`):
   - Built global unconstrained value-DAG synthesizer on Colab L4 GPU using `R0/R1/R2` + quotient-ladder `score_mults` and `greedy_best` selection, compiled afterward into 48-register code via `belady_remat_compile`.
   - Verified `belady_remat_compile` locally on `scored_0051` down to 32 registers (`48 -> 297`, `36 -> 615`, `32 -> 880`, all valid).
   - Ran 2-puzzle sanity gate on Colab L4 (`scored_0647`, `m26=205`): 4 configs ran in 0.8s; best config `c2_boot26_16_22` produced a 100% valid solution with `dag_ops = 287` (`1.40x` m26), `remat = +146`, `fresh_len = 433` (`2.11x` m26).
   - Because `fresh_len > 1.80x` m26, the built-in sanity gate aborted cleanly (`199.60` Colab CU remaining, 0 active sessions).
   - Follow-up local check (`Other/polish_m27.py`): `triwalk_pp --sched-only` returned `sched-only-fail` (peak live registers > 48 regardless of topological schedule), and 20s `triwalk_pp` could not compress `433`.
   - Root cause: building an unconstrained global DAG across ~30 50-bit targets keeps >48 simultaneously live values, incurring `+146` rematerialization overhead. This directly motivates Model 28 (maintaining an explicit 48-register live state so remat is 0 by construction).

2. Order-Preserving `cone_lns` Pilot (`Other/cone_lns.cpp`, `Other/pilot_cone_lns.py`):
   - Extracted and compiled (`ziglang c++ -O3 -std=c++20`) `hboyang`'s order-preserving `cone_lns` (`S1 x S1` MITM 6-op replacement) to `Other/bin/cone_lns`.
   - Ran 30s/puzzle across 64 `mixed` puzzles (lengths 140..165, 240.6s on 8 local cores; ~15k-24k iterations & ~3.1k-6.3k plateau moves per puzzle) -> 0 wins vs `model26`.
