Model 29 — Live-48 GPU Shared-Hub Warmup + Multiplicative/Quotient-Anchored Synthesizer + Post-DCE

1. Architecture (`Model/model29/gpu_live48_v2.py`, staged by `Other/prepare_m29_gpu.py`):
   - Upgraded Model 28's strict 48-register machine (`43-44` live + `4-5` scratch, 0 remat) with:
     a) Compact binary/small-factor skeleton (`1,2,4,8,16,32,64,256,4096,65536,3,15,9,...`) + GPU `score_shared_hubs` target-scored `10..28b` warmup up to `init_fill` (`32..40` live regs).
     b) Strict `max_high` cap (`4` or `5`) on `>=36b` anchors so high-bit targets cannot crowd out the mid-bit pool.
     c) Multiplicative (`kind=2`, `T = m * G`) and quotient-remainder (`kind=3/4`, `T = m * G +/- r` with `r in R0/R1`) goals alongside raw (`kind=0`) and additive anchors (`kind=1`).
     d) Exact reverse-DAG post-DCE register reallocation (`post_dce_program`).

2. Results (`Colab L4 GPU`, 2-puzzle sanity gate in 5.6s, `0.00 CU` net, 0 active sessions; `Other/polish_m29.py`):
   - `scored_0647` (`independent`, `m26=205`): `273` fresh (`1.332x`, `fallbacks=0`, `init_len=49`, `dce_saved=2`, `nr1=2,619`, `nr2=177,500`) -> `249` after 60s `triwalk_v2` polish (`xo_polish=205`).
   - `scored_0932` (`mixed`, `m26=202`): `316` fresh (`1.564x`, `fallbacks=15`) -> `294` after polish (`xo_polish=202`).
   - Aborted full sweep cleanly at sanity gate (`min_ratio = 1.332 > 1.25`).
