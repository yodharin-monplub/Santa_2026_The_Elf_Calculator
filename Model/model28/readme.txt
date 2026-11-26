Model 28 — Strict Live-48-Register GPU Anchored-FMA Synthesizer (0 Remat by Construction)

1. Architecture (`Model/model28/gpu_live48_synth.py`, staged by `Other/prepare_m28_gpu.py`):
   - Eliminated Model 27's `+146` rematerialization overhead by maintaining a real 48-register machine (`<= 44` persistent live registers + `4` scratch registers), emitting valid 48-reg instructions incrementally.
   - Built `R0`, `R1`, `R2` tables on GPU + custom CUDA `search_abc` (`G = A ± C`, `A*B`, `A/B`, `A*B ± C`) over `R0/R1/R2` for both raw targets `T` and closest live anchor residuals `|T - X|`, plus `search_best_anchor` binary-search fallback on sorted `R2`.
   - Verified CPU unit test across all `mode 0..7` direct & anchored emission paths before GPU execution.

2. Results (`Colab T4 GPU`, 16 hard `independent` + `mixed` puzzles, 15/16 solved in `1.4-3.2s`/puzzle across 4 configs; `Other/polish_m28.py`):
   - `scored_0647` (`m26=205`): `433` (Model 27) -> `274` fresh (`1.337x`) -> `257` after 60s `triwalk_v2` polish (`xo_polish=205`).
   - `scored_0001` (`m26=218`): `309` fresh -> `283` after polish.
   - `scored_0352` (`m26=218`): `309` fresh -> `294` after polish.
   - `scored_0334` (`m26=213`): `324` fresh -> `305` after polish.

3. Diagnosis motivating Model 29:
   - `nr1`/`nr2` stayed small (`~2.3k / ~136k` vs `~4k / 600k+`) due to small initial warmup (`18-22` ops) and too many `>= 38b` anchors (`10` regs) crowding out `10-28b` hubs.
   - Lacked target-informed `10-28b` shared-hub warmup and multiplicative/quotient-remainder goals (`T/m`, `(T ± r)/m`), causing `9`-op private recomputations on `50b` targets and `21-37` fallbacks on `60b` targets.
