Model 13: Focused Deep Search on Hardest Puzzles (12 Randomized Restarts + Budget=700 + Top-K=5 + 1.0s CP-SAT + 2-Step Intermediate LNS)

Improvements over model12 (215,201):
1. Warm-starts from model12's verified programs (<= 215,201 guaranteed).
2. Concentrates compute on puzzles with len(warm_prog) > 150 (where most steps live), giving them:
   - 12 randomized target-ordering restarts (alternating bit/log heuristics, budget=700, top_k=5, 80 divisors + top 25 1-step divisors).
   - Multi-pass Target-Level LNS with 1/2/3-step MITM + deep Pollard-Rho re-synthesis.
   - 1.0s OR-Tools CP-SAT exact recipe-graph optimization over all 14 discovered DAGs.
3. Full local validation on all 1,000 puzzles.
