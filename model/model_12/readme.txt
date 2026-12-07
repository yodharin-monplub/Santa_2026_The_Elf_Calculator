Model 12: Warm-Started 3-Step MITM + Multi-Pass Target/Intermediate LNS + 4 Randomized Restarts + CP-SAT

Improvements over model11 (219,686):
1. Warm-starts from model11's verified programs (<= 219,686 guaranteed).
2. Adds exact 3-Step Meet-in-the-Middle (`find_three_step`: target = u op v where u is 2-step from V and v in V) to catch 3-step target/intermediate shortcuts missed by greedy decomposition.
3. Multi-pass Target-Level LNS (iterates until convergence across targets) using 1/2/3-step MITM + deep Pollard-Rho decomposition.
4. Runs 4 randomized target-ordering restarts (budget=350, top_k=4) + CP-SAT exact recipe-graph optimization over all discovered DAGs.
