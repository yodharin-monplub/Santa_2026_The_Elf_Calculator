Model 15: High-Power C++17 Solver (32k Small-Table + 80 Diverse Restarts + Intermediate-Node LNS + Expanded MITM)

Improvements over model14 (197,848):
1. Warm-starts from model14 (<= 197,848 guaranteed).
2. Expands small_table BFS to limit=32,768 (5 steps) for near-optimal remainder recipes.
3. Expands one_step MITM tracking up to 220 DAG nodes and top-30 1-step product divisors.
4. Runs 80 diverse restarts (for puzzles > 120 steps) across 5 heuristic weights (bit, 0.35*bl, 0.45*bl, 0.55*bl, 0.65*bl) and 5 target orderings (asc, desc, nearest, largest-first, random) with budget=900, top_k=6.
5. Adds Intermediate-Node LNS (1-step & 2-step non-descendant replacement for any node with exclusive ancestors) + 4-pass Target-Level LNS.
