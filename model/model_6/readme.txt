Model 6: Multi-Strategy Portfolio Solver (MITM + Multiple Target Orderings + Dual Cost Heuristics + Prime Factoring)

Improvements over model5 (266,761):
1. Fast incremental 1-step & 2-step Meet-in-the-Middle (MITM) at the top level of solve_target, catching 1- and 2-step targets and subgoals immediately.
2. Runs a 4-strategy portfolio per puzzle and keeps the shortest valid compiled program:
   - (ascending, bit-length heuristic)
   - (ascending, log-scale heuristic)
   - (nearest-first greedy target ordering, log-scale heuristic)
   - (descending with pairwise-product seeds, bit-length heuristic)
3. Expands beam branching to top-3 candidates with budget=300 and small_table BFS (limit=2048, max_steps=4).
4. Exact register-pressure-aware topological scheduler + rematerialization + full local validation.
