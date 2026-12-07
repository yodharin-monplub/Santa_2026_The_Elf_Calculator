Model 9: Full-Strength 8-Strategy Portfolio + Division-by-k Lookahead + Cross-DAG CP-SAT + Subtree LNS + Remat

Improvements over model8 (233,544):
1. Adds O(log N) division-by-k lookahead (x = (v +/- diff) // k for k in {2,3,4,5}) using bisect on existing DAG values, enabling "/" reductions in backward search.
2. Pools all 8 full-strength strategy DAGs (budget=260, cands[:3], pairwise GCDs, bisect diffs) instead of the weakened DAGs used in model7.
3. Runs cross-DAG 1-step shortcut discovery + OR-Tools CP-SAT exact recipe selection (0.25s cap) to combine the best sub-trees across all 8 strategies.
4. Applies Subtree Re-synthesis (LNS) and register-pressure-aware topological scheduling + rematerialization on the CP-SAT solution, taking the strictly shortest valid program.
