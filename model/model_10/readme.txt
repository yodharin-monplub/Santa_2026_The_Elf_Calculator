Model 10: Enhanced 8-Strategy Portfolio (Expanded Divisors + 1-Step Products) + Cross-DAG CP-SAT + Target-Level LNS

Improvements over model8 (236,448):
1. Expands candidate divisors from 42 to 80 values from the DAG, plus top 15 1-step product/large divisors (cost=1) from `dag.one_step`.
2. Pools all 8 full-strength strategy DAGs, discovers cross-DAG 1-step shortcuts, and runs OR-Tools CP-SAT exact recipe selection (0.3s cap) to combine the best sub-trees across all 8 strategies.
3. Adds Target-Level LNS (`lns_full_resolve`): after all targets are in the DAG, attempts to remove each target's exclusive subgraph and re-solve it in 1-2 steps using the remaining targets' intermediates.
4. Strictly takes the shortest valid compiled program across all 8 strategies and the CP-SAT+LNS solution.
