Model 8: Bisect-Accelerated 8-Strategy Portfolio + Pairwise-GCD Divisors + Subtree Re-synthesis (LNS) + DCE/Remat

Improvements over model6 (241,542):
1. O(log N) bisect lookup for inter-target/DAG differences, making each strategy ~5x faster.
2. Computes pairwise GCDs across all targets and includes non-trivial GCDs in the candidate divisor pool for shared-factor extraction.
3. Expands to an 8-strategy portfolio (4 target orderings x 2 cost heuristics) with budget=280 and top-3 branching.
4. Adds a post-processing Subtree Re-synthesis (Large Neighborhood Search / Peephole) pass: for each node with exclusive ancestors, checks if it can be rebuilt in 1-2 steps from non-descendant nodes to strictly reduce total DAG size.
5. Exact register-pressure-aware topological scheduler + rematerialization + full local validation.
