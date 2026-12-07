Model 3: Arbitrary-Depth Divisor/Power Decomposition + Small-Remainder BFS + Inter-Target Diffs + DCE

Key improvements over model1 (473,034):
1. Pre-computes a fast BFS of small reachable values (1..4096) from {1} U starting_values so small remainders/quotients are built in 1-4 steps instead of binary.
2. Seeds virtual/candidate large divisors from starting_values (powers s^2, s^4, s^8, pairwise products) so 10^18 targets shrink in 3-4 levels instead of hitting depth=5 binary fallback.
3. Increases decomposition depth to 20 with tight beam branching (top-2 candidates, memoized) + inter-target difference/sum checks.
4. Greedy target ordering (solve cheapest/closest targets first) + Dead-Code Elimination (DCE) + liveness-based 48-register allocation.
