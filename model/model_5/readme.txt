Model 5: Rich Small-Value BFS + Prime/Smooth Factoring + Nearby-Divisible Search + Improved Cost Heuristic + DCE/Remat

Improvements over model4 (284,167):
1. Expands small_table BFS to limit=4096, max_steps=4 for cheap exact remainder/factor recipes.
2. Adds trial-division factoring (small primes) so smooth/multiplicative targets and quotients factor cleanly even if the prime wasn't pre-seeded in the DAG.
3. Adds nearby-divisible search (checking x +/- k for small k with cost <= 2) to find exact divisors d in V.
4. Replaces pessimistic binary bit_length cost heuristic with a realistic log-scale heuristic so beam search properly prefers large-divisor reductions.
5. Uses fast 0/1-step target-first ordering + register-pressure-aware topological scheduler + rematerialization.
