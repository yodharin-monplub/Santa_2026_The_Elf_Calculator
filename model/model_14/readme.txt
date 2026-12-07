Model 14: High-Speed C++17 Solver (16k Small-Table BFS + 4-Step MITM + Wide Beam Search + 20 Restarts + Multi-Pass LNS)

Major architectural upgrade from Python to C++17 (-O3 -pthread, __int128 arithmetic):
1. Warm-starts from model13 (209,569) so score is strictly <= 209,569.
2. Small-value BFS up to 16,384 (5 steps) for near-optimal remainder construction.
3. 1-step & 2-step Forward Dictionary (F1, F2 up to 100k values) + 2-step Backward Preimage (B1, B2) -> exact 1/2/3/4-step Meet-in-the-Middle!
4. Pollard-Rho + trial division + pairwise target GCDs + 1-step-product divisors in recursive/beam search with 20 randomized target-ordering restarts.
5. Multi-pass Target-Level & Intermediate-Node LNS + register-pressure topological scheduler + rematerialization + exact validator.
