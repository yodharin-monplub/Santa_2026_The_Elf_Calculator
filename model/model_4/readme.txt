Model 4: Register-Pressure-Aware Topological Scheduler + Rematerialization + Depth-18 Divisor/Diff DAG Solver

Fixes model3's register-pressure fallback (which caused 704/1000 puzzles to fall back to binary):
1. Greedy register-pressure topological ordering of DAG ops (prioritizes ops that immediately free dead operands, reducing peak live registers).
2. Automatic rematerialization (spilling & recomputing furthest-use values) if live registers ever reach 48 — completely eliminating catastrophic binary fallback.
3. Clean seed set (1, 2, and key powers of starting values) + small_table BFS (<= 2048) + depth-18 divisor/difference decomposition.
