Model 16: C++17 Solver with 2-Target Joint LNS + 2-Step Intermediate Replacement + 64k Small-Table + 3-Step MITM

Improvements over model15 (~192,161):
1. Warm-starts from model15's verified programs.
2. Expands small_table BFS to limit=65,536 (6 steps) and adds cubes (s^3) and squares (s^2) of all starting values as candidate seeds (pruned by DCE).
3. Adds 3-step Meet-in-the-Middle directly at the top level of solve_target_cpp.
4. Upgrades Intermediate-Node LNS to check 2-step non-descendant replacements when a node has exclusive cost >= 3.
5. Adds 2-Target Joint LNS (`lns_pair_cpp`): removes pairs of targets (consecutive and random) and re-solves them jointly in both orders to escape shared-intermediate local minima.
