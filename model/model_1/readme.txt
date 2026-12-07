Model 1: Baseline Backward-Decomposition DAG Solver + Liveness Register Allocator + DCE

Approach:
1. Build a small seed pool from starting_values: add `1` (via s0 / s0 if 1 not present), and 1-step combinations of starting values (up to a small cap).
2. Sort targets ascending (or by estimated difficulty) and solve each target using a fast beam search over backward arithmetic reductions:
   - Exact 1-step check against current DAG values V (hash set + sorted list for +, -, *, /).
   - Backward reduction using large values d in V (e.g. starting values and their products/powers):
     x -> x // d (with remainder r = x % d) or (x // d + 1) (with deficit d - r), recursively solving x // d and r if not in V.
   - Fallback to binary/small-base decomposition using `1` and `2` if needed, so 100% of puzzles are guaranteed to be solved.
3. Merge all target derivations into a single DAG, run Dead-Code Elimination (DCE) to remove unused nodes, and perform linear-scan / greedy liveness-based register allocation onto the 48 registers (with spilling/recomputation fallback if >48 live values ever occur).
4. Validate every single puzzle with the exact Elf Calculator simulator.
