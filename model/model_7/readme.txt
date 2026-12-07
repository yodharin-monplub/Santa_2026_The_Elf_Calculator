Model 7: Multi-Strategy Recipe Graph + Cross-Strategy 1-Step Shortcut Discovery + OR-Tools CP-SAT Exact Optimizer + Remat Compiler

Improvements over model6 (241,542):
1. Pools all values V and recipes (op, a, b -> res) discovered across 4 diverse strategies per puzzle.
2. Runs a fast cross-strategy 1-step shortcut scan over the pooled value set V to discover new (a op b = v) recipes that span across different strategies' intermediates.
3. Solves an exact Integer/Constraint Program (OR-Tools CP-SAT) with acyclicity rank constraints to select the globally minimum-cost subset of recipes that produces all targets.
4. Compiles the optimal CP-SAT DAG with register-pressure-aware topological scheduling + rematerialization, falling back to the best individual strategy if ever needed.
