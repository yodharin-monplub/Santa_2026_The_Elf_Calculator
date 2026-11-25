Model 21: Cross-Lineage OR-Tools CP-SAT Recombination + Belady Remat Scheduler

Combines recipes across all distinct DAG lineages in Other/lineage_bank.jsonl + cross_recipes + top-1500 bridge_recipes, and solves the free-order acyclic selection MIP in OR-Tools CP-SAT with warm hints from model19, falling back to randomized pressure-aware list scheduling and Belady spill-and-rematerialization.

Pilot result (40 puzzles, <=175 steps, 12s/puzzle): 38 FEASIBLE_same, 2 UNKNOWN, 0 wins. Public frontier lineages are already locally optimal over cross/1-step-bridge combinations; recorded as diagnostic negative result and moved on to value-set annealing (model20).
