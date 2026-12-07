Model 18: C++17 Solver with Non-Descendant Target LNS (Fixes LNS Skip Bug) + 2-Step Intermediate Replacement

Major bugfix & upgrade over model16/17 (~192,108):
1. Fixes LNS target-skipping: previously `if (other_need[tid]) continue;` skipped ~50% of targets whenever another target depended on them. Model 18 computes the exact descendant set `desc(t)` and re-solves `t` using all non-descendant nodes, then re-attaches `desc(t)` if strictly fewer ops are needed.
2. Upgrades `optimize_dag_intermediate` to check 2-step non-descendant replacements (`find_two_step`) whenever a node has exclusive cost >= 3 (e.g. an exclusive parent with an exclusive grandparent).
3. Warm-starts from model17 (192,166) and runs 30 diverse restarts + 3-pass non-descendant LNS + 40-pair joint LNS.
