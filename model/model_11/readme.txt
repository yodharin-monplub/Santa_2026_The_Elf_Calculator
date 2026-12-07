Model 11: Warm-Started Deep Optimizer (Pollard-Rho Factoring + Wide-Beam Search + Full LNS Re-Solve + CP-SAT)

Improvements over model10 (223,320):
1. Warm-starts from model10's verified programs (guaranteeing <= 223,320) and parses each existing program back into a DAG for further LNS optimization.
2. Adds Pollard-Rho + Miller-Rabin exact factoring for 64-bit integers so any composite target/quotient (even with factors > 97) can be factored cleanly.
3. Expands small_table BFS to limit=4096, max_steps=4 with small-number prioritization so 1..512 are densely covered in 1-4 steps.
4. Upgrades Target-Level LNS (`lns_full_resolve_rec`) to run full recursive/MITM re-synthesis on `red_dag` (instead of stopping at 2-step MITM), plus a wide-budget (budget=500, cands[:5]) strategy + CP-SAT over all discovered DAGs.
