Model 2: Dynamic 1-Step/2-Step Meet-in-the-Middle + Greedy Target Ordering + Difference/Divisor Beam Search

Improvements over model1:
1. Maintains a dynamic 1-step reachable dictionary `one_step` from current DAG values V, enabling instant 1-step and 2-step Meet-in-the-Middle (MITM) lookups.
2. Adds inter-target / existing-value difference & sum reductions (x = v + delta, x = v - delta when |delta| << x) so close targets (like in `shared` and `mixed`) are solved in a few steps.
3. Expands candidate divisors to include both V and 1-step products/sums, and recursively solves remainders using the same MITM + beam solver instead of falling back to binary for medium remainders.
4. Greedy target ordering: at each step, solves the remaining target with the lowest cost from the current DAG, maximizing intermediate sharing across targets.
5. Exact DCE + liveness-based 48-register allocation + full local validation.
