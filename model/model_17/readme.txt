Model 17: C++17 Solver with Smooth-Neighbor Factoring (x +/- k) + Expanded 1-Step Divisors + 80 Restarts + Joint Pair LNS

Improvements over model16 (192,108):
1. Warm-starts from model16's verified programs (<= 192,108 guaranteed).
2. Smooth-Neighbor Factoring: in addition to factoring x, checks trial-division + Pollard-Rho factors of (x +/- k) for small cheap k in {1,2,3,4,5,6,8,10,12,16} so near-smooth targets/quotients decompose cleanly.
3. Expands 1-step product divisors (`one_divs`) from 35 to 250 (top largest + strided sample) for much higher hit rate in `x = q * d + r`.
4. Runs 80 diverse restarts (budget=1200, top_k=7) + 3-pass single-target LNS + 40-pair joint LNS + intermediate-node LNS.
