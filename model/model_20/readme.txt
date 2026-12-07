Model 20: triwalk_pp Upgraded Value-Set Annealing Engine

Upgrades over vanilla triwalk:
1. Multi-lineage value-set crossover (inline A-blocks from Other/lineage_bank.jsonl) with MV=768, MT=32768.
2. 3-stage 48-register scheduler: fast pressure-aware list scheduling + bottleneck-focused SA + selective Belady spill-and-rematerialization fallback, plus --sched-only mode.
3. Upgraded rebuildMove(): removes 2^40 cutoff, widens A*B+-R window to [-6,6], adds exact quotient-remainder scan over K.
4. PairTable hot-candidate sampling (cnt >= 3) + 21-bit table for large sets.
5. Exact built-in verifyProgram() referee on every emitted program.

32-puzzle A/B benchmark (45s/puzzle): reduced schedFail from 33 to 27 and yielded 3 distinct wins merged into 128,137.
24-minute 8-core sweep (192 puzzles, 60s/puzzle): improved scored_0624 (mixed 103->102) reaching 128,136 (-4 below 128,140 public frontier).

Reproduce:
1. /home/agy2/venv/bin/python -m ziglang c++ -O3 -std=c++20 -march=native -IOther/compat Model/model20/triwalk_pp.cpp -o Other/bin/triwalk_pp
2. /home/agy2/venv/bin/python Model/model20/driver.py --base Model/model19/submission.csv --out Model/model20/submission.csv --secs 60 --jobs 8 --budget 1400
3. PYTHONPATH=Other /home/agy2/venv/bin/python -c "from validator import validate_submission; print(validate_submission('Data/competition/puzzles.csv', 'Model/model20/submission.csv'))"
