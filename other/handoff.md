# Handoff: Santa 2026 - The Elf Calculator

## 1. Task & Current Score
- **Competition:** Kaggle — *Santa 2026 - The Elf Calculator* (`santa-2026`)
  - `Data/competition/puzzles.csv`: 1,000 scored puzzles
  - `Data/competition/practice_puzzles.csv`: 200 practice puzzles (with `family`, `design_tier`, `lower_bound`)
- **Objective:** Minimize total arithmetic instructions across all 1,000 scored puzzles.
  - Constraints: 48 registers (`0..47`), operations `+`, `-`, `*`, `/` (exact integer division), all intermediate and final values positive integers in `[1, value_limit]` (up to $10^{18}$), max `4096` instructions per puzzle.
- **Baselines & Leaderboard Reference:**
  - `sample_submission.csv`: **1,490,379** steps
  - Leaderboard #1 (`ghostmaxxx`, as of 2026-11-24): **125,182** steps (Top 20: **127,460**)
  - **Best verified Kaggle Public LB:** **192,108** (`model16`, `ref: 58863718`)
  - **Best local solver run:** **190,555** (`model18`, `Other/solver18.exe`, ~360.2s on 8 local CPU cores; not yet submitted)

---

## 2. Model Progression

| Model | Key Technique | Local CV (`puzzles.csv`) | Kaggle Public LB | Source |
| :--- | :--- | :---: | :---: | :--- |
| `sample_submission` | Baseline | 1,490,379 | — | `Data/competition/sample_submission.csv` |
| `model1` | Backward-decomposition DAG + DCE | 473,034 | 473,034 | `Model/model1/solver.py` |
| `model4` | Register-pressure topological scheduler + rematerialization + depth-18 | 284,167 | 284,167 | `Model/model4/solver.py` |
| `model5` | Small-table BFS (`4096`) + prime factoring + log-cost heuristic | 266,761 | 266,761 | `Model/model5/solver.py` |
| `model6` | 4-strategy portfolio + 2-step MITM | 241,542 | 241,542 | `Model/model6/solver.py` |
| `model8` | Bisect-accelerated 8-strategy portfolio + pairwise GCDs + subtree LNS | 236,448 | 236,448 | `Model/model8/solver.py` |
| `model10` | Expanded divisors + 1-step-product divisors + OR-Tools CP-SAT + target LNS | 223,320 (239,595 on disk) | 223,320 | `Model/model10/solver.py` |
| `model11` | Warm-started Pollard-Rho factoring + full LNS re-solve + CP-SAT | 219,686 | 219,686 | `Model/model11/solver.py` |
| `model12` | 3-step MITM + multi-pass LNS + 4 randomized restarts + CP-SAT | 215,201 | 215,201 | `Model/model12/solver.py` |
| `model13` | Focused deep search (`budget=650`, `top_k=5`, 10 restarts) on hard puzzles | 209,569 | 209,569 | `Model/model13/solver.py` |
| `model14` | C++17 (`-O3`, `__int128`) 20 restarts + 8k table + 3-step MITM + LNS | 197,848 / 198,153 | 198,153 | `Model/model14/solver.cpp` |
| `model15` | C++17 32k small-table + 80 restarts + 5 heuristic weights + intermediate LNS | 192,161 | — | `Model/model15/solver.cpp` |
| `model16` | C++17 64k small-table + 3-step MITM + 40 restarts + 2-target pair LNS | 192,108 | 192,108 | `Model/model16/solver.cpp` |
| `model17` | C++17 smooth-neighbor factoring (`x +/- k`) + 200 1-step divisors + 25 restarts | 192,166 | — | `Model/model17/solver.cpp` |
| `model18` | C++17 **non-descendant target LNS** (fixes `other_need` skip) + pair LNS | **190,555** | — | `Model/model18/solver.cpp` |

*(Note: `model2`, `model3`, `model7`, `model9` were exploratory/regressed runs kept for reference.)*

---

## 3. Workspace Layout & Key Tools
Root directory (`y:\Santa 2026 - The Elf Calculator`) contains `AGENTS.md`, `.gitignore`, `.git/`, and three folders:
- `Data/competition/`: `puzzles.csv`, `practice_puzzles.csv`, `sample_submission.csv`.
- `Model/model1..model18/`: Each folder contains `readme.txt`, `solver.py` or `solver.cpp`, and `score.txt` / `submission.csv` where generated.
  - `model1`–`model10` have `submission.csv` on disk.
  - `model11`–`model18` have source code + precompiled executables `Other/solver14.exe`–`Other/solver18.exe`.
  - To regenerate `Model/model18/submission.csv` locally:
    ```powershell
    Other\solver18.exe Data/competition/puzzles.csv Model/model10/submission.csv Model/model18/submission.csv 8
    ```
- `Other/`:
  - `.env`: API keys (Kaggle accounts, Vast.ai, OpenRouter, Discord bot).
  - `env_loader.py`: Custom `.env` parser (needed because Kaggle key names contain `@` and `.`).
  - `validator.py`: Exact local Elf Calculator simulator (`validate_submission`), 100% matching Kaggle scoring.
  - `submit.py`: Submits to Kaggle using `KAGGLE_API_KEY_yodharinmonplub@actuarialtutor.org`.
  - `discord_dm.py`: Sends/reads Discord DMs with user `yodharin`.
  - `vast_check.py`, `vast_rent.py`, `vast_destroy.py`: Vast.ai management scripts.
  - `solver14.exe`–`solver18.exe`: Precompiled C++17 binaries.

---

## 4. Environment & Infrastructure Notes
- **Local PC:** Windows, 8 CPU cores, no GPU/CUDA, Python 3.12 (`numpy`, `pandas`, `ortools`, `numba`, `ziglang`, `requests`).
- **Local C++17 Compilation:** Use `ziglang` (no `g++`/`msvc` installed):
  ```powershell
  python -m ziglang c++ -O3 -std=c++17 Model/model18/solver.cpp -o Other/solver18.exe
  ```
- **Vast.ai:** Account `monplubyodharin@gmail.com` currently has `$0` credit; previous instance `35570425` was destroyed.
- **Git:** Local repo initialized on `master` (`.gitignore` excludes `Other/.env`, `Data/`, `*.exe`). No GitHub remote is configured yet.
- **PowerShell / Drive Pitfalls:**
  - Use `;` instead of `&&` in PowerShell commands.
  - Avoid `python -c "..."` with nested quotes in PowerShell; write `.py` scripts in `Other/` instead.
  - `Y:\` is a network/shared drive (`//yodharin/drive_2/...`); large `submission.csv` writes can take a few seconds to flush before `validator.py` or `submit.py` sees them.

---

## 5. Bottlenecks & Recommended Next Steps (190k -> <125k)
- **Where the steps live (`model16` breakdown):**
  - `max_t < 1e9` (147 puzzles): 14,563 steps (mean **99.1**)
  - `1e9 <= max_t < 1e14` (252 puzzles): 43,299 steps (mean **171.8**)
  - `max_t >= 1e14` (601 puzzles): **134,246 steps** (mean **223.4**) — **70% of total score**.
- **Immediate Quick Win:**
  1. Run `Other\solver18.exe Data/competition/puzzles.csv Model/model10/submission.csv Model/model18/submission.csv 8` (~6 min), validate with `Other/validator.py`, and submit via `Other/submit.py` to lock in **~190,555** on Kaggle.
- **Algorithmic Breakthroughs Needed for <150k:**
  1. **Joint Multi-Target Beam Search over Value DAGs:** `model14`–`model18` plateaued around ~190k–192k because all rely on per-target greedy recursive `divmod(x, d)` (`rec()`). Building a shared value backbone jointly across all ~30 targets (forward/bidirectional beam search) is the biggest missing lever.
  2. **2-Step Intermediate Replacement + Subtree SA:** Extend `optimize_dag_intermediate` in `solver.cpp` to check 2-step non-descendant replacements (`find_two_step`) when a node has exclusive cost $\ge 3$, and add Simulated Annealing that rewrites high-fanout helper nodes and re-derives dependent subtrees.
  3. **Pooled C++ -> OR-Tools CP-SAT Recipe Graph:** Export candidate recipes from multiple diverse C++ runs and solve exact subset selection with `ortools` CP-SAT (`model10` showed CP-SAT helps when given strong, diverse candidate DAGs).
  4. **Free Compute Scaling:** If heavier search is needed, shard the 1,000 puzzles across the 4 non-submission Kaggle accounts' free CPU kernels (`g++ -O3`, 4 cores each = 16 cores, zero GPU quota used).
