Model 19: Verified Multi-Source Frontier Portfolio & Lineage Bank

Merges and independently replays all downloaded public frontier datasets and kernel outputs (including alexchilton, goodpjw2008, ishankarnick, ozertuu, rosswade, asteriospanoras, georgymamarin, konbu17) alongside our own prior runs, selecting the strictly shortest valid program per puzzle (48 registers, positive integers <= value_limit, exact integer division, <= 4096 instructions, <= 131072 UTF-8 bytes per cell).

Also exports a multi-lineage value-set bank (Other/lineage_bank.jsonl) retaining up to 8 distinct DAG lineages per puzzle within best_len + 10 for downstream CP-SAT recombination and value-set search.

Reproduce:
1. PYTHONPATH=Other /home/agy2/venv/bin/python Other/download_frontier.py
2. /home/agy2/venv/bin/python Model/model19/merge_frontier.py
3. PYTHONPATH=Other /home/agy2/venv/bin/python -c "from validator import validate_submission; print(validate_submission('Data/competition/puzzles.csv', 'Model/model19/submission.csv'))"
