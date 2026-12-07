Model 49 - GPU D2 v3 Dual-T4 Shard 3 + Public p32 (125,061) Harvest (125,058 -> 125,046)

Method:
- Fixed multi-GPU cudaSetDevice(deviceId) OpenMP bug in other/solvers/gpu_d2_triwalk_v3.cu and added cross-island shared incumbent broadcast, +180s cascade timer, target-difference shifts, and low-Jaccard A-program emission on Kaggle Dual-T4 workers.
- Harvested completed Shard 3 (anthonysean/s26-m49-w2-gpu-d2-shard-3, both g0 & g1 running cleanly rc=0), yielding 5 exclusive GPU D2 v3 wins (-5 ops) plus 91 brand-new low-Jaccard (< 0.82) A-programs.
- Generated 810 verified <=48-register Hybrid (A x B) target-cone crossover genomes (other/m49_hybrids.jsonl: 226 ex=0, 284 ex=1, 300 ex=2..3) and enriched other/lineage_bank.jsonl (+510 new verified candidates; 8.98 diverse lineages/puzzle).
- Merged Model 48 (125,058), Dec 7 11:30 UTC public frontier (125,061 via data/external/kernels_p32/alexchilton_125061.csv), and GPU D2 v3 Wave-2 Shard 3 wins with full 48-register replay verification (other/validator.py).

Result:
- Total instructions: 125,046 (1000/1000 valid, 0 errors, 0 regressions vs Model 48)
- Lead vs 125,061 public frontier: -15 ops strictly ahead across 14 exclusive puzzles (scored_0115 from M47; 8 GPU Wave-1 wins; 5 GPU Wave-2 Shard 3 wins: scored_0363, 0442, 0452, 0507, 0849).
- Delta vs Model 48 (125,058): -12 ops across 10 puzzles (independent -6 / 5p, mixed -6 / 5p).

Reproduce: /home/ai3/.venv_santa/bin/python model/model_49/model.py
