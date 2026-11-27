Model 36 — Santa 2026 (The Elf Calculator)
Verified Total Instructions: 127,301 (-14 vs Model 35's 127,315; -27 vs 127,328 public frontier)
Kaggle Submission Ref: 59001918

Sources & Components:
1. Model/model36/merge_p20.py:
   - Merged Model/model35/submission.csv (127,315), Data/external/kernels_p20/ (goodpjw2008, ishankarnick, viktorbarbarich 127,328),
     Colab Wave G (triwalk_v6 two-phase spare->cold, 245 runs, 6 wins -8 ops),
     Colab Wave H (triwalk_v6 alt-lineage mixed/indep, 155 runs, 1 win -1 op),
     and Local 4-core M35 fleet (182 runs, 1 win -1 op via lns_p34 on scored_0456).
   - Updated Other/lineage_bank.jsonl (avg 5.36 lineages/puzzle, 990/1000 with >=2 lineages).
2. Model/model36/gpu_mitm6.py:
   - Exact depth-6 GPU MITM (GPUMITM6 extending GPUMITM2 with shape6_r1_r1_r2 and shape6_p_r2_r2 + verify_chain).
   - Verified on Colab Tesla T4 (219 depth-6 hits across 25 puzzles in 25m pilot, 0 errors).

Reproducibility:
  python Model/model36/merge_p20.py
