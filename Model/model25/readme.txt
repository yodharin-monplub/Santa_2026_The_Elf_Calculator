Model 25: Two Beyond-Frontier Optimizers (25A Sub-DAG Bridge Rewriter + 25B Colab L4 Full Depth-6 & Shared-Bridge Pilot)

Sources:
- 25A (CPU): Model/model25/subdag_opt.cpp -> compiled to Other/bin/subdag_opt
  Driver: Other/pilot_m25_cpu.py
- 25B (GPU): Model/model25/gpu_joint_bridge.py
  Helper: Other/prepare_m25_gpu.py

Method:
- Model 25A (subdag_opt): Exact internal non-target sub-DAG 2->1, 3->1, and 3->2 (parallel R1xR1 and chained R1->R2) bridge rewriter using O(N^2) cached R1 witnesses, inverse candidate intersections Sw[w], 1->1 plateau perturbations, 3-stage 48-register scheduler with Belady remat, and built-in verifyProgram.
- Model 25B (gpu_joint_bridge): Colab NVIDIA L4 GPU exact full depth-6 cone replacement (ALL inv1(T, V') against R1xR2 and R2xR2 + quotient-remainder) and multi-target shared-bridge Inv2(T1) & Inv2(T2) & (R1 u R2) collision search.
