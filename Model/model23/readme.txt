Model 23: Colab L4 GPU MITM Cone Destroyer & Constructive Synthesis Pilot

Source: Model/model23/gpu_pilot.py
Helper: Other/prepare_gpu_pilot.py, Other/gpu_pilot_data.json

Method:
- Custom CUDA RawModule (CuPy) building 1-step (R1, up to ~84k entries) and 2-step (R2, up to ~23.8M entries) hash tables on NVIDIA L4 GPU (23 GB VRAM).
- Experiment A: Depth-5 & restricted depth-6 (quotient-remainder + top-24 inverse probes) single-target exclusive-cone replacement on 8 hard independent puzzles (32 targets with priv >= 6).
- Experiment B: GPU fresh constructive synthesis on 4 core 60-bit independent puzzles.
