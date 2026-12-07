Model 22: Register-Aware Fresh Constructive Solver (synth22_v2) + triwalk_v2 Crossover Pilot

Source: Model/model22/synth.cpp (compiled to Other/bin/synth22)
Driver: Other/pilot_m22.py

Method:
- Lazy DAG & sorted near-subtraction / bit-shift reductions combined with 3-op abs(v - a*b) decomposition, R2 op R0 / R1 op R1 terminal MITM, dynamic target ordering options (order=0/1/2/3), and multi-trial cost-aware Belady register allocator.
- Piloted 6 fast configs across 16 hard puzzles (8 independent, 8 mixed) on 8 CPU cores (359.8s), followed by 60s triwalk_v2 crossover seeded with model20 + fresh synth22 A-blocks (120.6s).
