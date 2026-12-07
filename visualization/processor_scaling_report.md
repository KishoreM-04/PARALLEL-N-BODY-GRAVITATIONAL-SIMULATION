# Parallel N-Body Processor Scaling Report

- **Bodies (N):** 120  |  **Steps:** 100  |  **dt:** 0.35
- **Source:** Analytical Scaling Model

| P | Bodies/Core | Imbalance | Cross-Rank Comm | T_mpi (ms) | Measured Speedup | Measured Eff % | Amdahl S (Eff %) | Gustafson S | Observation |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 120 | 0.0% | 0.0% | -- | -- | -- | 1.0x (100.0%) | 1.0x | Baseline single-process execution (no parallel speedup). |
| 2 | 60 | 0.0% | 50.4% | -- | -- | -- | 1.97x (98.5%) | 1.985x | Balanced workload; MPI sync scales as O(log P). |
| 4 | 30 | 0.0% | 75.6% | -- | -- | -- | 3.828x (95.7%) | 3.955x | Balanced workload; MPI sync scales as O(log P). |
| 6 | 20 | 0.0% | 84.0% | -- | -- | -- | 5.581x (93.0%) | 5.925x | Balanced workload; MPI sync scales as O(log P). |
| 8 | 15 | 0.0% | 88.2% | -- | -- | -- | 7.24x (90.5%) | 7.895x | Balanced workload; MPI sync scales as O(log P). |
