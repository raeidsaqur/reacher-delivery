# Reference controls

Acceptance rates with 95% Wilson intervals for 300 seeds per v1 configuration. The clock control also receives the persistent Switch signal flag, beyond the one-step pulse. Run `python scripts/acceptance_rates.py --csv rates.csv` from the repository root.

| horizon | distractors | task | policy | accepted | rate [95% CI] | final progress > 0 | steps to accept (median, p95) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 60 | 4 | Sequence1 | random | 33/300 | 0.110 [0.079, 0.150] | 0.110 | 29, 58 |
| 60 | 4 | Sequence1 | oracle | 300/300 | 1.000 [0.987, 1.000] | 1.000 | 9, 12 |
| 60 | 4 | Sequence1 | reverse_cycle | 0/300 | 0.000 [0.000, 0.013] | 0.000 | — |
| 60 | 4 | Sequence1 | random_order | 300/300 | 1.000 [0.987, 1.000] | 1.000 | 9, 12 |
| 60 | 4 | Sequence1 | clock | 300/300 | 1.000 [0.987, 1.000] | 1.000 | 9, 12 |
| 60 | 4 | Sequence2 | random | 4/300 | 0.013 [0.005, 0.034] | 0.073 | 28, 38 |
| 60 | 4 | Sequence2 | oracle | 300/300 | 1.000 [0.987, 1.000] | 1.000 | 18, 22 |
| 60 | 4 | Sequence2 | reverse_cycle | 0/300 | 0.000 [0.000, 0.013] | 0.000 | — |
| 60 | 4 | Sequence2 | random_order | 141/300 | 0.470 [0.414, 0.527] | 0.470 | 18, 22 |
| 60 | 4 | Sequence2 | clock | 300/300 | 1.000 [0.987, 1.000] | 1.000 | 39, 42 |
| 60 | 4 | Sequence3 | random | 0/300 | 0.000 [0.000, 0.013] | 0.073 | — |
| 60 | 4 | Sequence3 | oracle | 300/300 | 1.000 [0.987, 1.000] | 1.000 | 27, 32 |
| 60 | 4 | Sequence3 | reverse_cycle | 0/300 | 0.000 [0.000, 0.013] | 0.000 | — |
| 60 | 4 | Sequence3 | random_order | 52/300 | 0.173 [0.135, 0.220] | 0.173 | 26, 31 |
| 60 | 4 | Sequence3 | clock | 298/300 | 0.993 [0.976, 0.998] | 0.993 | 49, 51 |
| 60 | 4 | Sequence4 | random | 0/300 | 0.000 [0.000, 0.013] | 0.073 | — |
| 60 | 4 | Sequence4 | oracle | 300/300 | 1.000 [0.987, 1.000] | 1.000 | 36, 41 |
| 60 | 4 | Sequence4 | reverse_cycle | 0/300 | 0.000 [0.000, 0.013] | 0.000 | — |
| 60 | 4 | Sequence4 | random_order | 15/300 | 0.050 [0.031, 0.081] | 0.050 | 33, 40 |
| 60 | 4 | Sequence4 | clock | 297/300 | 0.990 [0.971, 0.997] | 0.990 | 54, 57 |
| 60 | 4 | Switch | random | 1/300 | 0.003 [0.001, 0.019] | 0.073 | 19, 19 |
| 60 | 4 | Switch | oracle | 300/300 | 1.000 [0.987, 1.000] | 1.000 | 27, 32 |
| 60 | 4 | Switch | reverse_cycle | 0/300 | 0.000 [0.000, 0.013] | 0.000 | — |
| 60 | 4 | Switch | random_order | 17/300 | 0.057 [0.036, 0.089] | 0.057 | 29, 31 |
| 60 | 4 | Switch | clock | 297/300 | 0.990 [0.971, 0.997] | 0.990 | 49, 52 |
| 60 | 4 | Switch | blind_rbg | 160/300 | 0.533 [0.477, 0.589] | 0.533 | 27, 31 |
| 60 | 4 | Switch | blind_ryg | 140/300 | 0.467 [0.411, 0.523] | 0.467 | 27, 33 |
| 200 | 4 | Sequence1 | random | 63/300 | 0.210 [0.168, 0.260] | 0.210 | 59, 145 |
| 200 | 4 | Sequence1 | oracle | 300/300 | 1.000 [0.987, 1.000] | 1.000 | 9, 12 |
| 200 | 4 | Sequence1 | reverse_cycle | 0/300 | 0.000 [0.000, 0.013] | 0.000 | — |
| 200 | 4 | Sequence1 | random_order | 300/300 | 1.000 [0.987, 1.000] | 1.000 | 9, 12 |
| 200 | 4 | Sequence1 | clock | 300/300 | 1.000 [0.987, 1.000] | 1.000 | 9, 12 |
| 200 | 4 | Sequence2 | random | 17/300 | 0.057 [0.036, 0.089] | 0.083 | 86, 183 |
| 200 | 4 | Sequence2 | oracle | 300/300 | 1.000 [0.987, 1.000] | 1.000 | 18, 22 |
| 200 | 4 | Sequence2 | reverse_cycle | 0/300 | 0.000 [0.000, 0.013] | 0.000 | — |
| 200 | 4 | Sequence2 | random_order | 141/300 | 0.470 [0.414, 0.527] | 0.470 | 18, 22 |
| 200 | 4 | Sequence2 | clock | 300/300 | 1.000 [0.987, 1.000] | 1.000 | 109, 111 |
| 200 | 4 | Sequence3 | random | 1/300 | 0.003 [0.001, 0.019] | 0.047 | 105, 105 |
| 200 | 4 | Sequence3 | oracle | 300/300 | 1.000 [0.987, 1.000] | 1.000 | 27, 32 |
| 200 | 4 | Sequence3 | reverse_cycle | 0/300 | 0.000 [0.000, 0.013] | 0.000 | — |
| 200 | 4 | Sequence3 | random_order | 52/300 | 0.173 [0.135, 0.220] | 0.173 | 26, 31 |
| 200 | 4 | Sequence3 | clock | 298/300 | 0.993 [0.976, 0.998] | 0.993 | 143, 145 |
| 200 | 4 | Sequence4 | random | 0/300 | 0.000 [0.000, 0.013] | 0.047 | — |
| 200 | 4 | Sequence4 | oracle | 300/300 | 1.000 [0.987, 1.000] | 1.000 | 36, 41 |
| 200 | 4 | Sequence4 | reverse_cycle | 0/300 | 0.000 [0.000, 0.013] | 0.000 | — |
| 200 | 4 | Sequence4 | random_order | 15/300 | 0.050 [0.031, 0.081] | 0.050 | 33, 40 |
| 200 | 4 | Sequence4 | clock | 293/300 | 0.977 [0.953, 0.989] | 0.977 | 159, 162 |
| 200 | 4 | Switch | random | 2/300 | 0.007 [0.002, 0.024] | 0.050 | 90, 153 |
| 200 | 4 | Switch | oracle | 300/300 | 1.000 [0.987, 1.000] | 1.000 | 27, 32 |
| 200 | 4 | Switch | reverse_cycle | 0/300 | 0.000 [0.000, 0.013] | 0.000 | — |
| 200 | 4 | Switch | random_order | 17/300 | 0.057 [0.036, 0.089] | 0.057 | 29, 31 |
| 200 | 4 | Switch | clock | 298/300 | 0.993 [0.976, 0.998] | 0.993 | 143, 146 |
| 200 | 4 | Switch | blind_rbg | 160/300 | 0.533 [0.477, 0.589] | 0.533 | 27, 31 |
| 200 | 4 | Switch | blind_ryg | 140/300 | 0.467 [0.411, 0.523] | 0.467 | 27, 33 |

## Comparing two simulator stacks

The [reference counts](data/reference.csv) above use Linux x86-64, Python 3.12.15,
Gymnasium 1.2.3, MuJoCo 3.5.0 and NumPy 2.5.5. The [comparison run](data/compatibility.csv)
uses macOS arm64, Python 3.13.9, Gymnasium 1.4.0, MuJoCo 4.1.0 and NumPy 2.5.5.
Each sweep covers 16,200 episodes with seeds 0–299 per configuration.

Acceptance counts match in 50 of 54 configurations, including all oracle, random-action
and random-order runs. The four differences occur under the clock control.

| Task | Horizon | Reference successes | Comparison successes |
| --- | ---: | ---: | ---: |
| Sequence4 | 60 | 297 | 296 |
| Switch | 60 | 297 | 296 |
| Sequence4 | 200 | 293 | 295 |
| Switch | 200 | 298 | 296 |

Each count is out of 300. Several variables changed together, so these runs cannot
isolate a cause. Equal counts do not guarantee equal trajectories. Report the full
stack alongside results. To regenerate the reference table without rerunning the sweep,
install the evidence extra and run `python scripts/evidence.py docs/data/reference.csv generated`.
