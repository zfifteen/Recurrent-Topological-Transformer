# True labels tied the shuffled average on the original batch

**The reported accuracy advantage did not survive the full comparison.** The original 64 prompts gave a lead of 0.035 percentage points. On the next 64, true labels trailed by 3.32 points. On each batch true labels beat the mean of the controls for ten seeds and lost for ten. Neither batch met the prespecified five-point threshold or had a positive lower confidence bound.

| Training batch | True | Mean shuffled | True minus shuffled, points | Paired 95% interval | True loss below 0.68 |
| --- | ---: | ---: | ---: | ---: | ---: |
| First 64 | 74.06% | 74.03% | +0.03 | -10.86 to +10.93 | 10/20 |
| Next 64 | 75.86% | 79.18% | -3.32 | -11.95 to +5.31 | 12/20 |
| Equal batch weights within each seed | 74.96% | 76.60% | -1.64 | -9.13 to +5.85 | |

On the first batch, truth gave 948 hits out of 1,280. The nine controls gave 8,528 hits in total, an average of 947.56 out of 1,280. The entire observed advantage amounts to **less than half a hit across the 20 seeds**. True and shuffled fits also reached 100% equally frequently, 7/20 and 63/180. On batch two the hit totals were 971/1,280 versus 10,135/12,800, with 6/20 and 84/200 perfect fits.

The controls finished below 0.68 nats in 108/180 and 130/200 fits. The true fits reached the required 12/20 on the second batch alone. The original batch's true losses were already known before filling the grid. Mean final cross-entropy was 0.4271 versus 0.3838 nats on the first batch and 0.3928 versus 0.3128 on the second, true versus shuffled.

[Which shuffles were easier to fit?](shuffle-structure.md) The same weights scored near chance when we reversed the order of the edges.

## Sensitivity to the examples and the shuffle

The two originally cited seeds, 37 and 47, still favored truth on the first batch against the mean shuffled fit by 27.43 and 5.21 points. Removing both together gave -1.77 points on the remaining 18 seeds (95% interval -13.51 to +9.96) and -2.12 on the second batch (-11.62 to +7.38).

| Original column | First batch shuffled accuracy | First gap, points | Second batch shuffled accuracy | Second gap, points |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 80.00% | -5.94 | 84.06% | -8.20 |
| 2 | 65.47% | +8.59 | 77.81% | -1.95 |
| 3 | 74.30% | -0.23 | 87.03% | -11.17 |
| 4 | 68.59% | +5.47 | 82.27% | -6.41 |
| 5 | 74.30% | -0.23 | 83.98% | -8.12 |
| 6 | 84.77% | -10.70 | 78.05% | -2.19 |
| 7 | Complement of 2 | | 79.38% | -3.52 |
| 8 | 68.83% | +5.23 | 69.06% | +6.80 |
| 9 | 73.05% | +1.02 | 70.78% | +5.08 |
| 10 | 76.95% | -2.89 | 79.38% | -3.52 |

Holding the original prompts and all seeds fixed, the choice of a single control shifted the gap from -10.70 to +8.59 points. With one column at a time removed from the full comparison, the first-batch gap stayed between -1.04 and +1.38, and the second between -4.44 and -2.45. Restricting both batches to identical column indices (skip 7 on both) gave +0.03 and -3.30. The columns reflect the original swaps for the pairs present in each batch.

## Design and limits

Each seed 37 through 56 used the original two disjoint batches separately. Within a batch every seed received exactly the same control assignments. Each swap exchanges the labels of two matched graph families, retaining all four views of each family. We used the first occurrence of each distinct partition up to binary class reversal. Column 7 on batch one reverses every bit of column 2. We excluded it before training to avoid double weighting that partition. No numerical equivalence of training trajectories under inversion is assumed. We considered the original ten candidate columns.

The reference decoder used all earlier keys, width 24, four passes, the original zero head, gains and repeated-name bias of one. Each fit used the same ordered 64 prompts and 600 full-batch Adam updates at 0.005, with CPU float64 and one thread. Each fit was scored against its own targets at exactly step 600. We used one true fit per seed per batch, averaged controls within seed, then computed two-sided Student t intervals on the 20 paired differences (19 degrees of freedom). The combined contrast averages the two differences within each seed before forming the interval. Intervals condition on these prompts and these control assignments. A five-point population advantage remains inside the combined interval. The measurements concern training fit. No validation or held-out test data were scored.


## Decision and audit

This exploratory follow-up to [the original run](fit-loss.md) used previously
inspected data. Before filling the grid we required a lead of at least five
points, a positive lower paired 95% bound and at least 12 true fits below
0.68 nats on each batch. We also specified the exclusions and equal-batch
average above. The first batch's known loss count already missed that
criterion. The accuracy comparison remained open.

On faba341, we verified 56 archived fits and ran the remaining 364,
including 20 previously measured controls without saved weights. An initial
job-count check stopped before training and was corrected to 200 + 220
minus 56. The manifest matched. Independent signed-margin scoring from
the original pair swaps reproduced all 420 hit counts and losses to
2.23e-16. All 20 repeated controls matched the original records at
150, 300, 600 and the first loss crossing.

The [420 records](../examples/crossed.tsv) keep all seeds, including
failed fits. Column zero is truth. A first crossing of `None` means
the fitting loss never fell below 0.68. Recalculate the intervals with
PyTorch 2.10.0 and the repository requirements.

```sh
python -m rtt_train.crossed_summary
```

To rerun all 420 fits from scratch, including the 56 originally reused,
use the [same loop](../rtt_train/fit_loss.py) on a CPU. The
[runner](../rtt_train/crossed.py) needs no private checkpoints.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scheduling.py --joint --seed 17 --views 4
cmp examples/joint-manifest.json runs/joint/manifest.json
python -m rtt_train.crossed > runs/crossed.tsv
diff -u examples/crossed.tsv runs/crossed.tsv
```

Reference host was Apple M1 Max, macOS 27.3.1 arm64, Python 3.13.0,
NumPy 2.3.5 and PyTorch 2.10.0. Eight one-thread workers took 2,794.21
wall seconds and 319.93 CPU minutes for 364 fits against a 480 CPU minute
budget with 4 GiB per worker. Energy was unmeasured. Floating-point
trajectories can differ across hosts. No validation or test scoring.
