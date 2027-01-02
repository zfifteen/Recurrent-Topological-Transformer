# Does fitting difficulty follow the graph or the edge order?

**Accuracy followed the order used in training. The ranking of easy
label assignments remained unresolved.** Reversing the order for training
restored high accuracy on reversed inputs and brought accuracy on the
original inputs back to about 50%. This happened with the correct
scheduling answers and with shuffled labels.

## Same graph, opposite result

AB BC DA and DA BC AB list the same conflicts. A valid two-slot schedule
for one works for the other. The decoder reads left to right, so reversing
the edge list changes the positions at which it encounters the same
meeting again. Each edge kept both its letters in the same order. The
[previous experiment](shuffle-structure.md) changed the list at scoring
time. Here we also changed it at training time.

| Batch | Labels | Trained on | Scored original | Scored reversed | Advantage for trained order, points (95% interval) |
| --- | --- | --- | ---: | ---: | ---: |
| First | True | Original | 74.06% | 50.94% | 23.13 (12.73 to 33.52) |
| First | True | Reversed | 49.61% | 72.58% | 22.97 (12.08 to 33.86) |
| First | Shuffled | Original | 74.03% | 49.57% | 24.46 (20.43 to 28.49) |
| First | Shuffled | Reversed | 50.16% | 75.53% | 25.37 (21.84 to 28.90) |
| Second | True | Original | 75.86% | 49.61% | 26.25 (15.39 to 37.11) |
| Second | True | Reversed | 49.22% | 69.84% | 20.63 (10.81 to 30.44) |
| Second | Shuffled | Original | 79.18% | 49.56% | 29.62 (25.09 to 34.14) |
| Second | Shuffled | Reversed | 50.41% | 83.63% | 33.21 (27.95 to 38.47) |

All eight comparisons passed the five-point and positive lower bound
criterion. Both orders supported fitting. The performance gain failed
to transfer in either direction, even on the very same graph families.
Reversal changed several positional relationships together. This trial
isolates the effect of reversing the list, leaving the exact internal
cue open.

## Did the easy shuffles stay easy?

We picked the three highest and three lowest scoring assignments in each
order on seeds 37 through 46, then compared those groups on seeds 47
through 56. We always scored models on their own training order here.
The question is whether knowing which assignments were easy predicts
which ones will be easy for other seeds.

| Top three minus bottom three, points (paired 95% interval) | First batch | Second batch |
| --- | ---: | ---: |
| Rank and evaluate in the same order, average of both directions | -1.61 (-11.44 to +8.21) | +6.46 (-2.00 to +14.91) |
| Rank in one order, evaluate in the other, average of both directions | +1.93 (-5.53 to +9.38) | +0.10 (-7.19 to +7.39) |
| Same minus across | -3.54 (-16.40 to +9.32) | +6.35 (-1.32 to +14.03) |

Neither stable graph-linked difficulty nor an order-specific ranking
passed the [decision rule](#plan-before-retraining-17-1). The same-order
comparison itself was uncertain. Losing the ranking after reversal alone
would therefore be weak evidence about its cause.

The means across all 20 seeds illustrate why the two questions differ.
On the first batch the original best and worst shuffles (6 and 2) went
from 84.77% and 65.47% to 75.86% and 74.77%. On the second the original
best and worst (3 and 8) went from 87.03% and 69.06% to 90.55% and
85.86%. Pearson correlations between the two sets of column means were
0.447 for nine shuffles and 0.081 for ten. These extremes were selected
using all seeds and are descriptive.

## Did reversal change fitting difficulty overall?

| Reversed fit minus original fit, each on its own order | First batch | Second batch |
| --- | ---: | ---: |
| True labels, points (95% interval) | -1.48 (-15.05 to +12.08) | -6.02 (-19.87 to +7.84) |
| Shuffled labels, points (95% interval) | +1.50 (-2.57 to +5.57) | +4.45 (-1.07 to +9.96) |
| Mean absolute change per true fit, points | 19.77 | 22.89 |
| Mean absolute change per shuffled fit, points | 23.76 | 23.45 |

Large changes in individual fits partly canceled in the averages.
For reversed training, true minus shuffled accuracy was -2.95 points
(-11.71 to +5.81) and -13.78 (-24.20 to -3.36). The latter favored
shuffled labels on this specific batch. True fits finishing below 0.68
nats went from 10 to 10 of 20 and 12 to 11 of 20. Shuffled counts went
from 108 to 109 of 180 and 130 to 149 of 200.

The next test is to alternate the two edge orders within the same
600-update budget and evaluate on a third fixed order of the same
training graphs. That would test whether exposure to variation teaches
invariance beyond memorizing two lists. Keep shuffled controls and the
held-out test lock.

## Reproduction and checks

We paired [420 original fits](../examples/crossed.tsv) and their
[reordered scores](../examples/shuffle-views.tsv) with [420 new
fits](../examples/reordered.tsv). In the new table, hits and loss at
150, 300 and 600 are on the reversed list. The last column gives
original-list hits at update 600. Column zero uses true labels. Every
new fit started from the same initialization as its original counterpart.
Recompute the statistics from the published tables with the
[crossed environment](crossed.md#decision-and-audit).

```sh
python -m rtt_train.reordered_summary
```

For a full reversed training run from a clean checkout, use the CPU
reference and compare against the saved Mac results. Floating-point
trajectories can differ on other hosts.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scheduling.py --joint --seed 17 --views 4
cmp examples/joint-manifest.json runs/joint/manifest.json
python -m rtt_train.reordered > runs/reordered.tsv
diff -u examples/reordered.tsv runs/reordered.tsv
```

Plan 3529f8c, [runner](../rtt_train/reordered.py) at 88c0ca8,
[analysis](../rtt_train/reordered_summary.py) at 4e40bff. Apple M1 Max,
32 GiB, macOS 27.3.1 arm64, Python 3.13.0, NumPy 2.3.5, PyTorch 2.10.0.
The new run took 2,807.83 wall seconds and 365.92 CPU minutes including
verification, scoring and saving weights. Maximum reported resident set
was 466 MB. Energy unmeasured.

The pinned manifest matched byte for byte. We checked the exact oriented
edge list and that a second reversal restores each prompt. A separate
audit reconstructed targets from the archived pair swaps, checked graph
identity and distinct patterns after tying names, and rescored all 840
models in both orders using the signed answer margin. All 1,680 hit
counts matched. Maximum new loss discrepancy was 2.23e-16 or less.
Independent interval calculations agreed. No validation or test scoring.

## Plan before retraining (#17, #1)

Starting from 33fa986, compare the [original grid](crossed.md) with a
new fit for each cell. Reverse the sequence of edges within each prompt,
preserving endpoint orientation, letter assignment, graph, target, row
order and batch. This is exactly the list reversal in the [fixed-weight
test](shuffle-structure.md). Use the same seeds 37 through 56, full
label table, 9 and 10 distinct controls, true labels, initial weights,
NumPy check, CPU float64 decoder and 600 full-batch Adam updates at
0.005. No taper, selection, validation or held-out scoring. Save the 420
final weight sets and results at 150, 300 and 600. Budget 600 CPU minutes,
eight independent one-thread workers, 4 GiB each. Energy unmeasured.

1. **Does performance follow the trained order?** Cross train order
   with scoring order at step 600. Compare original versus reversed
   scoring for original training, then reversed versus original scoring
   for reversed training. Predict both advantages at least five points
   with positive lower two-sided 95% paired t bounds on both batches
   for truth and shuffled labels separately. The original direction is
   already known. Also compare the two in-order accuracies and the
   true-minus-control gap after retraining.
2. **Do the same label assignments stay easy?** Use only shuffled columns.
   For each order rank by mean in-order accuracy on seeds 37 to 46.
   Break ties by earlier column. Score its top three minus bottom three on
   seeds 47 to 56 in each training order. Compare the average of the two
   same-order gaps with the average of the two cross-order gaps, paired
   within evaluation seed. A cross-order gap of at least five points
   with positive lower 95% bound on both batches supports stable difficulty
   across orders. The same threshold on the same-order gap and its excess
   over the cross-order gap supports order-specific difficulty. Allow both
   or neither. If rankings fail to repeat even within an order, leave the
   source of their variation unresolved. These splits reuse previously
   inspected original data.
3. Report the correlation of the two full column means, original extremes
   after reversal, mean absolute change in matched cell accuracy and final
   loss counts as descriptive checks. Average shuffled cells within seed
   before paired intervals. Use 20 seeds (19 df) for accuracy comparisons
   and 10 (9 df) for ranking. All results condition on two batches and
   one fixed reversal. New presentations of fitted graphs are not unseen
   graph families.
