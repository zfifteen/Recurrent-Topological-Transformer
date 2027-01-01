# Does fitting difficulty follow the graph or the edge order?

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
