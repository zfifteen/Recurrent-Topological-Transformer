# What makes one shuffle easier to fit?

## Plan before structural scoring

Use the [crossed training fits](crossed.md) on the same two disjoint
batches. This is exploratory. Their accuracies are already known. Compare
only the nine and ten distinct shuffled partitions, with truth separate.
Use all 20 seeds, the original step 600 hits, and the same weight per
partition within each seed. No additional training, validation or test
scoring. Budget ten CPU minutes, one float64 thread, 4 GiB. Energy unmeasured.

1. Do easy assignments repeat? Rank by mean accuracy on seeds 37 to 46.
   Compare the top three versus bottom three on 47 to 56, resolving ties
   by earlier column. Require at least five points with a positive lower
   paired 95% t bound on both batches. Report the correlation between
   the two groups' column means. Decompose the observed variation into
   additive seed, partition and residual shares. One observation per
   cell leaves interaction and noise inseparable.
2. Graph hypothesis. When labels separate graphs by their cycle lengths,
   the decoder fits them more readily. Score each partition by squared
   distance between its two class means of undirected simple cycle counts
   by length. Check agreement on all four views and exact cancellation
   of the matched properties. Compare to shortest-path distance counts,
   a presentation control (which pairs of byte positions share a name)
   and initial final-state separation averaged over seeds. At a zero head
   the latter measures the squared size of the first loss gradient up to
   a constant. For each score compare top three versus bottom three with
   the same paired rule over 20 seeds and report Pearson correlations
   across partitions. A constant score has no ordering. Require the graph
   prediction on both batches. Diagnostics cannot substitute for it.
3. Keep all 420 trained weight sets fixed. Rename meetings, reverse edge
   order, or reverse each edge's endpoints separately. Verify graph identity
   and exclude accidental repeats of a fitting presentation from claims
   about new orders. Check original accuracy and exact name invariance.
   A loss of at least five points with positive lower paired 95% bound on
   both batches after both reorderings supports presentation dependence.
   Report true and shuffled separately, averaging controls within seed.
   These are new descriptions of the very same training graphs.

## Follow-up after the first measurements

Reordering brought performance close to chance. Mean initial separation
correlated with accuracy on the first batch (0.712) and weakly on the
second (0.071). Check whether a seed's *own* initial separation predicts
which three shuffles it will fit best versus worst. Compare the predicted
groups at 150, 300 and 600 steps, retaining the five-point and positive
lower bound rule at 600 on both batches. Check the 600-step gap against
the average gap from using each of the 19 other seeds' rankings instead.
Also describe how often the highest and lowest mean-accuracy columns
ever cross 0.68 nats, finish below it, reach 64 hits, and transfer to
changed presentations. Extremes selected on final accuracy are descriptive.
Use the existing grid only, within the same budget.
