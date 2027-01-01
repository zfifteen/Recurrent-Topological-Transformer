# What makes one shuffle easier to fit?

**The fitted answers depended on the order of the conflicts.** Reversing
the list of edges or swapping the two endpoints of each edge reduced
accuracy to about 50% on the same training graphs. Renaming the vertices
left both answer logits exactly unchanged. None of the graph statistics
tested predicted which shuffled labels would fit more easily on both
batches.

## Same graphs, same weights, different descriptions

For example, `04ABBCDA?` lists AB, BC, DA. Writing DA, BC, AB changes the
list order. Writing BA, CB, AD changes the order within each conflict.
Both preserve every undirected edge. The targets, including any label
swaps, stayed fixed. We scored all four descriptions at each of the
[420 trained weight sets](../examples/shuffle-views.tsv).

| Batch and target | Original and renamed | Reverse list | Swap endpoints | Loss from reversing list, points (95% interval) | Loss from swapping ends |
| --- | ---: | ---: | ---: | ---: | ---: |
| First, true | 74.06% | 50.94% | 49.77% | 23.13 (12.73 to 33.52) | 24.30 (13.64 to 34.95) |
| First, shuffled | 74.03% | 49.57% | 50.56% | 24.46 (20.43 to 28.49) | 23.46 (19.53 to 27.40) |
| Second, true | 75.86% | 49.61% | 49.61% | 26.25 (15.39 to 37.11) | 26.25 (16.02 to 36.48) |
| Second, shuffled | 79.18% | 49.56% | 49.52% | 29.62 (25.09 to 34.14) | 29.66 (24.84 to 34.48) |

The [decoder](../rtt_train/__init__.py) maps meeting letters to a common
embedding and uses equality with earlier letters in its attention bias
and direct message. A consistent bijection preserves these inputs exactly.
Reordering moves repeat occurrences relative to the positional embeddings
and the causal attention mask. Each batch had 192 distinct patterns of
letter equality across the 64 original and 128 reordered texts. We checked
the canonical graph family of every text. These interventions establish
dependence on presentation at inference. They do not establish why a
specific assignment reached a particular optimum during training.

## Does an easy assignment stay easy?

We ranked the shuffles on the first ten seeds and scored the same top
three versus bottom three on the other ten. The difference was **-1.30
points** (95% interval -16.22 to +13.62) on batch one and **+6.46**
(-3.22 to +16.14) on batch two. Correlations of the two groups' means
were 0.147 and 0.334. The ranking failed the replication criterion.

Across the rectangular table of shuffled fits, column means accounted
for 6.35% and 5.86% of total squared variation in accuracy. Seed means
accounted for 12.72% and 17.56%. Subtracting both additive effects left
80.93% and 76.58% unexplained. These are descriptive shares obtained by
dividing the variance of each set of means by the variance of all cells,
with equal weights. The remainder includes seed-specific responses to
assignments. One fit per cell cannot separate these from other residual
variation.

## Where the large observed gaps came from

| Batch and column by final accuracy | Accuracy | Ever below 0.68 nats | Finished below | Perfect fits | Reverse list | Swap ends |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First, highest (6) | 84.77% | 20/20 | 17/20 | 10/20 | 49.61% | 51.25% |
| First, lowest (2) | 65.47% | 18/20 | 9/20 | 5/20 | 50.08% | 50.70% |
| Second, highest (3) | 87.03% | 19/20 | 17/20 | 12/20 | 48.52% | 49.38% |
| Second, lowest (8) | 69.06% | 16/20 | 8/20 | 6/20 | 48.83% | 49.22% |

Many low-scoring fits crossed the loss threshold and then lost the gain.
On the first batch this happened to nine seeds in column 2 versus three
in column 6. On the second it happened to eight in column 8 versus two
in column 3. Differences in the fraction finishing below the threshold
accounted arithmetically for 14.57 of 19.30 points and 20.10 of 17.97
points. To compute this term multiply the difference in fractions by
the average of the two columns' accuracy differences between below and
above-or-equal groups. The remaining within-group terms were +4.73 and
-2.13 points. Loss and accuracy come from the same final predictions.
This decomposition describes the selected extremes, without assigning
a causal role to the threshold.

## Which graph properties could distinguish the labels?

**Any classifier using just the matched properties scores exactly 50%.**
Each pair has the same vertex and edge counts, degree sequence, component
sizes, triangle count, three-edge path count and four-cycle count. Those
properties force the same prediction for the two families. Every assignment
gives the families opposite labels and four views apiece, so exactly four
of the eight answers are correct. We verified the matches on all 16 pairs.

Longer cycles and distances can differ within a pair. We counted each
undirected simple cycle once by length and each connected vertex pair
once by shortest distance. Both vectors were invariant across views.
Independent enumeration of edge subsets and an all-pairs shortest-path
check agreed on all 128 vectors of each type.
Odd-cycle presence recovered the original feasibility labels exactly.
For each shuffle, we compared the mean vector of the 32 positive prompts
to that of the 32 negatives, using squared Euclidean distance. A high
score means the labels separate the two classes along those features.

| Predictor | Correlation, first / second | Top three minus bottom three, first (95% interval) | Second |
| --- | ---: | ---: | ---: |
| Cycle counts | 0.180 / 0.041 | +1.59 (-6.89 to +10.07) | -3.33 (-11.63 to +4.97) |
| Distance counts | 0.090 / -0.600 | +1.59 (-6.89 to +10.07) | -8.28 (-14.84 to -1.72) |
| Same letter at two positions | 0.068 / -0.437 | +1.41 (-8.27 to +11.08) | -4.95 (-13.36 to +3.47) |
| Initial query states, averaged separation | 0.712 / 0.071 | +7.63 (-0.67 to +15.93) | +1.93 (-5.72 to +9.58) |

Each correlation uses nine or ten partition means. Rankings use the
original column order for ties. Five columns tied for the smallest
second-batch cycle score. For example, columns 2 and 3 had identical
scores there despite 77.81% versus 87.03% accuracy. The distance result
went in the opposite direction from easier separation on batch two and
did not repeat on batch one. These checks leave other graph properties
and nonlinear combinations open.

The positional control records which pairs of the 24 possible endpoint
slots contain equal letters, with absent slots set to zero. The last
control uses the question-mark state before any update. With a zero
binary head and balanced classes, the two columns of its mean loss
gradient are plus and minus one quarter of the class-mean difference.
The squared separation therefore equals eight times the squared
Frobenius norm of this gradient.

Ranking separately by each seed's own initial separation gave gaps of
+3.83, +4.66 and +3.52 points on batch one at 150, 300 and 600 updates.
Batch two gave +0.36, +2.71 and +3.62. The final 95% intervals were
-5.47 to +12.50 and -4.37 to +11.61. Relative to using each other seed's
ranking and averaging, the final gaps changed by -0.60 and +4.49 points.
The first gradient did not reliably identify the easier assignments.

All intervals are paired two-sided Student t intervals over seeds,
conditional on the selected graphs and assignments. The seed split uses
ten evaluation seeds. Other contrasts average within each of 20 seeds.
The controls are exploratory and the intervals are pointwise. No new
graphs were tested. A direct next test is to retrain on reordered versions
of the same graphs and measure whether the ranking follows the order.

## Reproduce

The [fitting results](../examples/crossed.tsv) were frozen at `64bfe46`.
Use the [crossed environment](crossed.md) and the repository root.
The saved tables support this analysis without retraining.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scheduling.py --joint --seed 17 --views 4
cmp examples/joint-manifest.json runs/joint/manifest.json
python -m rtt_train.shuffle_structure
```

For a full replay, run the [crossed training commands](crossed.md#decision-and-audit)
in a fresh checkout of this revision. Training now saves the 420 final
weight sets under `runs/crossed`. Reproduce the new scores with

```sh
python -m rtt_train.shuffle_views > runs/shuffle-views.tsv
diff -u examples/shuffle-views.tsv runs/shuffle-views.tsv
```

The original CPU run of [fixed-weight scoring](../rtt_train/shuffle_views.py)
took 33.67 wall seconds. [Feature scoring](../rtt_train/shuffle_structure.py)
took about two seconds. Peak recorded resident memory was below 300 MB
on the same M1 Max as the crossed run. The training split alone supplied
all graph inputs. Energy was unmeasured.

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
