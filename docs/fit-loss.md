# Does the decoder fit the training targets?

## Plan before measurement (#1, #17)

The [message experiment](match-mass.md) changed many decisions near the
yes/no boundary. A zero output head starts with equal probabilities and
binary cross-entropy of $\ln 2$ nats. Check whether optimization reduced
that loss on the prompts used for updates. An endpoint close to $\ln 2$
does not show that intermediate states, weights or losses stayed fixed.

### Reproduce the 134-update endpoints

Repeat the [original protocol](match-mass.md#plan-before-fitting-1) on
e707e57 with extra diagnostics. Predict no more than half of the ten fits
in each arm and seed group finish below **0.68 nats**. This exploratory
threshold from #17 requires about 0.013 nats improvement. Use strict
inequality on unrounded mean cross-entropy against each fit's own binary
targets. Record every fit's loss, hits and median absolute yes-minus-no
margin on the already inspected 264 omitted prompts. Keep every previous
outcome, group and interval. Require all old Mac report fields to repeat.

Before **new** omitted-pair ranking or transfer scoring require at least
six of ten true-label fits below 0.68 on all 1,072 fitting rows in each
group. Report the shuffled counts too. If either group fails, defer
ranking. Never select passing seeds. If both pass, specify the ranking
comparison separately before running it. No new validation, test or
larger-family scoring, trained expansion or routing inference here.

Repeat the fixed-weight size shifts. Record the median absolute disabled
margin and count flips toward the sign of the fitting-set size offset
(strictly positive for a new yes, negative for a new no). Check #17's
prediction of 1,469 out of 1,469. Sign agreement alone does not establish
that an offset is large enough to flip an answer. Budget 25 CPU minutes
and 4 GiB on one float64 CPU thread for the 80 fits and shifts. For Linux
regression checks require exact structure, counts, flags, bits, scores and
intervals. Allow at most 1e-12 absolute difference in the per-fit losses,
margin medians, mass, state changes and offsets. Keep gate decisions exact.

### Is the small-batch advantage reproducible?

Issue #17 reports a positive result on the first 64 fitting rows at seeds
37 and 47. Both use permutation column one. The [permutation](../probe.py)
exchanges the two families' labels within each selected pair, preserving
all four views per family. Neither arm has to distinguish views of the
same graph. Check that invariant directly and record which pairs switch.

Use the pinned joint training rows and the exact grouping, omitted-pair
exclusion and ten permutation columns from [paired training](paired-training.md).
Use the first eight fitting pairs for seeds 37 through 46 and the next
eight for 47 through 56. Pair each seed in order with columns 1 through
10 in its group. Also repeat seed 47 on the first eight pairs solely to
check the cited example. Exclude that duplicate seed from both summaries.
Verify disjoint families and complete pairs. No search over subsets.

Fit the dense direct message from scratch with identical initial weights
in both arms. Keep width 24, four shared passes, both gains and the name
bonus at one, binary loss, CPU float64. Run **600 full-batch Adam steps**
at 0.005 without taper, 64 prompts per step. Check initial NumPy agreement.
Measure the first completed update with full fitting loss below 0.68,
including the last update, and retain failures. Record loss and correct
counts at 150, 300 and 600. Do not stop early or select a checkpoint.

Predict that at step 600 the true labels beat shuffled labels on their
respective fitting targets by at least five percentage points with a
positive lower paired 95% t bound over seeds and at least six true fits
below 0.68, separately on **both** batches. Reuse the ten-seed training
summary. The intervals condition on eight pairs and couple seed with
permutation. These are exploratory memorization tests. The first batch
includes a previously examined seed. A pass motivates testing a larger
batch. Failure calls for analyzing the control before scaling. Defer a
size sweep until the positive control repeats. The full-set comparison
uses different batches, exposures and taper, so it cannot isolate size.

Budget 60 CPU minutes for 42 fits, four single-thread processes, 4 GiB
per process. Check saved true-label endpoints on MPS float32 separately
against CPU float64, exact masks and binary predictions, maximum logit
error 1e-4. Allow five minutes for this check. Energy unmeasured without
a meter. Score only the 64 fitting prompts for each fit.

## Every change followed the direction of the size offset

A separate check of the 20 original direct-message checkpoints from
0a4a3c8 used batches of 64, the binary logistic loss from signed margins
and accurately summed offsets grouped by prompt length. It found 1,059
of 1,059 flips in the first group and 410 of 410 in the second toward
the sign of the offset for that seed and meeting count. Median absolute
offsets across the 20 seed and size combinations in each group were
0.000439 and 0.000267. With the message
disabled, per-seed median absolute margins ranged from 0.000144 to
0.004466 and from 0.000110 to 0.001812. Fitting loss on true labels
ranged from 0.6931355 to 0.6931480 and from 0.6931313 to 0.6931479.

The offset predicted the direction of all changes conditional on a flip.
Predicting **which prompts** flip requires comparing the size of the
shift to each margin. That [earlier check](match-mass.md#two-numbers-per-checkpoint-reproduced-1412-of-1469-flips)
missed 57 and introduced 96. Small margins show proximity to the decision
boundary. Their magnitude alone cannot establish numerical noise.

## None of the 80 full fits finished below 0.68

On all 1,072 fitting inputs the mean binary loss after 134 updates
finished within 0.000098 nats of $\ln 2$ in every fit. This includes
both message multipliers, both sets of targets and both seed groups.
The [report](../examples/match-mass.json) records the loss against
each fit's own targets. The margin column gives the median across ten
seeds of each seed's median absolute margin on the same 264 omitted
prompts as before. Margins are in logit units.

| Seeds | Multiplier | Targets | Fitting loss range, nats | Below 0.68 | Median margin |
| --- | ---: | --- | ---: | ---: | ---: |
| 37 to 46 | 1 | True | 0.69313553 to 0.69314805 | 0/10 | 0.000288 |
| 37 to 46 | 1 | Shuffled | 0.69314141 to 0.69314830 | 0/10 | 0.000245 |
| 37 to 46 | 0 | True | 0.69304936 to 0.69314735 | 0/10 | 0.000340 |
| 37 to 46 | 0 | Shuffled | 0.69313994 to 0.69314866 | 0/10 | 0.000128 |
| 47 to 56 | 1 | True | 0.69313125 to 0.69314785 | 0/10 | 0.000202 |
| 47 to 56 | 1 | Shuffled | 0.69309469 to 0.69314807 | 0/10 | 0.000385 |
| 47 to 56 | 0 | True | 0.69313494 to 0.69314785 | 0/10 | 0.000204 |
| 47 to 56 | 0 | Shuffled | 0.69313699 to 0.69314723 | 0/10 | 0.000337 |

The original differences in jointly balanced accuracy were +0.113
and -0.705 points for true versus shuffled direct-message fits. They
describe decisions at this budget. Neither group met the optimization
prerequisite. We deferred the new ranking test and kept every seed.
This experiment measures endpoints. It leaves the optimization history
between initialization and the final step unresolved.

## Both target sets produced seven perfect fits

On the first 64 inputs, seed 37 fit 64 true answers versus 32 shuffled.
The extra check of seed 47 on those inputs gave 52 versus 34. The
counts in #17 were 64 versus 48 and 57 versus 34 on Linux. Both examples
favor the true targets, but they share **the same permutation**. Three
of eight pairs switch in both. All four views of each family still
agree. The per-seed [CPU report](../examples/fit-loss.json) preserves
the switches and all measurements.

| Fitting rows | Seeds | True % | Shuffled % | Difference in points | Paired 95% |
| --- | --- | ---: | ---: | ---: | ---: |
| First 64 | 37 to 46 | 69.219 | 65.312 | +3.906 | -23.872 to +31.684 |
| Next 64 | 47 to 56 | 81.875 | 84.531 | -2.656 | -19.277 to +13.965 |

Both differences miss five points and both intervals include zero.
The first batch also missed the optimization criterion. Across the 20
paired seeds, seven fits in each arm got all 64 answers right. The
extra reproduction of seed 47 on the first batch is outside both groups.
The second batch changes families, initial weights and pair swaps together.
These fitting results leave generalization and routing gains unresolved.

| Rows | Labels | First crossed by 600 | Median first step among crossings | Below at 600 | Correct at 150 / 300 / 600 out of 640 |
| --- | --- | ---: | ---: | ---: | ---: |
| First 64 | True | 6/10 | 142.5 | 4/10 | 371 / 392 / 443 |
| First 64 | Shuffled | 10/10 | 166.5 | 3/10 | 337 / 415 / 418 |
| Next 64 | True | 8/10 | 196 | 7/10 | 369 / 474 / 524 |
| Next 64 | Shuffled | 10/10 | 118.5 | 7/10 | 415 / 470 / 541 |

A first crossing overstated sustained fitting. All 20 shuffled fits
crossed at least once, but ten finished above the bound. For true
labels, 14 crossed and 11 finished below. On these data, stopping at
the first crossing would preferentially hide shuffled-label regressions.
We declined a size sweep based on the two favorable examples.

### Follow-up plan after the device check failed (#17)

MPS float32 matched all 139,776 real query masks but changed **13 of
1,344 answers** relative to CPU float64 at the 21 true endpoints. Its
largest absolute logit difference was 0.00009713, below 0.0001. This
fails the separate exact answer requirement. Keep CPU float64 as the
reference. Do not change the decision threshold or declare equivalence.

Repeat the first batch at seeds 37 and 47 on this Mac. Require exact
agreement on both arms' complete records and the true state dictionaries.
Use the same code, rows and schedule, four fits, budget ten CPU minutes.
These repeats add no independent observations.

At all 21 original checkpoints compare the two answers' logits on CPU
float64, CPU float64 with weights rounded through float32, CPU float32
and MPS float32. Do the same 64-prompt forward passes with identical
input order. Predict that all Metal changes relative to the reference
are in fits ending above the 0.68 bound. Count changed decisions relative
to the reference and between adjacent conditions. Record indices and
signed margins for disagreements, preserve all errors and require exact
supports. Budget two minutes, no training or selection. This diagnostic
cannot attribute a change to an individual kernel.
