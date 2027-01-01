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
the sign of that group's per-seed, per-size offset. With the message
disabled, per-seed median absolute margins ranged from 0.000144 to
0.004466 and from 0.000110 to 0.001812. Fitting loss on true labels
ranged from 0.6931355 to 0.6931480 and from 0.6931313 to 0.6931479.

The offset predicted the direction of all changes conditional on a flip.
Predicting **which prompts** flip requires comparing the size of the
shift to each margin. That [earlier check](match-mass.md#two-numbers-per-checkpoint-reproduced-1412-of-1469-flips)
missed 57 and introduced 96. Small margins show proximity to the decision
boundary. Their magnitude alone cannot establish numerical noise.
