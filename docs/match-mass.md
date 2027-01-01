# Does the decoder use the attention it gives a repeated name?

## Plan before fitting (#1)

In the [dense control](conflict-links.md), every meeting reached the question
mark. A solver with the original letters always answered correctly. The
decoder shared one embedding across letters and gave earlier occurrences of
the same letter a +1 score bonus. That changed the weights on values, but
similar values could hide the change. Test whether passing the total weight
on those earlier occurrences directly into the message helps.

Keep dense causal attention, the +1 score bonus and triangle gain one. After
the triangle sum and before output projection, add that total to coordinate
zero of each query's message. Compute the same total and multiply by zero in
the control. Differentiate through the weights. The diagonal, digits, question
mark and padding contribute nothing to the total. No learned parameter,
additional input, route change or search. Require exact masks and NumPy
states and totals within 1e-10 before fitting. Check prefixes, padding,
renaming, a hand calculation, gradients and the zero control.

Use the same [partition and optimization](conflict-links.md#learning-and-decision).
Read the pinned joint training file only. Exclude every fifth pair from
fitting, leaving 1,072 prompts to train on and 264 to score (33 matched pairs,
66 families, four views each). Fit true and shuffled labels separately under
both multipliers. Pair the initial weights, the first ten existing label
permutations from 1703, and all batches across multipliers. Repeat seeds 37
through 46 with 47 through 56 on the same rows. Use width 24, four shared
passes, binary loss and readout, two epochs of 67 batches of 16 and the
original Adam taper. No selection on these data. Validation, test and larger
families stay out of this experiment.

Predict a lead of at least five percentage points in jointly balanced
accuracy for the direct message over the zero control with true targets.
Require a positive crossed 95% lower bound and the same five-point and
interval criteria against its shuffled fit. True accuracy must exceed 50%
and at most two seeds may give a single answer per meeting count. Require
all criteria in each group separately. Reuse the existing 20,000 draws
from 1701, reweighting represented strata for each whole-pair and seed
draw. Preserve seed, pair and crossed intervals, missing strata, fit hits,
binary outcomes, yes counts, mixed families and size-only predictions.
Check the zero arm against the previous dense fits. Report discrepancies
without excluding seeds. All results are exploratory on inspected families.

For each true direct-message checkpoint, switch the multiplier to zero
without retraining. Measure corrections, losses and the paired accuracy
difference on the same omitted prompts. Record mean mass over positions
with an earlier match at each pass and mean Euclidean change at the question
mark at each pass. The first-pass change must be zero because the question
mark has no earlier match and all updates within a pass are simultaneous.
Later changes measure transmission. Only the accuracy contrasts test benefit.

Budget 20 CPU minutes and 4 GiB for the 80 fits and diagnostics, single
thread, float64. Save both true arms. Allow five more minutes for CPU
timing and MPS float32 checks. Require identical masks and binary answers
and maximum absolute logit error at most 1e-4 on the 40 saved fits. Time
one batch of 264 including selection of the answer, once for warmup then
four repetitions in alternating order. Report medians and ranges over
seed means. Energy stays unmeasured without a meter. A failed learning
criterion keeps trained expansion and new validation on hold.

### Same-host check

Before reading the first report, reserve one additional 20 CPU minutes and
4 GiB to repeat the identical 80 fits from 0a4a3c8 in a separate worktree.
Require the report bytes and all 40 saved state dictionaries to match.
This checks repeatability on one machine and adds no independent observations.

## The direct message changed 1,469 answers and lost 15 net

At the same fitted weights, switching the message on corrected 727 answers
and lost 742 across 5,280 predictions. Against separately trained controls,
the accuracy difference changed sign between seed groups. The direct
message reached the readout but missed both five-point criteria. Each
crossed 95% interval below includes zero. The [report](../examples/match-mass.json)
includes all seeds and both sets of targets.

| Seeds | Direct joint % | Subtract | Control joint % | Difference in points | Crossed 95% |
| --- | ---: | --- | ---: | ---: | ---: |
| 37 to 46 | 50.572 | Zero, fitted separately | 48.695 | +1.877 | -0.333 to +4.523 |
| 47 to 56 | 49.060 | Zero, fitted separately | 49.597 | -0.536 | -2.919 to +1.310 |
| 37 to 46 | 50.572 | Direct, shuffled labels | 50.459 | +0.113 | -1.925 to +2.693 |
| 47 to 56 | 49.060 | Direct, shuffled labels | 49.766 | -0.705 | -2.869 to +1.489 |
| 37 to 46 | 50.572 | Disabled at inference | 50.066 | +0.506 | -1.453 to +2.424 |
| 47 to 56 | 49.060 | Disabled at inference | 50.316 | -1.255 | -3.249 to +0.406 |

Differences use unrounded scores. On the first trained comparison the
seed-only interval (+0.016 to +4.290) and pair-only interval (+0.939
to +2.627) each exclude zero. Allowing both sources of variation together
leaves the difference unresolved. Of 20,000 draws, 16,972 missed at least
one of ten strata, averaging 1.502 missing per draw.

The true direct models fit 5,399 of 10,720 training answers in each group.
They gave a single answer per size on seeds 41, 42 and 47. The family got
both answers across views in 84 and 124 of 660 family and seed combinations.
The zero multiplier reproduced all prior dense counts and correctness bits
for both labels and all 20 archived true-label weight sets.

### How the signal propagated

Means over ten seeds. Mass averages 3,112 repeated-letter positions per
seed. Change is the Euclidean distance between the two question-mark states
at identical weights, averaged over 264 prompts. The first pass left the
question mark unchanged in every case. All 20 seeds had a nonzero mean
change from pass two onward.

| Seeds | Measure | Pass 1 | Pass 2 | Pass 3 | Pass 4 |
| --- | --- | ---: | ---: | ---: | ---: |
| 37 to 46 | Mass | 0.18609 | 0.15146 | 0.13901 | 0.14758 |
| 47 to 56 | Mass | 0.14839 | 0.15601 | 0.16971 | 0.17128 |
| 37 to 46 | Change | 0 | 0.01089 | 0.02945 | 0.05404 |
| 47 to 56 | Change | 0 | 0.00517 | 0.01905 | 0.04067 |

## Do different graphs need different changes to the logits?

### Follow-up plan after seeing the flips (#1)

The first group changed 1,059 answers and the second changed 410 at fixed
weights. Test how much of this behavior a shared shift in the answer margin
reproduces. For every true direct checkpoint, subtract the disabled margin
from the active margin (yes logit minus no logit). Average that difference
separately for 11 and 12 meetings on the 1,072 **fitting** inputs, without
using targets. Add the two resulting constants to the disabled margins of
the 264 omitted inputs according to meeting count. Use the same strict
positive threshold for yes. Require exact active and disabled correctness
bits on all omitted inputs before interpreting the result.

Predict that the shift removes at least half of the original jointly
balanced disagreement with the active decoder in each group. Require a
positive lower crossed 95% bound on the absolute improvement in agreement,
using the same seed and whole-pair intervals. Count reproduced flips,
missed flips and newly introduced disagreements relative to the active
answer. Also report active minus shifted accuracy. A good approximation
would explain answer changes without identifying the source of the shift.
A poor one leaves graph structure and presentation effects mixed.

One deterministic diagnostic at fixed weights, no tuning, separate seed
groups, identical omitted families, no validation or test. Budget five CPU
minutes and 4 GiB, one float64 thread. Computing both margins on the fit
rows is extra work. This comparison makes no inference cost claim.

### Two numbers per checkpoint reproduced 1,412 of 1,469 flips

Adding the fitting-set mean shift for each size to the disabled margin
reproduced **96.1%** of the changes. It missed 57 and changed 96 additional
answers. This accounts for most flips even after charging for those extra
errors. The starting margin still depends on the prompt. The two constants
approximate the change to that margin, not the answer from scratch.

| Seeds | Original disagreement % | Agreement gain in points | Crossed 95% | Reproduced | Missed | Introduced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 37 to 46 | 39.852 | +38.006 | +17.369 to +60.632 | 1,037 | 22 | 28 |
| 47 to 56 | 14.241 | +10.027 | +0.627 to +26.635 | 375 | 35 | 68 |

The shifts removed 95.4% and 70.4% of the jointly balanced disagreement,
meeting the exploratory prediction in both groups. Active minus shifted
accuracy was +0.100 points (-0.804 to +1.116) and -0.664 (-2.269 to +0.635).
The second group varied sharply. Seed 56 alone accounted for 204 of 375
reproduced flips and seed 53 lost 5.552 points of agreement. This comparison
does not establish that the remaining changes are useful.

### Final control planned after the two offsets

At 6291f7e the two shifts had the same sign on 19 of 20 seeds. Does one
constant per checkpoint already suffice? Repeat the identical diagnostic
with the mean difference across all 1,072 fitting inputs, weighted equally
per prompt. Omit meeting count when adding this constant. Require the
same half-disagreement threshold and positive crossed lower bound in both
groups. Also compare agreement with two shifts versus one directly, with
the same paired intervals. Claim a need for size information only for a
positive crossed lower bound in both groups. Retain the original two-shift
results exactly. Same data, budget and limits. No further offset selection.
