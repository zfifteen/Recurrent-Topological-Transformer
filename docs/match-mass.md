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
