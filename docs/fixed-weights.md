# Attention at fixed weights on two hops (#1, #19)

Changing only communication could strengthen belief in the routing claim if it predictably changes which answer a trained model computes.

## Plan before inference

The [gate](two-hop.md) failed 7/10 and stands. Select 301, 303, 305,
307, 308, 309 and 310 **because they learned the task**. Use all 1,280
two-hop questions from panel 7303 and final 64,000-update checkpoints.
This is conditional evidence on a previously scored panel. No training,
tuning or separately trained comparison. Stop after this test. Limit
15 CPU minutes, one thread, float64. Scheduling and its test stay locked.

Hold the recipient prompt, parameters and four shared passes fixed.
Replace the whole causal softmax matrix including self at every position
on each pass. Recompute states and values in the recipient. Use the
recipient model for all primary donor runs. Check the archive predictions,
exact own replay on every prompt, causal masking and agreement of states
and logits with NumPy on the first question per model and condition.

| Condition | Pattern | Predicted output to count |
| --- | --- | --- |
| Own | Native | True two-hop answer |
| Frozen | Native first pass repeated four times | True answer retained |
| Average | Per-model, per-pass mean over the panel | True answer retained |
| Renamed | Shift A through H forward one cyclically, including the start | True answer, since lookup positions survive |
| Reordered | Rotate all eight pairs left one pair, keep the question | Recipient letter at the donor's second lookup target slot |
| One-hop | Change only digit 2 to 1 | Recipient first stop |

Every letter occurs as both source and target. Use the target of the
pair whose source is the first stop. Rotation moves every pair and
targets are unique, so the reordered prediction always differs from
truth. Both directed swaps predict a specific error. Report true accuracy
and target rate, plus Own's rate for the same targets. Uniform chance
is 12.5%. Copying start or first stop gives zero two-hop accuracy.

Use equal model weights. Report two-sided 95% Student t intervals (six
degrees of freedom) on the seven rates and on paired within-model
differences, Own minus condition for accuracy and condition minus Own
for target rate. Use unrounded percentages for decisions.

* Support requires Own minus Frozen and Own minus Average each at least
  five points with positive lower bounds, mean Renamed accuracy at least
  90%, and at least six models hitting 50% for each directed target.
* Count against if either accuracy gap has upper bound at most five
  points. Otherwise, if support fails, call it inconclusive. A failed
  rename check leaves generic disruption by foreign patterns plausible.

Secondary, in the same seven models, keep self and the highest scoring
1, 2, 3 or 5 available earlier keys each pass. At five also freeze
first-pass indices or use the [fixed schedule](two-hop.md#routing-conditional-on-gate-and-timing-450-cpu-minutes)
with Random(7304). Reweight on the retained support each pass.
Exploratory, give 302, 304 and 306 each successful model's native
same-prompt patterns. Report all 21 accuracies and changes from their
own baselines. No gain is neutral because passes could differ in function.

Support would establish causal selection in these dense models. Sparse
superiority and the effect of separately learning fixed routes remain open.
