# Attention at fixed weights on two hops (#1, #19)

**Changing attention alone selected which letter the model returned.**
All seven models followed both predicted changes. With a one-hop donor,
the recipient still saw a two-hop question but returned the first stop
99.90% of the time. With a reordered donor, it returned the letter at
the predicted position 94.24% of the time. These are specific errors
chosen [before inference](#plan-before-inference).

**The result meets the support rule for the seven dense models selected because they learned the task.**
Own beat Frozen by 87.91 points and Average by 93.42. Both paired lower
bounds exceeded 82 points. Renaming kept 98.125% accuracy. Each directed
prediction cleared 50% in 7/7 models, above the required 6/7.
The [7/10 gate failure](two-hop.md) stands. No model was trained for
this intervention. The separately trained sparse comparison remains on hold.

## Predicted answers

For example, in AB DE FG BC CD EF GH HA with question A2?, the answer
is C. Rotate the pairs left once and BC occupies the third pair slot.
The recipient still has FG there. The reordered prediction is G,
whereas the one-hop prediction is B.

All cells are percentages of 1,280 questions per seed. Read paired
entries as **two-hop accuracy / predicted answer rate**. In the first
four columns the predicted answer is the correct one, so one number
gives both rates. Chance is 12.5%. Copying start or first stop scores 0%.

| Seed | Own | Frozen | Average | Renamed | Reordered | One-hop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 301 | 100.00 | 14.84 | 1.02 | 100.00 | 0.23 / 99.53 | 0.00 / 99.53 |
| 303 | 100.00 | 14.61 | 6.95 | 97.11 | 1.72 / 91.64 | 0.00 / 99.84 |
| 305 | 97.58 | 15.23 | 8.91 | 90.62 | 2.73 / 89.14 | 0.00 / 99.92 |
| 307 | 100.00 | 12.50 | 13.98 | 100.00 | 2.03 / 86.41 | 0.00 / 100.00 |
| 308 | 100.00 | 0.00 | 0.00 | 99.14 | 0.23 / 94.61 | 0.00 / 100.00 |
| 309 | 100.00 | 12.03 | 0.16 | 100.00 | 0.00 / 99.53 | 0.00 / 100.00 |
| 310 | 100.00 | 12.97 | 12.66 | 100.00 | 0.47 / 98.83 | 0.00 / 100.00 |

Means and 95% t intervals below use seven models. Accuracy and target
rate are percentages. The two contrasts use percentage points paired
by seed. Each interval is the mean plus or minus 2.446912 times the
sample standard deviation divided by the square root of seven.
The intervals are untruncated and describe variation across selected
models on this panel. Percentages round to nearest, ties to even.

| Condition | Accuracy | Own minus accuracy | Target rate | Target gain over Own |
| --- | ---: | ---: | ---: | ---: |
| Own | 99.65 [98.81, 100.50] | 0.00 [0.00, 0.00] | 99.65 [98.81, 100.50] | 0.00 [0.00, 0.00] |
| Frozen | 11.74 [6.82, 16.67] | 87.91 [82.68, 93.15] | 11.74 [6.82, 16.67] | -87.91 [-93.15, -82.68] |
| Average | 6.24 [0.74, 11.74] | 93.42 [87.69, 99.14] | 6.24 [0.74, 11.74] | -93.42 [-99.14, -87.69] |
| Renamed | 98.12 [94.91, 101.34] | 1.53 [-0.89, 3.95] | 98.12 [94.91, 101.34] | -1.53 [-3.95, 0.89] |
| Reordered | 1.06 [0.06, 2.06] | 98.59 [96.90, 100.29] | 94.24 [89.30, 99.18] | 94.23 [89.28, 99.18] |
| One-hop | 0.00 [0.00, 0.00] | 99.65 [98.81, 100.50] | 99.90 [99.74, 100.06] | 99.90 [99.74, 100.06] |

On the original questions, Own matched the reordered target just once
(seed 305, 1/1,280) and never matched the one-hop target. Each directed
gain compares the same target with and without the swap.

## Sparse inference on the same dense checkpoints

Keeping the top five earlier keys recovered 54.62% accuracy. This beat
freezing the five indices or scheduling them in each of the seven
models. Even the best top-five result was 67.73%. The solution lost
substantial accuracy when pruned at inference. Sparse training remains
untested. All entries use the true answer as target.

| Seed | Top 1 | Top 2 | Top 3 | Top 5 | Frozen 5 | Scheduled 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 301 | 10.16 | 17.66 | 31.56 | 39.84 | 19.61 | 13.36 |
| 303 | 12.89 | 17.58 | 28.59 | 48.12 | 20.86 | 14.92 |
| 305 | 12.42 | 13.05 | 28.28 | 60.47 | 21.17 | 13.05 |
| 307 | 17.34 | 29.84 | 37.89 | 67.73 | 30.62 | 15.08 |
| 308 | 16.17 | 15.00 | 27.50 | 66.95 | 16.25 | 14.69 |
| 309 | 13.12 | 16.72 | 29.38 | 55.00 | 21.56 | 15.78 |
| 310 | 11.41 | 4.38 | 13.20 | 44.22 | 18.98 | 15.08 |

| Support | Accuracy | Own minus accuracy |
| --- | ---: | ---: |
| Top 1 | 13.36 [11.00, 15.72] | 86.29 [83.92, 88.67] |
| Top 2 | 16.32 [9.34, 23.29] | 83.34 [76.47, 90.20] |
| Top 3 | 28.06 [21.18, 34.94] | 71.60 [64.65, 78.54] |
| Top 5 | 54.62 [44.44, 64.80] | 45.03 [34.62, 55.45] |
| Frozen 5 | 21.29 [17.14, 25.45] | 78.36 [74.13, 82.59] |
| Scheduled 5 | 14.56 [13.65, 15.48] | 85.09 [84.37, 85.80] |

## Same-prompt transfer to failed seeds

**Seed 306 rose from 173 to 1,229 correct out of 1,280 with seed 307's
attention, a gain of 82.50 points.** Seed 302 reached 1,199 with the
same donor. Sixteen of 21 pairs improved, including every donor for
304 and 306. Five hurt 302. Each column below is a recipient. Entries
give accuracy in percent and change from its own baseline in points.

| Donor | 302 | 304 | 306 |
| --- | ---: | ---: | ---: |
| own | 75.16 (+0.00) | 42.81 (+0.00) | 13.52 (+0.00) |
| 301 | 37.03 (-38.12) | 66.56 (+23.75) | 43.83 (+30.31) |
| 303 | 62.27 (-12.89) | 77.42 (+34.61) | 40.55 (+27.03) |
| 305 | 42.42 (-32.73) | 61.33 (+18.52) | 38.05 (+24.53) |
| 307 | 93.67 (+18.52) | 50.55 (+7.73) | 96.02 (+82.50) |
| 308 | 51.25 (-23.91) | 48.83 (+6.02) | 35.78 (+22.27) |
| 309 | 49.53 (-25.62) | 80.62 (+37.81) | 48.36 (+34.84) |
| 310 | 78.36 (+3.20) | 78.59 (+35.78) | 81.95 (+68.44) |

This transfer is exploratory. The donor also processes the question
and its probabilities can carry information about the answer. A
recipient that succeeds with those matrices has not demonstrated it
can generate them independently. The transfer changes no gate score.

## Relation to prior work

[Wu, Hu and Zhang, sections 4 and 5](https://arxiv.org/pdf/2609.39892)
steer a frozen loop with a learned transformation and transfer the choice
of transition by patching attention while retaining recipient values.
Here the donors are ordinary forward passes on edited prompts. Swapping
all four passes recovers the predicted first stop and the letter at a
relocated target slot without fitting a steering map. Renaming preserves
layout and almost all accuracy. These interventions establish a causal
role for the full probability matrices, including self and relative
weights. They do not isolate a particular pass, establish a unique
lookup algorithm, or show sparse RTT beats an ordinary transformer or
separately trained fixed routes. Dense scores remain. No efficiency claim.

## Verification and records

[Individual predictions and checkpoint hashes](../examples/fixed-weights.json)
are in panel order from `rtt_train.two_hop.panel()` filtered to digit 2.
Character i gives the answer or prediction on row i. Compare each
prediction string to `answer` for accuracy, or to `reordered` and `one`
for the two directed targets. Numeric keys under a failed seed identify
donors. The file contains 138,240 predictions.

All ten archived checkpoint and prediction file pairs passed SHA-256
checks. Own matched all 12,800 archived predictions. Self replay
reproduced every state and logit exactly on those questions. NumPy
agreed within absolute tolerance 1e-9 on the first row of each condition
and donor run. All parameter tensors matched the saved weights after
scoring. Tests cover causal prefixes, invalid probabilities, padding,
the donor slot and full scheduled coverage.

Plan c2c3ea0 preceded evaluator a55d598. Inference used 12.25 CPU
seconds of 900 on Apple M1 Max, macOS 27.3.1 arm64, Python 3.13.0,
NumPy 2.3.5, PyTorch 2.10.0. Energy unmeasured. To reproduce with
the original local checkpoint archive (each full-SEED directory holds
64000.pt and 64000.csv), start with an empty output path.

```sh
mkdir -p runs
python -m rtt_train.patterns /path/to/two-hop
cmp runs/patterns.json examples/fixed-weights.json
```

## Plan before inference

Changing only communication could strengthen belief in the routing claim if it predictably changes which answer a trained model computes.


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
