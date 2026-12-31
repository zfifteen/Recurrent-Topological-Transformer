# Does marking a conflict help when both meetings are reachable?

## Plan before measuring (#1, #16)

The decoder sees pairs of letters. A repeated letter marks the same meeting, but
the existing +1 score adjustment does not mark which two letters form a conflict.
[Issue #16](https://github.com/zfifteen/Recurrent-Topological-Transformer/issues/16)
reports few complete odd cycles at three earlier keys and frequent constant
answers. Test those claims before interpreting more training.

* Recover every omitted prediction from the saved correctness bits and true labels.
  Count seeds giving a constant answer within each meeting count. Include both
  label arms and every intervention, including the pass-four head at pass two.
  Compare the actual vectors with the zero-bonus vectors at the same seeds.
  Require all 264 answers per seed. For cross-host reproduction keep the original
  argmax. Permit only zero-bonus answer differences consistent with a single
  prediction per size and the recorded yes count. Require all other bytes exactly.
  Report the discrepancies. Do not introduce a tie threshold.
* On the original 33 omitted **training** pairs, follow the selected links and
  residuals back from the question mark. Give an offline solver each conflict
  whose two original bytes it reaches. Predict no exactly when that subgraph
  contains an odd cycle. Measure mean complete-conflict coverage, witness count
  and jointly balanced solver accuracy. Require every witness to occur on an
  infeasible prompt. This rule has privileged access to the original letters.
  Its score bounds the rule that requires that witness to say no. Other predictors
  can use partial patterns and changes in which keys win.
* Check the reported initial scores at three keys and the proposed six keys.
  Use the same tied embeddings and +1 for earlier identical letters. Compare
  identity alone, +1 from each second endpoint to its first, and +1 to the
  first endpoint of the preceding conflict. Skip conflict zero in both link arms.
  Add before ranking and softmax on every pass. The offsets are one and three
  bytes. Only the preceding link can coincide with an earlier same-name match.
  Count those overlaps. Require prefix, padding, exact route, NumPy state
  (absolute tolerance 1e-10) and renaming checks. Budget five CPU minutes.
* Use six keys for the matched link comparison only if the initial solver score
  reaches 55% in both link arms pooled over the 20 seeds. Otherwise defer both.
  Run a separate dense identity control with all earlier keys regardless. Require
  100% solver accuracy there before and after fitting. This tests whether full
  path coverage suffices for learning with this recipe. Three-key scores and
  six-key identity alone are initialization diagnostics. No search over depths,
  biases, seeds or thresholds. These choices follow inspected results in #16.

## Learning and decision

Predict that linking the endpoints beats the preceding link at the same key
budget. For each fitted arm require true minus shuffled jointly balanced accuracy
of at least five percentage points with a positive lower crossed 95% bound and
true accuracy above 50% in **each** group. For an endpoint advantage require
the endpoint arm to pass and its true-label lead over the preceding arm to
reach five points with positive lower crossed bound in both groups. If more
than two of ten true fits in either group give one answer per size on omitted
inputs, classify that arm as unstable and do not advance it. Keep every seed.
Record fitting hits, size-only answers, mixed families, yes counts, logit
margins and all omitted correctness bits. Recheck the solver after both true
and shuffled training. A failed gate leaves the reason for failure open.

Use exactly the [identity training protocol](meeting-identity.md#plan-before-fitting-1).
Seeds 37 through 46, then 47 through 56 on the same families. Keep the grouped
1,072 fitting rows, ten paired permutations from 1703, 264 omitted rows,
width 24, four shared passes, gain one, binary loss and readout, two epochs
of 67 batches of 16 and the same Adam taper. Use the existing 20,000 draws
from 1701, resampling whole pairs and seeds, and report seed, pair and crossed
intervals plus missing strata. Dense attention changes link counts and skips
sorting. Compare costs separately. Budget 20 CPU minutes and 4 GiB per arm,
single-thread float64. Save true checkpoints. Check MPS float32 answers and
supports exactly and logits within 1e-4, separately, five minutes per arm.
Energy is unmeasured without a meter.

These are exploratory representation checks. No tuning, no model evaluation on
validation, test or larger, and no claim about the benefit of changing routes.
A successful recipe still needs a frozen, costed comparison to fixed and
changing masks and fresh confirmation. If even dense access fails, inspect
whether scores on repeated letters alter values enough to separate conflicts
before spending more on routing.

## Both six-key controls cleared the visibility check

[Initial routes](../examples/visibility.json) at 8e42231, plan c275670.
There were 2,640 infeasible observations over 20 seeds. The intervals are
crossed 95% intervals on the solver's gain over always answering yes in
percentage points. The solver uses the original endpoints along the paths.

| Keys | Extra link | Complete % | Odd | Joint % | Gain interval |
| --- | --- | ---: | ---: | ---: | ---: |
| 3 | None | 29.23 | 14 | 50.208 | 0.007 to 0.599 |
| 3 | Same conflict | 43.38 | 88 | 51.367 | 0.626 to 2.529 |
| 3 | Preceding | 34.14 | 35 | 50.478 | 0.164 to 0.979 |
| 6 | None | 61.23 | 297 | 55.514 | 2.578 to 8.936 |
| 6 | Same conflict | 69.98 | 456 | 58.397 | 5.443 to 11.743 |
| 6 | Preceding | 65.21 | 373 | 56.780 | 3.687 to 10.614 |
| All | None | 100 | 2,640 | 100 | 50 to 50 |

Proceed with both six-key fits and the dense control. The threshold applied
to the pooled point estimate. The initial difference of 1.617 points between
the two six-key rules is smaller than five. The learning criterion compares
each trained model with shuffled training at that same budget.

### What the link comparison holds fixed

Both six-key models have 17,280 stored parameters and 4,248 available to the
binary objective. Each fit uses 56,160 real input bytes, 1,088 padding slots
and 1,167,744 selected earlier links over two epochs. Both add one offset at
11,360 locations per epoch. Each inference pass over the 264 prompts uses
36,552 earlier links. Dense identity uses 2,833,920 per fit and 89,808 per
inference pass. It skips sorting and has no second bonus. Every implementation
still forms dense scores and triangle tensors. None uses topology to decide
a route. The key indices stay fixed during backpropagation.

Only the preceding link can also be a same-name match. This happened at 735
of 11,360 locations in the fitting set and 172 of 2,848 on omitted prompts.
Those positions receive +2 on one score, whereas the same-conflict link
always adds to a different score from any same-name match. The controls
also differ in distance. Their contrast measures the whole placement rule.

There are 66 omitted families, four presentations each and 132 prompts of
each label. All 33 pairs remain intact. Each seed group uses the same ten
joint strata. Of 20,000 ten-seed draws, 16,972 miss at least one stratum
(mean 1.502 missing). The initial 20-seed audit has 17,094 such draws
(mean 1.513). Missing strata get zero weight. Repeating initializations
does not supply fresh families.

## Fixed-weight intervention plan (#1, #16)

The initial endpoint masks exposed 456 witnesses with six keys, up from 88
with three. At six keys, does adapting the masks preserve more witnesses and
give better answers than freezing them? Apply the [original intervention
protocol](meeting-identity.md#plan-for-interventions-at-fixed-weights-1)
to all 20 true endpoint checkpoints, regardless of the training result.
Keep the original two groups and omitted prompts, four passes, six keys,
same binary readout and unchanged 1702 donors. Include compulsory change,
same-length replay and the pass-four head at pass two. The latter measures
depth sensitivity. It provides no trained early exit. Count one-answer-per-size
vectors under each policy. Require exact adaptive bits and initial and
fitted odd-cycle indices from the link reports, identical replay coverage,
zero off-path replay changes and all eligible compulsory changes. Compute
the visible solver score directly from each policy's odd-cycle indices.

The primary contrast is adaptive minus frozen joint accuracy. Require the
learning gate and five points with a positive crossed lower bound in both
groups versus each four-pass control before pursuing a routing benefit.
Report witness overlap, errors on common witnesses, next-name edit sensitivity,
attention to self and turnover before and after fitting. Treat discrepancies
between witness counts and accuracy as descriptive. No training or model
selection. Budget 30 CPU minutes and 4 GiB per audit including one reproduction
of the original three-key report to check evaluator reuse. For CPU timing use
one warmup and four order-alternated repetitions per seed and policy, including
the selector and binary answer, excluding donor construction and diagnostics.
Use two actual passes for the intermediate timing. Budget five minutes and 4 GiB.

## Full coverage did not produce a learning gain

**The dense decoder scored 48.695% and 49.597% while the offline solver
got every answer right.** Every endpoint of every conflict was reachable.
This rules out missing selected paths as the sole explanation for the
dense result. The solver receives original meeting identities and a
two-coloring algorithm. The decoder must learn to combine the relations
carried by its scores. Neither representation nor optimization is isolated
by the dense control.

At matched six-key budgets, linking within the same conflict exposed more
odd cycles after training than linking to the preceding conflict. The decoder
did not turn that into higher accuracy. With true targets, same minus preceding
was **-0.199 points** (crossed 95% interval -2.643 to +2.530), then **-0.729**
(-3.754 to +2.455). The intervals include zero. Neither link rule nor dense
identity met the learning criterion. No new model advanced to validation.

| Seeds | Links | Joint true % | Joint shuffled % | Difference in points | Crossed 95% |
| --- | --- | ---: | ---: | ---: | ---: |
| 37 to 46 | Same | 50.965 | 50.780 | +0.184 | -3.080 to +3.548 |
| 47 to 56 | Same | 49.232 | 50.126 | -0.894 | -3.889 to +2.939 |
| 37 to 46 | Preceding | 51.164 | 48.356 | +2.807 | -1.217 to +5.646 |
| 47 to 56 | Preceding | 49.961 | 50.016 | -0.054 | -3.229 to +2.899 |
| 37 to 46 | Dense | 48.695 | 49.612 | -0.918 | -5.855 to +3.125 |
| 47 to 56 | Dense | 49.597 | 49.728 | -0.131 | -1.836 to +1.707 |

Differences use unrounded scores. [Each fit](../examples/conflict-links.json)
includes the number of hits on its own targets, mixed families, yes count,
mean absolute difference between the two logits on the omitted rows and the
witness indices. Each group includes separate seed and pair intervals and
the crossed estimate. The first preceding-link group had nine positive
differences over shuffled labels. Its seed interval was +1.400 to +4.385,
but the crossed interval included zero and the sign changed on repeat.

### What the same masks exposed to the solver after fitting

One answer per size means every omitted prediction is determined by meeting
count on these rows. A dash in the last column means no such seed. The
preceding link was unstable by the prespecified rule on repeat. All results
include all ten seeds per group. The solver uses the real labels for scoring
even when fitting used shuffled targets.

| Seeds | Links | Targets | Fit hits / 10,720 | Path % | Odd / 1,320 | Solver joint % | One answer per size |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 37 to 46 | Same | True | 5,448 | 71.72 | 273 | 60.700 | 37 |
| 37 to 46 | Same | Shuffled | 5,460 | 69.96 | 289 | 60.171 | 37, 43 |
| 47 to 56 | Same | True | 5,454 | 65.25 | 232 | 58.507 | 54 |
| 47 to 56 | Same | Shuffled | 5,450 | 69.34 | 291 | 60.865 | - |
| 37 to 46 | Preceding | True | 5,463 | 66.44 | 206 | 57.972 | - |
| 37 to 46 | Preceding | Shuffled | 5,468 | 68.94 | 238 | 58.846 | 37, 41 |
| 47 to 56 | Preceding | True | 5,466 | 57.62 | 133 | 54.901 | 47, 48, 49, 51, 54 |
| 47 to 56 | Preceding | Shuffled | 5,533 | 60.84 | 137 | 55.321 | 54, 56 |
| 37 to 46 | Dense | True | 5,393 | 100 | 1,320 | 100 | 41, 43 |
| 37 to 46 | Dense | Shuffled | 5,362 | 100 | 1,320 | 100 | - |
| 47 to 56 | Dense | True | 5,366 | 100 | 1,320 | 100 | 49, 55 |
| 47 to 56 | Dense | Shuffled | 5,414 | 100 | 1,320 | 100 | 47, 51, 53, 55 |

The solver can see more odd cycles with shuffled fits despite training on
the wrong targets. Seeing the evidence is a diagnostic. Using it correctly
is a separate outcome.
