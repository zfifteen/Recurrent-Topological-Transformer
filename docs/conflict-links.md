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

## More visible odd cycles did not give a reliable routing advantage

At fixed six-key endpoint weights, adaptive routes exposed complete odd
cycles in **505** of 2,640 infeasible observations versus **293** with the
first routes frozen. Of those 505, the decoder correctly answered no on
206. On the 153 visible to both, adaptive got 62 right and frozen got 60.
These are descriptive subsets determined by the routes. The decoder never
received the solver output.

Across 5,280 attempts, reselecting instead of freezing corrected 809 answers
and lost 817. Raw counts weight every observation equally. The primary
jointly balanced differences give equal weight to each represented stratum.
None of the four-pass comparisons reached the routing criterion. All crossed
intervals include zero. Coverage increased without a reliable gain in
reasoning under this training protocol.

| Seeds | Comparison with adaptive | Control joint % | Adaptive minus control, points | Crossed 95% | Control seeds with one answer per size |
| --- | --- | ---: | ---: | ---: | --- |
| 37 to 46 | Frozen | 50.031 | +0.933 | -1.880 to +3.041 | 37, 38, 39, 40, 42, 43, 45, 46 |
| 47 to 56 | Frozen | 49.462 | -0.230 | -3.146 to +2.527 | 47, 51, 52, 54 |
| 37 to 46 | Forced change | 51.542 | -0.577 | -3.070 to +1.067 | 37 |
| 47 to 56 | Forced change | 50.638 | -1.405 | -3.464 to +0.569 | None |
| 37 to 46 | Donor replay | 50.188 | +0.777 | -2.985 to +3.400 | 37 |
| 47 to 56 | Donor replay | 48.651 | +0.581 | -2.656 to +3.660 | 54 |
| 37 to 46 | Pass-four head at two | 50.072 | +0.893 | -1.991 to +3.012 | All except 43 |
| 47 to 56 | Pass-four head at two | 50.000 | -0.768 | -3.257 to +2.127 | All |

The pass-four head at pass two distinguished prompts of the same size on
one seed out of 20. Two additional passes corrected 1,058 answers and
lost 1,058. This does not test a separately trained early exit.

### What reached the question mark

Path is the share of complete conflicts. Edit requires that changing each
letter separately affects the last state. Off-path is the number of state
changes among edits to unreachable letters. Self is final attention to the
question mark. Turnover counts the share of earlier links replaced between
passes. Odd counts prompts with a visible odd cycle over 20 seeds. Solver
uses the same visible-conflict rule as the initial check.

| Stage | Policy | Path % | Edit % | Off-path | Self % | Turnover % | Odd | Solver joint % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | Adaptive | 69.98 | 70.24 | 7,424/24,165 | 15.34 | 16.03 | 456 | 58.397 |
| Initial | Frozen | 60.37 | 58.84 | 5,754/39,381 | 18.48 | 0 | 204 | 53.497 |
| Initial | Forced | 71.08 | 71.73 | 7,383/22,907 | 15.37 | 19.78 | 479 | 58.925 |
| Initial | Replay | 69.98 | 36.77 | 0/24,165 | 15.44 | 16.03 | 461 | 58.995 |
| Fitted | Adaptive | 68.49 | 63.63 | 5,316/28,148 | 25.08 | 16.08 | 505 | 59.604 |
| Fitted | Frozen | 65.15 | 65.32 | 5,449/32,210 | 26.57 | 0 | 293 | 55.023 |
| Fitted | Forced | 69.89 | 65.91 | 5,154/26,791 | 25.09 | 20.37 | 548 | 60.418 |
| Fitted | Replay | 68.49 | 36.57 | 0/28,148 | 25.10 | 16.08 | 504 | 59.526 |

Before fitting, adaptive shared 146, 447 and 246 witnesses with frozen,
forced and replay. All predictions said no. After fitting, 491 witnesses
were shared with forced (200 adaptive hits versus 185 forced) and 327
with replay (131 versus 134). Replay matched average path coverage while
transmitting far fewer input edits. An intervention can affect access
through both selection and weighted messages.

## Cost and decision

| Policy | CPU ms per 264 | Range of seed means |
| --- | ---: | ---: |
| Adaptive | 82.20 | 80.94 to 86.62 |
| Frozen | 81.91 | 80.86 to 86.70 |
| Forced | 82.90 | 81.42 to 87.35 |
| Replay | 83.23 | 81.71 to 87.68 |
| Two passes | 41.74 | 41.15 to 44.04 |

These are medians across seed means. All timed answers matched. Keeping
the selector in the frozen control measures the effect of overriding the
mask. Forced change includes the replacement check. Replay needs a donor
run outside the timing. Timing took 39.69 seconds and 450 MiB.
Energy and joules per correct answer remain unmeasured because the system
power meter requires superuser access.

| Command | Wall seconds | Peak MiB |
| --- | ---: | ---: |
| Initial visibility | 15.85 | 583 |
| 120 fits including checks | 627.23 | 738 |
| Six-key endpoint interventions | 611.11 | 699 |
| Original three-key interventions | 614.37 | 692 |
| Metal check | 20.99 | 609 |

The single-thread processes overlapped. The three-key report reproduced
exactly using the saved 27d32af weights. Fresh objective and identity fits
took 173.46 and 295.46 seconds respectively. The original reports and all
20 true +1 state dictionaries matched. The six-key interventions used
checkpoints as they became available and checked the finished training
report before emitting results. All fitted adaptive answers matched, as did the witness indices before and after fitting. The 120 fits passed
31,680 cyclic renaming checks. MPS float32 and CPU float64 agreed on
1,683,840 real query masks and 15,840 answers across the 60 true checkpoints.
Maximum absolute logit errors were 5.36e-8 or less.

**Next test.** Keep the dense control and repeated-name score bias. Add
the attention mass on earlier identical names to one fixed coordinate
of the message before output projection. Compare with computing the same
mass and multiplying it by zero. This puts the relation directly into the
message with no additional parameters. Check the size of the signal at
each pass, train on true and shuffled targets at the same 134 updates,
and require the same two-group learning criterion before trying a larger
routing budget. The dense result makes additional path coverage a poor
first target. The test split stays locked.

## Reproduce on the Mac

We started from ac84aef in isolated worktrees. Apple M1 Max with 32 GiB,
macOS 27.3.1 arm64, /usr/local/bin/python 3.13.0, NumPy 2.3.5, PyTorch
2.10.0. Use the [training setup](tiny-training.md#reproduce). The
[plan](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/c2756704b94c331bddeb2fc9b84728134cc5f1f2)
preceded the [initial audit](../examples/visibility.json) at 8e42231.
The [fits](../examples/conflict-links.json) ran at 273fab7. The
[intervention plan](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/b2485f09ad26fdff1f5f81084b8f38639b52a165)
preceded the [route audit](../examples/conflict-routes.json) at d4a6a21.
Run in the repository root with an empty runs directory.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scheduling.py --joint --seed 17 --views 4
cmp examples/joint-manifest.json runs/joint/manifest.json
/usr/bin/time -l python -m rtt_train.visibility > runs/visibility.json
cmp examples/visibility.json runs/visibility.json
/usr/bin/time -l python -m rtt_train.conflict_links > runs/conflict-links.json
cmp examples/conflict-links.json runs/conflict-links.json
/usr/bin/time -l python -m rtt_train.conflict_routes > runs/conflict-routes.json
cmp examples/conflict-routes.json runs/conflict-routes.json
python -m unittest discover -s tests -v
```

The byte comparisons target this Mac. Recreate the original three-key reports
with the [identity commands](meeting-identity.md#reproduce-on-the-mac).
The [host check](meeting-identity.md#the-zero-bonus-signs-depend-on-the-host)
documents the specific allowed variation. Model files stay local. All
correctness strings and zero-based witness indices follow grouped order.

### Metal check and CPU timing

The first command prints the arm, real query count, changed masks, answer
count, changed answers and maximum absolute logit difference. The second
prints the median and range of seed means in ms for the whole batch.

```sh
/usr/bin/time -l python - <<'PY'
import json
from pathlib import Path
import torch
from power import joint_rows
from rtt import Config, initial_parameters
from rtt_train import Decoder
from rtt_train.conflict_links import ARMS
from rtt_train.paired import grouped

torch.set_num_threads(1)
rows, _, held = grouped(joint_rows("train"))
texts = [r["text"] for r, h in zip(rows, held) if h]
y = torch.tensor([r["label"] for r, h in zip(rows, held) if h])
data = json.loads(Path("runs/conflict-links.json").read_bytes())
with torch.no_grad():
    for name, (k, offset) in ARMS.items():
        error = 0.
        masks = changes = answers = flips = 0
        for group in (data, data["repeat"]):
            for run, bits in zip(group["runs"], group[name]["scores"]["true"]["correct_bits"], strict=True):
                cfg = Config(k=k, seed=run["seed"])
                model = Decoder(cfg, initial_parameters(cfg), meeting_bias=1, conflict_offset=offset)
                model.load_state_dict(torch.load(f"runs/conflict-links/{name}-{cfg.seed}.pt", weights_only=True))
                cpu, a = model(texts)
                gpu, b = model.to(device="mps", dtype=torch.float32)(texts)
                gpu = gpu.cpu()
                assert cpu.isfinite().all() and gpu.isfinite().all()
                error = max(error, (cpu - gpu).abs().max().item())
                pred = cpu[:, 48:50].argmax(1)
                assert "".join(map(str, (pred == y).int().tolist())) == bits
                answers += len(texts)
                flips += (gpu[:, 48:50].argmax(1) != pred).sum().item()
                for x, z in zip(a, b, strict=True):
                    masks += sum(map(len, texts))
                    changes += (x["support"] != z["support"].cpu()).any(-1).sum().item()
        print(name, masks, changes, answers, flips, error)
PY

/usr/bin/time -l python - <<'PY'
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter
import torch
from power import joint_rows
from rtt import initial_parameters
from rtt_train import Decoder
from rtt_train.conflict_routes import endpoint
from rtt_train.paired import grouped

torch.set_num_threads(1)
rows, _, held = grouped(joint_rows("train"))
texts = [r["text"] for r, h in zip(rows, held) if h]
y = torch.tensor([r["label"] for r, h in zip(rows, held) if h])
data = json.loads(Path("runs/conflict-routes.json").read_bytes())
times = {name: [] for name in data["scores"]}
with torch.no_grad():
    for group in (data, data["repeat"]):
        for i, run in enumerate(group["runs"]):
            model, path = endpoint(run["seed"])
            model.load_state_dict(torch.load(path, weights_only=True))
            cfg = replace(model.cfg, steps=2)
            early = Decoder(cfg, initial_parameters(cfg), meeting_bias=1, conflict_offset=1)
            early.load_state_dict(model.state_dict())
            replay = [s["support"][data["donors"]] for s in model(texts)[1]]
            options = dict(adaptive={}, frozen=dict(freeze=True), forced=dict(force_change=True),
                           replay=dict(replay=replay), early={})
            batch = {name: [] for name in times}
            for rep in range(5):
                for name in (times if rep % 2 else reversed(times)):
                    decoder = early if name == "early" else model
                    start = perf_counter()
                    pred = decoder(texts, **options[name])[0][:, 48:50].argmax(1)
                    ms = (perf_counter() - start) * 1000
                    assert "".join(map(str, (pred == y).int().tolist())) == group["scores"][name]["correct_bits"][i]
                    if rep:
                        batch[name].append(ms)
            for name in times:
                times[name].append(mean(batch[name]))
for name, values in times.items():
    print(name, median(values), min(values), max(values))
PY
```
