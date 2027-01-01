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

The [loss and margin check](fit-loss.md) found that all 1,469 flips
followed the sign of the corresponding size offset. Median absolute
offsets were 0.000439 and 0.000267. Median absolute disabled margins
per seed ranged from 0.000110 to 0.004466. The 20 true direct fits
ended within 0.000016 nats of uniform binary loss.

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

### One shift missed the target on the second group

One shift per checkpoint removed 90.4% of the original disagreement on
seeds 37 through 46 but 38.3% on 47 through 56. Using two shifts improved
agreement over one in both groups. The extra information here is input
size, which also determines the number of conflicts in these data.

| Seeds | Agreement gain with one shift, points | Crossed 95% | Two minus one, points | Crossed 95% | Reproduced / missed / introduced with one |
| --- | ---: | ---: | ---: | ---: | ---: |
| 37 to 46 | +36.014 | +15.008 to +59.453 | +1.993 | +0.267 to +4.097 | 1,042 / 17 / 83 |
| 47 to 56 | +5.457 | -3.568 to +20.818 | +4.570 | +1.334 to +8.963 | 305 / 105 / 141 |

Active minus one-shift accuracy was +0.336 points (-0.677 to +1.708)
and -0.515 (-2.341 to +1.300). The [combined report](../examples/size-shift.json)
reproduced every original two-shift value. A separate check with batches
of 64 recovered the offsets within 1e-12 and every answer exactly.

**Ranking is on hold.** The [fitting check](fit-loss.md) now requires
at least six of ten true-label fits in each group below 0.68 nats on
the 1,072 fitting rows before a new ranking comparison. A constant shift shared by a matched pair leaves the order
of its two answer margins unchanged. Check whether the feasible graph gets
a higher yes-minus-no margin than its infeasible partner. Compare all 16
cross-view combinations per pair, count ties as half and keep all views
together for uncertainty. Compare true and shuffled fits before considering
a new loss. This separates ranking from the location of the decision
threshold. It does not establish performance on individual prompts.

## Work and repeatability

We started from bdbf8b1 and integrated the examiner's reproduction at
dd37fe9. Apple M1 Max, 32 GiB, macOS 27.3.1 arm64, /usr/local/bin/python
3.13.0, NumPy 2.3.5 and PyTorch 2.10.0. Both multipliers use 17,280 stored
parameters, 4,248 available to the binary objective. Each fit uses 56,160
real input bytes, 1,088 padding slots and 2,833,920 earlier links. Both
form the same 6,118,784 masked attention terms including padding. A pass
over the omitted batch uses 89,808 earlier links. Dense support is fixed.
The experiment isolates the message term and leaves dynamic routing open.

The 80 fits and diagnostics took 239.68 seconds and 676 MiB peak RSS.
The repeat took 227.42 seconds and 669 MiB. The reports matched byte for
byte and all 40 saved state dictionaries matched tensor for tensor. The
first run checked cyclic renaming on 21,120 prompts across fits. The
two-shift check took 18.33 seconds at 6291f7e. The combined check at
0c41e56 took 18.96 seconds and 523 MiB. Single-thread processes overlapped.

CPU median time per 264 prompts was 77.50 ms for the direct message
(range of seed means 75.29 to 81.85) and 77.48 ms for zero (75.15 to
82.39). The device and timing check took 21.30 seconds. MPS float32
matched all 1,122,560 real query masks and 10,560 CPU float64 answers.
Maximum absolute logit error was 4.43e-8. Energy and joules per correct
answer were unmeasured because the meter requires superuser access.

## Reproduce on the Mac

Start in the repository root with the [training environment](tiny-training.md#reproduce).
The [plan](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/ac655783e165ace792eb0e883d8254cdf681a8cd)
preceded the [CPU run](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/0a4a3c88c9847411f3aa5a789cf7c2a1fe4a5bc2).
The [repeat](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/a5f7e182ec1963490e25bfbe1d3ae80d72ec24a4)
used a separate checkout of the same run commit. Compare with the saved
report on the current branch. The current command also records fitting
loss and margin diagnostics for [#17](fit-loss.md). For the original
report bytes use the matching historical code and examples at e707e57.
The byte comparisons below are for the Mac. For the Linux diagnostic
tolerances see [the fitting check](fit-loss.md#reproduce).

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scheduling.py --joint --seed 17 --views 4
cmp examples/joint-manifest.json runs/joint/manifest.json
/usr/bin/time -l python -m rtt_train.match_mass > runs/match-mass.json
cmp examples/match-mass.json runs/match-mass.json
/usr/bin/time -l python -m rtt_train.size_shift > runs/size-shift.json
cmp examples/size-shift.json runs/size-shift.json
```

### Check the saved weights on Metal and time CPU answers

```sh
/usr/bin/time -l python - <<'PY'
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter
import torch
from power import joint_rows
from rtt import Config, initial_parameters
from rtt_train import Decoder
from rtt_train.paired import grouped

torch.set_num_threads(1)
rows, _, held = grouped(joint_rows("train"))
texts = [r["text"] for r, h in zip(rows, held) if h]
y = torch.tensor([r["label"] for r, h in zip(rows, held) if h])
data = json.loads(Path("runs/match-mass.json").read_bytes())
times = {"zero": [], "direct": []}
error = 0
masks = answers = 0
with torch.no_grad():
    for group in (data, data["repeat"]):
        for i, run in enumerate(group["runs"]):
            seed = run["seed"]
            cfg = Config(seed=seed, k=0)
            models, predictions = {}, {}
            for gain, name in enumerate(times):
                model = Decoder(cfg, initial_parameters(cfg), meeting_bias=1, match_gain=gain)
                model.load_state_dict(torch.load(f"runs/match-mass/{name}-{seed}.pt", weights_only=True))
                gpu = Decoder(cfg, initial_parameters(cfg), meeting_bias=1, match_gain=gain)
                gpu.load_state_dict(model.state_dict())
                cpu, a = model(texts)
                metal, b = gpu.to("mps", dtype=torch.float32)(texts)
                p = cpu[:, 48:50].argmax(1)
                assert "".join(map(str, (p == y).int().tolist())) == group[name]["scores"]["true"]["correct_bits"][i]
                assert torch.equal(p, metal[:, 48:50].argmax(1).cpu())
                torch.testing.assert_close(cpu, metal.cpu().double(), rtol=0, atol=1e-4)
                error = max(error, (cpu - metal.cpu()).abs().max().item())
                answers += len(p)
                for x, z in zip(a, b, strict=True):
                    assert torch.equal(x["support"], z["support"].cpu())
                    masks += sum(map(len, texts))
                models[name], predictions[name] = model, p
            batch = {name: [] for name in times}
            for rep in range(5):
                for name in (times if rep % 2 else reversed(times)):
                    start = perf_counter()
                    pred = models[name](texts)[0][:, 48:50].argmax(1)
                    ms = (perf_counter() - start) * 1000
                    assert torch.equal(pred, predictions[name])
                    if rep:
                        batch[name].append(ms)
            for name in times:
                times[name].append(mean(batch[name]))
print(masks, answers, error)
for name, values in times.items():
    print(name, median(values), min(values), max(values))
PY
```
