# Two-hop retrieval with paired names

## Result

**Pairing renamed graphs did not remove dependence on the starting
letter.** Three models still solved almost every question for one
letter and at most 45 of 160 for each of the other seven. The dense
prerequisite failed again. Whether learning sparse routes improves
answers at fixed weights remains unresolved.

## Decision

**Six of ten passed. Eight were required.** Every model got all 1,280
one-hop questions right at both decision checkpoints. Six also got
every two-hop question right at both. Seed 410 reached a perfect final
score after missing the 56,000-update threshold. The rule required
both. We stopped before the sparse timing check and all four arms.
The 450 CPU minutes for sparse training remain unused.

## Results for every seed

Two-hop hits are out of 1,280. Each final starting-letter column is
out of 160. The minimum is the lowest final accuracy across starts.
The [record](../examples/paired-rename.json) contains both hops every
8,000 updates. Each pair of lists under `by_start` gives one-hop then
two-hop hits in A through H order.

| Seed | 56k | 64k | A | B | C | D | E | F | G | H | Minimum | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 401 | 329 | 358 | 20 | 32 | 27 | 37 | 29 | 29 | 24 | 160 | 12.50% | No |
| 402 | 1280 | 1280 | 160 | 160 | 160 | 160 | 160 | 160 | 160 | 160 | 100.00% | Yes |
| 403 | 1280 | 1280 | 160 | 160 | 160 | 160 | 160 | 160 | 160 | 160 | 100.00% | Yes |
| 404 | 1280 | 1280 | 160 | 160 | 160 | 160 | 160 | 160 | 160 | 160 | 100.00% | Yes |
| 405 | 1280 | 1280 | 160 | 160 | 160 | 160 | 160 | 160 | 160 | 160 | 100.00% | Yes |
| 406 | 1280 | 1280 | 160 | 160 | 160 | 160 | 160 | 160 | 160 | 160 | 100.00% | Yes |
| 407 | 349 | 421 | 35 | 160 | 39 | 34 | 38 | 40 | 45 | 30 | 18.75% | No |
| 408 | 246 | 337 | 30 | 29 | 27 | 22 | 155 | 27 | 23 | 24 | 13.75% | No |
| 409 | 1280 | 1280 | 160 | 160 | 160 | 160 | 160 | 160 | 160 | 160 | 100.00% | Yes |
| 410 | 342 | 1280 | 160 | 160 | 160 | 160 | 160 | 160 | 160 | 160 | 100.00% | No |

Mean two-hop accuracy rose from 69.89% at 56k to 78.72% at 64k
(10,076 of 12,800). The untruncated final 95% Student interval across
ten seeds is 54.18% to 103.26%. It describes seed variation on this
panel. The upper endpoint exceeds the physical maximum of 100%.

### Measured compute

| Seed | Fit CPU s | Fit wall s | Two-hop CPU ms | Two-hop wall ms |
| --- | ---: | ---: | ---: | ---: |
| 401 | 524.94 | 538.10 | 73.211 | 73.315 |
| 402 | 525.62 | 538.94 | 72.642 | 72.671 |
| 403 | 525.73 | 539.02 | 72.395 | 72.444 |
| 404 | 526.29 | 539.68 | 72.096 | 72.152 |
| 405 | 527.00 | 540.30 | 72.844 | 72.909 |
| 406 | 498.55 | 504.65 | 72.889 | 72.983 |
| 407 | 498.77 | 504.94 | 72.299 | 72.328 |
| 408 | 499.11 | 505.30 | 72.482 | 72.543 |
| 409 | 499.95 | 506.07 | 72.535 | 72.619 |
| 410 | 499.70 | 505.82 | 72.436 | 72.512 |

The fits used 5,125.66 CPU seconds through final scoring. Including
reporting and independent recount, the measured total was **85.48 of
100 CPU minutes**. Five single-thread processes ran concurrently.
Fit wall times overlap. CPU times include process startup. Fit wall
timers start inside the fit. Both end before the final checkpoint write.

The last two columns time one warm inference sweep of 1,280 two-hop
questions per model. Across all 12,800 attempts, CPU and wall time
were 0.725829 s and 0.726476 s. That is 56.71 and 56.76 microseconds
per attempt, or **72.04 CPU and 72.10 wall microseconds per correct
answer** including failed attempts. These times exclude training,
checkpoint loading and reference checks.

Four passes each compute six 19 by 32 projections with 32 by 32
matrices and two attention products of 19 by 19 by 32 multiply-adds.
The final head adds 32 by 256 multiply-adds. Counting two operations
per multiply-add gives 1,135,104 forward matrix FLOPs per attempt,
or 1,441,974 per correct answer. Elementwise work is outside this
count. Energy is unmeasured. No sparse cost comparison was made.

## Limits

Seven seeds passed the [earlier gate](two-hop.md) on this same panel.
This run changed seeds and replaced half the independent prompts with
renamed copies. The difference of one pass does not isolate an effect
of the consistency penalty. The per-letter counts show that the failure
pattern persisted. They cannot establish which graph information a
model used. The [dense attention swaps](fixed-weights.md) stand.

### Parked questions

Why did seeds 401, 407 and 408 retain one strong letter while 410 regained full accuracy?

## Next decision

Decide whether to redesign the two-hop training test or end this line.
Keep the gate closed pending that decision.

## Verification and reproduction

Fresh detached base 76cc0d0 on Apple M1 Max, macOS 27.3.1 arm64,
`/usr/local/bin/python` 3.13.0, NumPy 2.3.5 and PyTorch 2.10.0.
[Plan 4744e4b](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/4744e4b)
preceded training at dc079d9, recount code at 5645c9d and records at
f2c8b69. NumPy and prefix checks passed before training. All 80 model
and Adam checkpoints, 640,000 loss rows and 204,800 predictions were
checked. A separate walk over the raw pairs reproduced all letter
counts and the decision. Timed answers matched saved predictions. All 153 local tests passed.
The [record](../examples/paired-rename.json) includes checkpoint and
ordered training data hashes. Cross-host reproduction remains open
in [#19](https://github.com/zfifteen/Recurrent-Topological-Transformer/issues/19).

Commands for the completed run in a fresh output directory follow.
Timing varies by host and load. The stop remains in effect.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for seed in 401 402 403 404 405 406 407 408 409 410; do
  python -c "from rtt_train.paired_rename import gate; gate($seed)"
done
python -m rtt_train.rename_report
```

## Original plan

A reliable dense baseline would let us test whether selecting new sparse
links improves two-hop answers and whether the gain survives replacing
those links at fixed weights.

## Decision before training

Fate's direct two-hop roadmap supersedes the previous stop for this
sequence alone. Run the dense gate first. Only a pass authorizes the
timing check and then, within budget, the four separately trained arms.
No rescue analysis, route-only fine-tuning, scheduling task or three-hop
work. Preserve both the [original 7/10](two-hop.md) and the
[fixed-weight intervention](fixed-weights.md).

**Dense gate, 100 CPU minutes.** Use fresh seeds 401 through 410, with
the same panel 7303, split, architecture, initialization procedure,
Adam at 0.001, 64,000 updates and batch size as the original gate.
One CPU thread per fit, float64, four shared passes, width 32, zero
output head, no meeting bias or triangle term. Use the original 1,280
questions per hop. The historical baseline is descriptive. New seeds
and fewer independent graphs per batch preclude isolating the effect
of the penalty from this comparison.

For each hop take 12 consecutive originals from its training stream.
Add one cyclically renamed copy of each, shifting every edge endpoint,
start and answer together. Preserve edge order and digit. Shift the
first eight by 1 through 7 cycling by update, starting at 1. Shift the
last four by 4. The first eight cover every answer once and the last
four and their copies cover complementary halves. Thus each of the
48-row batches retains three examples per answer per hop. The panel
excludes entire cyclic orbits of maps from training, including copies.

Minimize mean eight-class cross entropy on all 48 rows plus the mean
over 24 pairs of half the sum of both KL divergences. Align each copy's
output distribution back to original letter coordinates first. Take
gradients through both views. No change at inference. Save pre-update
loss components, model, Adam, ordered data digest and every prediction
at the original cadence (loss every update, others every 8,000).
Record hits by starting letter at both hops for each checkpoint.
Report final worst starting-letter accuracy per seed and the mean
two-hop accuracy with its 95% t interval over ten seeds.

Use the original gate unchanged. A success needs at least 1,152/1,280
at **both** hops at **both** 56k and 64k. Require at least eight of ten
successes. Count incomplete fits as failures. Stop on failure without
timing, sparse training or retuning. Letter results are descriptive.
Passing establishes readiness for comparison, not learning routes alone.

## Conditional sparse comparison, 450 CPU minutes

Apply the [two-hop timing and decision rules](two-hop.md#routing-conditional-on-gate-and-timing-450-cpu-minutes)
with these seeds, batches and loss throughout. Include the seed 103
200-update timing run, then stop if its CPU cost plus the timed update
rate times 640,000 times 3.4 times 1.05 exceeds 27,000 CPU seconds.
Enforce the actual cumulative limit as well. Reuse dense fits. Train
all arms from scratch with paired initializations and matching data
digests. Include all ten seeds. Keep self plus up to five earlier keys.

* A reselects at each of four passes.
* B holds first-pass indices through all four passes.
* C uses the four fixed sets from schedule 7304.
* D uses one adaptive pass.

All arms compute dense scores and reweight the retained support. Check
NumPy agreement, prefix causality, key counts and schedule coverage.
At each A checkpoint also score frozen support and another prompt's
masks (within-hop cycles from 7305), holding recipient weights, states
at input and scoring rule fixed. Check donor identity and self replay.
Report contrasts against C (primary), B, unrelated replay, own frozen,
D and dense. Use paired two-sided 95% t intervals over ten seed
differences at 64k on two hops, 9 df. Support requires A beating C,
B and replay each by at least five points with all three lower bounds
positive. Count against if A reaches 90% on both hops at 64k in at least
eight seeds and the A minus C upper bound is below five. Otherwise
inconclusive, including incomplete pairs. Failure to learn is a training
result. Stop at the decision.

## Compute

Record process CPU and elapsed wall seconds for fits separately from
final two-hop inference. For each final model warm up one batch then
time the complete two-hop panel in batches of 48, including prediction.
Divide total time across all attempts by correct answers, undefined at
zero. Also report forward matrix FLOPs with multiply-add counted twice,
including dense score and value products and the 256-column head.
Exclude sorting and elementwise operations from FLOPs, include them in
timings. Compare costs per attempt and per correct answer separately
from accuracy. Time is machine and load dependent. The Mac power meter
requires superuser access. Energy is unmeasured. Make no energy or
efficiency claim.

## Drift check before execution

1. Yes. Fate directly specified this [two-hop sequence](#decision-before-training)
   for this run, replacing the separate dense continuation plan.
2. Yes for the directed sparse comparison (rung 3). The dense stage is
   its prerequisite. Rung 2, gaining a skill by training routes alone,
   stays open. Neither stage here settles that question.
3. Yes. A reliable dense baseline lets us test the fixed-weight
   dependence of any independently trained sparse advantage.
4. Yes. Decision and limits committed at 4744e4b. No live run or saved
   progress for these fits. Dense 0 of 6,000 CPU seconds used, sparse
   0 of 27,000 used. No authorization to repeat either stage.
