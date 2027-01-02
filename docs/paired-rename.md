# Two-hop retrieval with paired names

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
