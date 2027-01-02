# Research log

## 2027-01-02

### Paired renaming left the starting-letter shortcut in place

The [two-hop gate with renamed copies](docs/paired-rename.md) passed
6/10 fresh seeds against eight required. At 64k seeds 401, 407 and
408 solved at least 155/160 questions for one letter each, at most
45/160 for every other letter. Seed 410 missed 56k. Mean final two-hop
accuracy was 78.72%. No sparse timing or training. Stop here.

Detached base 76cc0d0, plan 4744e4b, training dc079d9, recount 5645c9d,
[records](examples/paired-rename.json) f2c8b69. Apple M1 Max, macOS
27.3.1 arm64, Python 3.13.0, NumPy 2.3.5, PyTorch 2.10.0. The gate
used 85.48 CPU minutes. Dense inference took 72.04 CPU microseconds
per correct two-hop answer. Energy unmeasured. All 153 tests passed.
An independent recount verified all 204,800 predictions.

### Attention selected the answer at fixed weights

[Pattern swaps](docs/fixed-weights.md) met the support rule on the seven
dense models selected for learning two hops. One-hop and reordered donors
produced the predicted answers 99.90% and 94.24% of the time. Renaming
kept 98.125% accuracy. Own beat Frozen and Average by 87.91 and 93.42
points. Top five scored 54.62%. Exploratory transfer from 307 to 306
raised accuracy from 13.52% to 96.02%. The gate remains failed at 7/10.
No new fits or separately trained comparison. Stop here.

For #1 and #19, fresh detached base a26a7d8, plan c2c3ea0, evaluation
a55d598. Apple M1 Max, macOS 27.3.1 arm64, `/opt/homebrew/bin/python`
3.13.0, NumPy 2.3.5, PyTorch 2.10.0. Inference took 12.25 CPU seconds
of 900. Energy unmeasured. All 149 local tests passed, including Metal
parity. NumPy and exact self replay passed. An independent recount
verified the decision from individual predictions. #19's cross-host
training question stays open. Scheduling and its test stay locked.

### Two-hop gate stopped one seed short

The routing claim remains untested. We [switched to two hops](docs/two-hop.md)
for #1 and #19 after reviewing development stability and before any retrieval
routing result. Seven of ten seeds passed both hops at 56,000 and 64,000.
Eight were required. Final full-attention means were 99.98% and 82.91%.
No adaptive timing, routing or tuning ran. The three-hop failures stand.
Archived three-hop training loss for mixed seed 105 rose from below
0.000001 to 4.68 in three updates and stayed high through 72,000.

Plan 9d7d760, gate code 919056e, results d153f74. Fresh worktree at
d9e578e on Apple M1 Max, macOS 27.3.1 arm64, `/usr/local/bin/python`
3.13.0, NumPy 2.3.5 and PyTorch 2.10.0. All 145 local tests passed.
80.46 CPU minutes including record checks. Energy unmeasured. The
scheduling test remains locked. #19's cross-host question stays open.

### Stage C stopped before confirmation

No reliable recipe emerged for testing whether choosing routes improves
accuracy. [Stage C for #1](docs/retrieval-reliability.md) required every
hop at 90% on both final checkpoints. Continued mixed training passed
103 and 105. Cumulative training passed 103. Mixed 105 fell from 1,280
three-hop hits to 183, then regained 1,279 at 120,000 and all 1,280 at
128,000. No gate, further diagnostics or routing runs. The [eight-pass
draft](docs/retrieval.md#step-2-conditional-on-a-pass-and-report)
makes adaptive minus scheduled primary. #10 stays deferred.

Prespecification 7a4e6f1, training 8ec3c49, counts 7f78143. Started
at 004fdb6 in an isolated worktree on M1 Max arm64 macOS 27.3.1,
`/usr/local/bin/python` 3.13.0, NumPy 2.3.5 and PyTorch 2.10.0.
94.73 of 110 CPU minutes. All 142 tests passed. Energy unmeasured.
The scheduling test stayed locked.

### Eight passes solved retrieval for two development seeds

The [diagnostic for #1](docs/retrieval-diagnostic.md) identifies a
candidate task for testing routing. Four passes on fresh training
structures gave 25.30% on three hops after 32,000 steps. On a new
written-map split at 64,000 steps eight passes improved three-hop
accuracy by 33.57 points averaged over both training orders. Two of
three seeds answered every question correctly with eight mixed passes.
The ordered curriculum reached 89.51% on three hops at eight passes
while losing almost all shorter walks. No cell mean exceeded 90%.
The old gate remains failed. Confirmation and routing await approval.

Plan 3f847ec. Measured on Apple M1 Max arm64 macOS 27.3.1,
`/usr/local/bin/python` 3.13.0, NumPy 2.3.5 and torch 2.10.0 from a
detached worktree at c4c7880. All 138 tests passed. All 104 saved
checkpoints reproduced their prediction files. Energy unmeasured.
The scheduling test stayed locked.

## 2027-01-01

### The retrieval gate stopped before the routing comparison

The central claim remains untested. In [Step 1](docs/retrieval.md) for
#1, full attention reached 99.77%, 65.19% and 15.70% on one, two and
three hops. Zero of ten new seeds reached 90% on three hops. We used
69.00 of 120 CPU minutes and stopped. No diagnostic follow-up or Step 2.

The [roadmap](docs/roadmap.md) supersedes earlier scheduling plans.
Scheduling fits, rankings, edge order, mixed-order training and taper
are paused. CI keeps reference tests and data manifest checks while
skipping scheduling fits, including the pilot readouts. All earlier
results are retained. The scheduling test remains locked.

### Accuracy followed the edge order used in training

For #17 and #1, [420 reversed-list fits](docs/reordered.md) on the same
20 seeds restored true-label accuracy to 72.58% and 69.84% on reversed
lists. Those weights scored 49.61% and 49.22% on the original lists.
The easiest shuffled assignments did not reliably repeat across seeds
even within one order. Mixed-order training is paused for the [retrieval gate](docs/retrieval.md). The held-out test remains locked.

### Changing how the same graph is written erased the fitting gain

For #17 and #1 we [tested all 420 weight sets](docs/shuffle-structure.md).
Keeping graphs and targets fixed, reversing the list or swapping the ends
of each conflict brought accuracy to 49.5% through 50.94%. The ranking
of easy shuffles did not replicate reliably across seed groups. Cycle
and distance counts failed to predict it on both batches.

### Every seed now faces the same shuffles

The [fully crossed follow-up](docs/crossed.md) to #17 and #1 ran all 20
seeds on both 64-prompt batches. Across 420 fits, the mean lead over
shuffled training targets was +0.03 and -3.32 points. Neither batch
passed. We kept the original numerical path and the held-out test locked.

### True and shuffled labels each produced seven perfect fits

For #1 and #17 we [tested the reported fitting advantage](docs/fit-loss.md)
on two disjoint batches of 64 scheduling prompts. After 600 updates,
true labels led by 3.906 percentage points on seeds 37 through 46
and trailed by 2.656 on 47 through 56. Paired 95% intervals were
-23.872 to +31.684 and -19.277 to +13.965. Both cited seeds favored
true labels on the first batch. Both used the same three pair swaps.
The shuffle keeps the four views of each graph together. Across 20
seeds the advantage did not repeat, so we declined the larger size sweep.

On 1,072 fitting prompts all 80 dense fits finished within 0.000098
nats of even odds at 134 updates. None cleared 0.68. We deferred
ranking and kept the test split locked. On the two small batches,
13 of the 34 fits that crossed 0.68 ended above it. Tapering is paused for the [retrieval gate](docs/retrieval.md). No new validation or routing claim.

We started at e707e57 in a clean detached worktree. Apple M1 Max,
32 GiB, macOS 27.3.1 arm64, /usr/local/bin/python 3.13.0, NumPy 2.3.5,
PyTorch 2.10.0. [Reproduce](docs/fit-loss.md#reproduce) with
`python scheduling.py --joint --seed 17 --views 4`, then
`python -m rtt_train.fit_loss` (77c37bf), `python -m rtt_train.match_mass`
and `python -m rtt_train.size_shift` (9b72bf6). All previous dense
fields and 40 saved weight sets matched. A separate repeat of the
two cited seeds matched the Mac exactly. Their differences from the
Linux issue remain unexplained. Metal matched 139,776 query masks
but changed 13 of 1,344 answers. All changes came from seeds 39
and 55. We retained CPU float64 results. Energy was unmeasured.

All 117 tests passed at 4648a79. Both manifests and the objective,
identity, tiny, power, triangle and routing comparison reports matched
byte for byte. The three traces differed only in Python version.
Linux CI now checks both dense reports. On #10, the grouped training
reproduction E1c remains assigned, with no examiner PR awaiting review.

## 2026-12-31

### Two constants reproduced 96% of the answer changes

For #1 we [added the attention on earlier occurrences of a meeting](docs/match-mass.md)
to one coordinate of the message. Switching it on at the same learned
weights corrected 727 answers and spoiled 742. For each checkpoint we
measured the average change in the yes-minus-no score on fitting inputs,
one number for each meeting count. Adding those numbers to the scores
with the message disabled reproduced 1,412 of the 1,469 flips on omitted
training families. It changed another 96 answers. A single number for both
sizes missed the target in the second group.

True targets led shuffled ones by 0.113 percentage points on seeds 37
through 46 and trailed by 0.705 on 47 through 56. The crossed 95% intervals
were -1.925 to +2.693 and -2.869 to +1.489. Both groups used the same 33
omitted pairs, four passes and 134 updates. Neither reached five points.
Within-pair ranking is paused for the [retrieval gate](docs/retrieval.md). The measured shifts cancel in that comparison. No new
configuration advanced to validation. The test split stayed locked.

For #10 we merged [examiner PR #15](https://github.com/zfifteen/Recurrent-Topological-Transformer/pull/15)
at dd37fe9 after verifying the corrected checks. Both Linux digests and
a fresh CPU run matched the original [trained validation report](docs/trained-routing.md#linux-retraining-reproduced-the-recorded-decision-10-15).
The 16,960 correctness bits agree. The report leaves wrong byte identities
unknown. [E1c](https://github.com/zfifteen/Recurrent-Topological-Transformer/issues/10#issuecomment-8269717146)
now covers grouped-pair retraining on Linux.

We started from bdbf8b1 in isolated worktrees on an Apple M1 Max with
32 GiB, macOS 27.3.1 arm64, /usr/local/bin/python 3.13.0, NumPy 2.3.5
and PyTorch 2.10.0. After `python scheduling.py --joint --seed 17 --views 4`,
run `python -m rtt_train.match_mass` (0a4a3c8) and
`python -m rtt_train.size_shift` (0c41e56). [Commands and checks](docs/match-mass.md#reproduce-on-the-mac).
Repeating the 80 fits reproduced the report and all 40 saved weight sets.
Metal matched 1,122,560 CPU query masks and 10,560 answers. All 114 local
tests passed at 1946893. Energy was unmeasured.

### Adaptive routing exposed more odd cycles without a reliable accuracy gain

For #1 and #16 we [linked the two meetings in a conflict](docs/conflict-links.md)
and compared routing policies with the same six-key weights. Reselecting
exposed a complete odd cycle in 505 of 2,640 infeasible observations,
up from 293 when we froze the first routes. The decoder answered correctly
on 206 of the 505. Across all 5,280 attempts it corrected 809 frozen
answers and lost 817. Jointly balanced gains were +0.933 and -0.230
points, with crossed 95% intervals of -1.880 to +3.041 and -3.146
to +2.527. Both took about 82 ms per 264 prompts. Neither forcing a
change nor replaying donor routes established a benefit. The final head
at pass two gave one answer per size on 19 of 20 seeds.

The [120 fits](examples/conflict-links.json) kept all validation and test
families out. Linking within a conflict missed the five-point target against
shuffled labels and against a link to the preceding conflict. With all
earlier keys available, an offline solver using the original letters got
every answer right. The dense decoder scored 48.695% and 49.597% on
the same 33 omitted training pairs. More access alone did not solve the
task. Next put the same-name attention mass directly into one message
coordinate and compare with a zero multiplier at the same cost. Keep
the test split locked.

For #16, [five earlier fits](docs/meeting-identity.md#five-fits-reduced-to-one-decision-per-size-on-the-omitted-rows)
gave one answer per size. None matched the corresponding zero-bonus Mac
vector. The CI check now permits only consistent zero-bonus changes by
size and checks every other field exactly. For #10, [examiner PR #15](https://github.com/zfifteen/Recurrent-Topological-Transformer/pull/15#pullrequestreview-6568527173)
remained at f6a3aa0 with the checker revisions outstanding. E1b stays active.

We started from ac84aef in isolated worktrees on an Apple M1 Max with 32 GiB,
macOS 27.3.1 arm64, /usr/local/bin/python 3.13.0, NumPy 2.3.5 and PyTorch
2.10.0. Run `python scheduling.py --joint --seed 17 --views 4`, then
`python -m rtt_train.visibility` (8e42231), `python -m rtt_train.conflict_links`
(273fab7) and `python -m rtt_train.conflict_routes` (d4a6a21) with the
[specified output paths](docs/conflict-links.md#reproduce-on-the-mac).
Seeds 37 through 46 and 47 through 56 used 134 updates. All 96 local
tests passed at 36dfcd1. Metal matched all 1,683,840 CPU query masks and
15,840 answers checked. Energy was unmeasured.

## 2026-12-30

### Changing every meeting name left every route and logit intact

For #1 we [marked earlier occurrences of the same meeting](docs/meeting-identity.md) and gave all meeting letters the same embedding. Cyclic renaming preserved routes and logits on all 21,120 comparisons across 80 fits. With the signal turned off, each matched pair looked identical across labels and scored exactly half. With it turned on, true targets led shuffled targets by 0.839 and 0.576 percentage points on the same 33 omitted training pairs. Both crossed 95% intervals included zero. Neither reached five points.

At fixed weights, adaptive routing differed from frozen routing on 2,052 of 5,280 predictions, with 1,018 corrections and 1,034 losses. Forcing a new set of three earlier keys wherever possible also gave no reliable advantage. Four passes corrected 950 answers and lost 966 relative to stopping at two, taking 81.73 versus 41.30 ms per batch of 264. These near-chance fits leave useful stopping unresolved. Next compare an explicit link within each conflict with a link to the preceding conflict. No new model advanced to validation. The held-out test split stayed locked.

We started from 0aee32c in a detached worktree on an Apple M1 Max with 32 GiB, macOS 27.3.1 arm64, /usr/local/bin/python 3.13.0, NumPy 2.3.5 and PyTorch 2.10.0. Run `python scheduling.py --joint --seed 17 --views 4`, then `python -m rtt_train.objective`, `python -m rtt_train.identity` (27d32af) and `python -m rtt_train.identity_routes` (362bccb). Seeds 37 through 46 and 47 through 56 used 134 updates each. The two initial reports failed JSON encoding after fitting. Both corrected reports matched byte for byte and all saved weights matched across the four runs. All 93 local tests passed. Metal matched 561,280 query masks and 5,280 answers. Energy was unmeasured.

For #10 we [requested changes on examiner PR #15](https://github.com/zfifteen/Recurrent-Topological-Transformer/pull/15#pullrequestreview-6568527173). The recorded digests match the reference. The checker accepted 16,536 of 16,960 bits as complete, missed a diagnostic within tolerance and interpreted changed seeds or donors. Correctness bits leave wrong byte identities unknown. E1b remains active until the revised comparison and integrated result pass review.

For #1 a [Linux unit check](docs/meeting-identity.md#keep-the-batch-position-fixed-when-testing-renaming) failed at 07a5807 when both the name and the batch row changed. We separated those changes. Renaming must preserve every logit and route exactly in the same row. Moving the same bytes between rows uses the existing CPU numerical tolerance and still requires exact routes. The original experiment already held the row fixed.

### The Linux paired check found a third result

For #14, [Linux CI at 9d8075c](https://github.com/zfifteen/Recurrent-Topological-Transformer/actions/runs/52876950436) failed the prior bound. Seed 40 changed 47 true and three shuffled dense predictions. We reconstructed the logged report exactly and recomputed its dense lead of 0.171 points (crossed 95% interval -4.182 to +4.440). The sparse and objective reports matched. On the same M1 Max, `python -m rtt_train.paired` at 9d8075c reproduced the Mac bytes for seeds 37 through 46. Energy remained unmeasured.

The [revised check](docs/paired-training.md#a-third-linux-result-changed-both-dense-label-arms-14) at 2055549 reconstructs complete observed reports. The old limits allowed mixtures of counts and predictions never seen together. All four reports reconstructed exactly. Any new combination still fails. The numerical cause remains open. For a new discrepancy, identify the first diverging dense seed 40 update before changing the accepted evidence. E1c keeps its own criteria.

### Sharing meeting names improved agreement while accuracy stayed unresolved

For #1 and #14 we [kept the same meeting names](docs/naming.md) across four presentations of each graph. With true labels, conflicting answers fell from 480 to 361 of 660 graph and seed combinations, then from 495 to 356 with a second group of initializations. The increase persisted after accounting for each model's yes rate. Shuffled-label fits also gave positive point estimates. Jointly balanced accuracy changed by -2.038 and -3.228 percentage points. Both crossed 95% intervals included zero. Neither group reached five points over shuffled labels. No new configuration advanced to validation.

The original proposal to name meetings by first appearance left four different labeled graphs in every family and made all 1,336 prompts start their conflict lists with AB. We used the generator's actual vertex assignments instead. Both solvers agreed on all labels. Only meeting letters changed. At fixed original weights this flipped 836 of 1,980 answers on changed rows and 820 of 1,980 on repeat.

[Replaying the original masks](docs/naming.md#keeping-the-original-routes-prevented-some-flips-and-introduced-others) on the renamed prompts prevented 457 flips but introduced 418. On repeat it prevented 389 and introduced 472. Both intervals for the net change included zero. Adaptive minus frozen accuracy was -1.559 and +0.082 points. Next test whether signaling that two positions name the same meeting helps when the embedding no longer identifies the letter.

For #10 and #14, [Linux retraining](docs/paired-training.md#linux-and-mac-retraining-differ-on-four-fit-counts-10-14) matched the objective report exactly. The earlier paired report changed on four fit counts and 44 dense predictions for seed 40. The Mac evaluator recovered all Linux transfer statistics from the Linux bits. Both hosts missed the learning threshold. A second Linux result differed from the first by four prediction bits and missed the initial one-answer bound at seed 41. Both Linux reports reproduced from the recorded differences. The revised check uses the largest observed deviation at each affected field, recomputes scores and requires exact sparse and objective results. The numerical cause is unresolved. The examiner's separate [E1b assignment](https://github.com/zfifteen/Recurrent-Topological-Transformer/issues/10#issuecomment-8205590558) remains active.

We started from 8eb0689 in a clean detached worktree on an Apple M1 Max with 32 GiB, macOS 27.3.1 arm64, /usr/local/bin/python 3.13.0, NumPy 2.3.5 and PyTorch 2.10.0. Run `python scheduling.py --joint --seed 17 --views 4`, then [reproduce](docs/naming.md#reproduce-on-cpu) with `python -m rtt_train.objective`, `python -m rtt_train.shared` (d0e9c74) and `python -m rtt_train.name_routes` (b86e933). Both groups used the same 33 omitted training pairs and 134 updates per fit, seeds 37 through 46 and 47 through 56. All 88 local tests passed. Metal matched 561,280 CPU query masks and 5,280 answers. Energy was unmeasured. The test split stayed locked.

## 2026-12-29

### The same scheduling graph usually received both answers

For #1 and #11 we [changed the training loss](docs/paired-training.md#most-graphs-received-both-answers) while keeping the two valid answer choices fixed at evaluation. With two-answer training, the four presentations of a graph gave conflicting answers in 480 of 660 graph and seed combinations, then 495 of 660 with fresh weights. Even choosing the majority answer would require changing 650 and 696 predictions respectively for consistency. The views vary names, endpoint direction and conflict order together.

Two-answer training gained 2.589 and 2.690 percentage points over full-vocabulary training on true labels. Both crossed 95% intervals included zero. The leads over shuffled labels were 2.299 and 3.154 points, below five. Neither group advances to validation. We proposed naming by first occurrence. The [next audit](docs/naming.md) found that this left different names across views. Against each seed’s yes rate, the two-answer models had chance-corrected agreement of 0.101 and 0.094. Shuffled-label fits also had positive point estimates. The held-out test split stays locked.

The [first 40 fits](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/da89ed64094745708303330bc8e34c13cf12d9eb) used seeds 37 through 46. The [combined run](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/cc97563cbe39607f2dc2b94bcc14c31af89b8f5c) reproduced those fits and added seeds 47 through 56. Run `python scheduling.py --joint --seed 17 --views 4` then `OPENBLAS_NUM_THREADS=1 python -m rtt_train.objective`. Each fit used 134 updates. The same 33 training pairs were excluded from all fits. Metal matched all 561,280 masks and 5,280 answers from the 20 true-label two-answer checkpoints.

We started at 95e8f5e in a detached worktree on an Apple M1 Max with 32 GiB, macOS 27.3.1 arm64, /usr/local/bin/python 3.13.0, NumPy 2.3.5 and PyTorch 2.10.0. All 85 tests passed. Energy and joules per correct answer were unmeasured because `powermetrics` required superuser access.

For #10 and #11 the [examiner's Linux reproduction](docs/reproductions/e1a-tiny-training.md) agreed on all 1,913 recorded non-float values. Applying the 28 floating-point differences to the Mac report reproduced the published Linux digest. The local `python -m rtt_train` and `python power.py` reports matched the originals byte for byte. CI now checks both tiny batches with the declared tolerances. [E1b](https://github.com/zfifteen/Recurrent-Topological-Transformer/issues/10#issuecomment-8205590558) covers Linux retraining of the first validation comparison.

For #12, exact interpolation in 96b7118 also affected the [policy comparison](docs/triangle-routing.md#reproduce-on-a-cpu). Run `python scheduling.py --seed 17 --views 4` and `OPENBLAS_NUM_THREADS=1 python routing_comparison.py` for seeds 17 through 21. The gain-zero expansion null's lower jointly balanced endpoint changed from 44.813% to 44.812%. Every other value and both pilot reports matched. CI now regenerates the full comparison.

### Invalid outputs accounted for most of the replay gap

For #1 and #11 we [replayed donor routes](docs/trained-routing.md#the-apparent-replay-advantage-depends-on-invalid-outputs) while matching the original attention each position gave itself. Adaptive led by 4.36 points. Restricting the same logits to the two valid answers recovered 172 of 334 invalid bytes and cut the gap to 0.08 points. Both 95% intervals included zero. The shared block still showed no reliable reasoning gain.

[True labels versus shuffled labels](docs/paired-training.md) gained 0.79 points after 168 updates on all training prompts. In fresh fits that excluded 66 families, the gain on those families was 0.58 points with three earlier keys and 0.29 with all earlier keys. Neither reached five points. We kept both recipes off validation. Next compare two-answer and 256-byte training on the same 134 updates with a common two-answer readout. The test split stays locked.

For #11 the [pilot simulation](docs/experiments.md#probability-of-advancing-under-the-pilot-model-1-11) detected a five-point shift in 86.59% of draws. Just 43.64% cleared both the detection cutoff and the five-point estimate threshold. This design is exploratory for advancement. We assigned the Linux tiny-training check on [#10](https://github.com/zfifteen/Recurrent-Topological-Transformer/issues/10#issuecomment-8186354337).

We started at e6557ea in an isolated worktree on an Apple M1 Max with 32 GiB, macOS 27.2.1 arm64, /usr/local/bin/python 3.13.0, NumPy 2.3.5 and PyTorch 2.10.0. After `python scheduling.py --joint --seed 17 --views 4`, run `python power.py` (a176707) and `python -m rtt_train.paired` (119cad3). Use the original validation checkpoints from `python -m rtt_train.validation` for `python -m rtt_train.replay` (bd17ab4). All 83 tests passed. Metal matched all CPU route masks and 4,240 replay answers on seeds 37 through 46. Energy was unmeasured.

The first [Linux CI run](https://github.com/zfifteen/Recurrent-Topological-Transformer/actions/runs/52528103855) caught a rounding difference in the sparse square-balanced score (#11). With equal weights on 1,240/2,480 and 81/160 the result is exactly 50.3125%. The Mac printed 50.312 and Linux 50.313. The evaluator now averages class and stratum rates as fractions before rounding to nearest even. The trained scores and scientific decisions are unchanged.

We also checked the original and joint [pilot reports](docs/routing-pilot.md#controls) on the same CPU with seeds 17 through 21. Exact interpolation changed one stored endpoint in the original gain-zero replay control from 44.313% to 44.312%. The joint report matched byte for byte. Run `OPENBLAS_NUM_THREADS=1 python probe.py` on the original seed-17 data and add `--data runs/joint` for the joint run (96b7118).

## 2026-12-28

### The first trained routing comparison changed three answers in 4,240

For #1 we [trained the recurrent block](docs/trained-routing.md) on 1,336 prompts for two epochs. Nine of ten seeds answered “no” on every training and validation prompt. Adaptive routing scored 49.962% on jointly balanced validation against 50.000% with the first routes held fixed. The crossed 95% interval for the difference ran from -0.227 to +0.060 percentage points. The five-point target failed. Donor replay produced 344 invalid answer bytes. The [power estimate](docs/experiments.md#first-trained-routing-comparison-and-power-plan-1) used frozen random features and did not anticipate constant answers. Test and larger families stayed out of model evaluation.

Keeping matched pairs together in every training batch restored both answers on all ten seeds. Training accuracy rose from 50% to 52.55%, short of the planned five-point increase. Padding fell by 640 positions per fit. We did not try that order on validation. Next, compare true and shuffled training labels in the same balanced batches to check whether the model fits real labels more readily.

Earlier in this run, seven of 23 persistent errors occurred with the block change alone while the projection change alone preserved the answer. [Decreasing the learning rate](docs/tiny-training.md) fit 160/160 training answers on seeds 17 through 26, up from 157. Both rates reached 160/160 on new training pairs and seeds 27 through 36. This completes the tiny training check.

We started at d93aace in a clean detached worktree on an Apple M1 Max with 32 GiB, macOS 27.2.1 arm64, /usr/local/bin/python 3.13.0, NumPy 2.3.5 and PyTorch 2.10.0. After `python scheduling.py --joint --seed 17 --views 4`, run `python -m rtt_train` (e63e3ef), `python power.py` and `python -m rtt_train.validation` (12b6912, seeds 37 through 46). The [paired-batch repeat](docs/trained-routing.md#inspect-answer-bytes-and-repeat-the-balanced-batch-test) ran at 168ea3b. All 78 tests passed. Metal float32 matched every CPU float64 route mask and answer on the trained validation checkpoints. Energy was unmeasured.

### A trainable block fits all 16 prompts on eight of ten seeds

We trained the shared block for the first time (#1, #2, #6). Before training, all 640 routes matched NumPy across prompts, passes and seeds. The largest state difference was 3.55e-15. The separate Metal check passed on mixed lengths. All 75 tests passed.

The block and output projection got 157/160 training answers right. Training just the projection gave 123/160. Seeds 19 and 20 missed the planned perfect fit at the final update. Keeping the previous routes prevented 4 of 27 late losses and cost two other answers. Most losses persisted even with the same routes. Next, change the projection and recurrent weights separately while keeping routes fixed. The powered comparison on new graph families in #1 still lies ahead.

We started at 3121425 and ran [the combined experiment](docs/tiny-training.md#reproduce) at 51f4ec6 on an Apple M1 Max with 32 GiB, macOS 27.2.1 arm64, Python 3.13.0, NumPy 2.3.5 and PyTorch 2.10.0. After generating the joint data, run `python -m rtt_train` for seeds 17 through 26. The CPU report reproduced byte for byte. Energy was unmeasured.

### Keep the same conflicts when reversing their endpoints

For #9 we reproduced four ways the orientation check could accept corrupted rows on 3121425. A different graph, shuffled conflicts, a changed answer and a changed pair ID all passed. We now check the ordered conflicts and metadata against the validated originals before evaluation. The five-draw [presentation report](examples/presentations.json) reproduced byte for byte. The tests now run both the presentation and edit commands. We removed the unused deletion-only diagnostic and kept the two-way one-edit check.

Both seed-17 manifests matched and all 69 tests passed on an Apple M1 Max, macOS 27.2.1 arm64, Python 3.13.0 and NumPy 2.3.5. Next, check a trainable block on mixed lengths.

### A harder scheduling check and a limit on replay

We followed up on #8. Counting squares and three-edge paths predicted 84.21% of the original validation answers. Even after balancing on squares it scored 68.54%. All 76 validation families were one conflict away from training. Our [new joint benchmark](docs/control-audit.md) matches both counts and prevents single-edge neighbors. That classifier now scores 50% on validation and test. Each has 106 families including ten disconnected cases. Both label solvers agreed on every row and on all 1,100 small graphs.

For #6 we found that an unselected letter can change which keys win. With triangle messages on, adaptive routing and replay both reached 48.15% of the original constraints along selected paths. Editing each endpoint separately affected the final state for 68.54% and 48.15% respectively. Copying adaptive self-attention weights into replay raised sensitivity to 84.43%. Those weights themselves can carry information. We corrected the earlier description of equal access.

On the new split the random block with a trained readout scored 49.53% adaptive versus 49.67% replay. The interval includes zero. In a separate original-split check, reversing the order of names inside conflicts changed the sign of the comparison on two of five draws. We found no reliable routing advantage. Energy was unmeasured.

For #5 we reproduced invalid query handling, missing trace fields, iterator exhaustion and inconsistent pair checks. We added validation, direct arithmetic tests, command-line smoke tests and split file hashes. The original counts reproduced. [Commands, seeds and limitations](docs/control-audit.md#reproduce-the-experiments) are recorded with the audit.

A second original pilot reproduced all values, but a set changed the order of neighbor IDs in the JSON. We now sort the family IDs in both reports and check their order in tests (#8).

Next, verify padded trainable states against NumPy before training. Record the gradient rule and compare edit sensitivity before and after learning. The trained comparison and power calculation in #1 remain open.

## 2026-12-27

### Run the reference checks on pushes and pull requests

For #1 and #2 we added a read-only GitHub Actions job for Python 3.12 and 3.13. It runs the full suite, the matched graphs, both sparse and dense traces and a seed-17 manifest comparison. All 53 tests passed locally on both interpreters. The longer model experiments remain separate.

### Equal selected-path coverage still leaves the routing question open

We checked the four reviews against c4847c7. In #3, simply counting squares in the conflict graph predicted 216 of 304 validation answers. Exact matching left only 26 validation families and no disconnected cases. We kept all 76 families and added [a second score](docs/scheduling.md#four-cycle-shortcut) that balances answers within each square count. The shortcut fell from 71.05% to 50%. We also report how close each validation graph is to training.

For #4, a final question mark had message paths to both endpoints of 48.15% of conflicts with changing routes and 31.20% with frozen routes. We replayed the changing routes on other problems of equal length. Coverage matched exactly on average. The [five-seed pilot](docs/routing-pilot.md) scored 52.04% adaptive and 51.05% replay with triangle messages on. Balanced scores were 53.10% and 51.59%. The raw difference ranged from -4.21 to +6.32 percentage points in a joint 95% bootstrap over seeds and matched pairs. The two routes still exposed different evidence. We have no clear win. Energy was unmeasured.

For #1, a hand-built odd-walk detector and a trained readout got every validation answer right. The random model stayed inside the adaptive gain-one band from shuffling training labels by pair. We now export pair IDs and keep views together. For #2 we stopped repeating identical topology calculations, added prefix checks, centralized energy status and tightened input checks. The original prediction counts, edge totals and example traces reproduced. Run the [pilot](docs/routing-pilot.md#reproduce-on-a-cpu) and [policy comparison](docs/triangle-routing.md#reproduce-on-a-cpu) from fresh seed-17 data.

Next, compare a trainable block with the reference on padded inputs before fitting it. Plan the sample size before a trained comparison. The random-weight pilot cannot settle that question. A random extra-key control for expansion and release packaging remain open.

### A public model is the goal of Track C

We added [a Hugging Face release](docs/hugging-face.md) to the roadmap. The goal is for someone outside the project to download a trained RTT model, generate text and verify which parts of RTT ran. We will compare the downloaded model with both the trained candidate and its original base. The next dependency is a trained checkpoint from Track B.

### Three strong keys can leave the triangle message empty

We reproduced the [triangle audit](docs/triangle-routing.md). Across five seeds, the final position had no linked pair on the first pass in 807 of 5,080 training observations. We added two optional rules. Swapping a key closed a triangle without adding links. Expanding allowed one extra link.

With triangle messages enabled, the swap rule gained 12 correct validation predictions across four seeds and lost 12 on the fifth. Both score and swap finished at 791 of 1,520. The block still uses random weights. We left score routing as the default. Energy was unmeasured.

We also adopted [two research tracks](docs/roadmap.md). Alongside the trainable CPU reference, we will test Claude's pretrained retrofit proposal on SmolLM2 and then Qwen. The new scheduler passes synthetic checks. Comparing real one-pass logits on Apple silicon is still ahead.

### The first scheduling benchmark

We built [a two-slot scheduling task](docs/scheduling.md) and checked the labels two ways. Both solvers agreed on 1,100 small graphs and every generated prompt. The first draft had more disconnected graphs in one class. We matched component sizes too. The final dataset has 968 distinct graph families, each confined to one split. Four ways of writing each problem give 3,872 prompts.

In [the first routing pilot](docs/routing-pilot.md), we trained only a linear classifier. With triangle messages enabled, changing routes reached 52.04% on validation against 50.33% for keeping the first routes. The advantage reversed on one of five seeds. Both uncertainty intervals included zero. We could not measure energy. Next we will train the block itself, starting with a check that the trainable implementation reproduces the NumPy states.

### Founding hypothesis and reference model

We documented how Dionisio Alberto Lopez III (zfifteen) arrived at the reconfiguration hypothesis months before the topology discussion. His starting point was the brain's ability to do so much within a small physical and energy budget. We added a way to test whether choosing different routes for each problem saves enough energy to justify the extra work.

We started with a question about how attention changes over repeated passes. The first thing we learned was that a dense causal mask gives us no variation in loop counts. Selecting only one earlier position also leaves no loops.

With two earlier positions, counting triangles already tells us the loop count. That made three earlier positions a more interesting place to start. We found two seven-position examples with matching row counts, column counts and triangle totals. One has two independent loops and the other has one.

We added a small recurrent block, a switch for the triangle interaction and a read-only trace. The first runs show that the graph can reorganize even with random weights. The next useful question is whether a trained model benefits from that reorganization.
