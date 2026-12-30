# Can the shared block fit a fixed batch?

[Protocol](experiments.md) · [Joint benchmark](control-audit.md) · [Roadmap](roadmap.md)

## Plan before fitting

This is an implementation check for #1, #2 and #6. The hypothesis is that ordinary gradients through the selected scores and values suffice to fit a small, balanced training batch with the reference routing rule. Recompute the three highest earlier scores each pass. Differentiate with their indices held fixed. No gradient estimates the effect of exchanging winners.

1. Require identical support at every pass and maximum absolute state error at most `1e-10` against NumPy on CPU in float64. Check mixed lengths, appended bytes, padding, tied scores, dense and sparse support, triangle gain zero and one. Require correct gradient flow through selected scores and zero direct gradient through excluded scores. Separately check float32 Metal on the same small mixed-length input, requiring identical masks and state error at most `1e-4` for that fixture.
2. Use the pinned seed-17 joint **training** file. Select the first pair by ID at each length, all four views of both families, in file order. This fixes 16 prompts, eight per answer. Exclude all validation, test and larger examples. No search or tuning.
3. Use seeds 17 through 26. Run exactly 120 full-batch Adam updates at 0.005 on one CPU thread, width 24, four shared passes, gain one. Project the question mark state onto 256 byte logits with a zero-initialized matrix. Train by cross entropy for the ASCII answer byte. Compare with fitting just that projection from the same starting states. Require the full model to predict the correct byte by unrestricted argmax on 16/16 rows at update 120 on **every** seed. Require exact checkpoint replay. Report failures without selecting a checkpoint or seed. Budget 15 minutes and 4 GiB for this check.
4. Before and after full training, use the same weights to reselect, freeze the first support, or replay a same-length donor's supports. Run selection and recompute weights in all three. Report selected paths, next-name edit sensitivity, off-path changes, self-attention, support turnover and visible odd-cycle witnesses. Replay must preserve mean path coverage and transmit zero off-path edits. Count edits separately from training. Replay requires extra donor computation.
5. Report per-seed counts and spread across initializations on this fixed batch. No population inference across four graph families. The pass criterion concerns memorization. A trained generalization comparison needs the power calculation in #1 and fresh confirmation seeds.

## The first fit missed the all-seed criterion

On [faf1bdf](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/faf1bdfbc3d7becc73056a95dfb2375d8a16349b), the shared block and projection fit 157/160 training answers. Fitting the projection alone reached 123/160. The paired difference was 21.25 percentage points with a sample standard deviation of 8.44 points across initializations. Both used 49,920 real input bytes per seed across 120 updates, plus 1,920 padding positions. The full model updates 17,280 parameters against 6,144 for the projection. Freezing the block removes its backward pass. Equal steps and prompts do not equalize training compute.

Retraining reproduced every saved parameter exactly. Seed 19 first classified all 16 correctly at step 29 but missed one at step 120. Seed 20 never classified all 16 correctly. The other eight ended at 16/16. Selecting the best earlier step would hide instability.

## Follow-up plan before comparing consecutive updates

Does changing the winning keys immediately after an optimizer update account for most late losses of previously correct answers? This exploratory question follows the two misses above. Keep the training procedure, seeds, batch and stopping step fixed. For updates 101 through 120 compare two forward passes with identical **post-update** weights. Reselect normally in one. In the other, run the selector but override every pass with the same prompt's pre-update masks. Recompute attention in both. Neither diagnostic affects optimization.

Count a regression when a previously correct answer becomes wrong under reselection. The criterion is that preserving the prior masks prevents more than half of these regressions, pooled across seeds. Zero regressions leaves the question open. Also count all wins and losses from preserving masks, including missed improvements. Require exact agreement between the two predictions for projection-only training because the selector then never changes. Report per-seed counts. Consecutive observations reuse weights and examples, so do not treat them as independent trials. Budget another 15 CPU minutes and 4 GiB. No search or evaluation on held-out inputs.

## Keeping the old routes prevented 4 of 27 late regressions

The majority criterion failed. Across 3,200 paired decisions, keeping masks won four times on seed 19 and lost twice on seed 20. It prevented 4/6 regressions on seed 19 and 0/21 on seed 20. The other eight seeds had no late regressions. The two projection-only passes had identical logits throughout. The test asks what happens immediately after one update. It gives no estimate for training with a different policy throughout.

Each score below counts correct training answers out of 16 at update 120. The projection column trains just the final matrix. The remaining three scores use the same fully trained weights. Frozen keeps the first pass's mask within each prompt. Replay uses another prompt's masks at all passes. The last two columns concern the separate intervention across optimizer updates.

| Seed | Projection | Adaptive | Frozen | Replay | First perfect update | Regressions | Prevented |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 14 | 16 | 13 | 9 | 41 | 0 | 0 |
| 18 | 11 | 16 | 14 | 8 | 23 | 0 | 0 |
| 19 | 11 | 15 | 14 | 8 | 29 | 6 | 4 |
| 20 | 11 | 14 | 12 | 8 | Never | 21 | 0 |
| 21 | 14 | 16 | 8 | 10 | 22 | 0 | 0 |
| 22 | 14 | 16 | 16 | 6 | 49 | 0 | 0 |
| 23 | 12 | 16 | 14 | 9 | 32 | 0 | 0 |
| 24 | 13 | 16 | 9 | 10 | 31 | 0 | 0 |
| 25 | 10 | 16 | 8 | 8 | 36 | 0 | 0 |
| 26 | 13 | 16 | 16 | 10 | 23 | 0 | 0 |

Adaptive exceeded frozen by 20.63 points on average (sample SD 19.78) and replay by 44.38 (SD 8.04). These are interventions on the route policy used to memorize the batch. Every replay donor is the matched partner of the opposite label because there is just one pair of families per length. All policies score all keys and select the same number of links. The decoder computes triangle products densely. No timing or accuracy comparison here establishes an efficiency or reasoning gain.

## How learning changed the routes

For 16 training prompts and ten seeds, 53.88% of the initial selected links were replaced at the same query and pass after learning. The table uses the [path and edit definitions](control-audit.md#selected-paths-and-input-edits-measure-different-things). Turnover is the fraction of earlier links lost from one recurrent pass to the next, pooled over the three transitions. Self is the last query's fourth-pass attention to itself. Odd counts the infeasible cases with a visible odd cycle out of 80. No adaptive case shared a visible witness with either control, before or after training.

| Stage | Policy | Path | Edit | Off-path changes | Turnover | Self | Odd |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | Adaptive | 49.07% | 69.56% | 605/1329 | 24.13% | 10.26% | 2 |
| Initial | Frozen | 28.55% | 42.02% | 495/2081 | 0% | 16.65% | 0 |
| Initial | Replay | 49.07% | 49.07% | 0/1329 | 24.13% | 19.93% | 2 |
| Fitted | Adaptive | 41.34% | 60.66% | 606/1566 | 27.48% | 2.30% | 1 |
| Fitted | Frozen | 24.24% | 36.82% | 502/2231 | 0% | 4.19% | 0 |
| Fitted | Replay | 41.34% | 41.34% | 0/1566 | 27.48% | 16.09% | 1 |

The path difference between adaptive and replay was zero throughout. Their edit rates and self weights diverged. The [per-seed report](../examples/tiny-training.json) includes every pass's self weights, initial and final diagnostics, both losses and both sets of late counts. IDs index the selected rows in file order, starting at zero. The initial all-zero projection ties every byte, so unrestricted argmax initially picks byte zero. The targets are bytes 48 and 49.

## Reproduce

Started from main `3121425` in a clean detached worktree. The [first plan](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/e5ae18e7fc30861ffcb2917f4fc1221baf9429e3) preceded fitting. The [follow-up plan](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/97b4ffceb0f1daa689a1345caed7a591ac2eefdf) preceded the [combined run](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/51f4ec6853e9a958841995ea0b6a58d1e5b93c22). Apple M1 Max, 32 GiB, macOS 27.2.1 arm64, CPython 3.13.0, NumPy 2.3.5, PyTorch 2.10.0. Use a fresh environment at the repository root.

```sh
python -m pip install -r requirements.txt torch==2.10.0
python -m unittest discover -s tests -v
python scheduling.py --joint --seed 17 --views 4
diff -u examples/joint-manifest.json runs/joint/manifest.json
/usr/bin/time -l python -m rtt_train > runs/tiny.json
diff -u examples/tiny-training.json runs/tiny.json
```

The byte diff above checks a repeat on the original Mac. For a cross-platform run use `python -m rtt_train.check_tiny` in place of that last diff. The [E1a criteria](reproductions/e1a-tiny-training.md#4-acceptance-criteria-declared-before-execution) require matching inputs, order, settings and outcomes. The checker requires identical JSON structure and discrete values, including correct row IDs and batch decisions. It prints any accepted numerical differences. The absolute limits on the reported decimals are 0.000001 before training and 0.001 for post-update diagnostic fractions and losses in nats. Use the manifest diff and the original command for the input and checkpoint checks.

### Linux reproduced both training decisions (#10, #11)

In the [Linux CPU reproduction](reproductions/e1a-tiny-training.md), the two runs matched byte for byte. Against the Mac report, all 1,913 non-float values and every pre-update diagnostic agreed. The 28 differences among 1,520 floats affected seeds 20, 25, 34 and 36. The largest attention difference was 0.000005. Seed 34's tapered loss moved from 0.000895 to 0.001024 nats. These differences passed the bounds committed at a831b9e. The reports omit the full trained masks and the identity of wrong answer bytes. The agreement covers the recorded outcomes.

### Original Mac checks

The [command](../rtt_train/__main__.py) verifies the training file digest. It runs both batches below and replaces 40 local checkpoints under `runs/tiny/`. Each stores the config and model parameters. The batch lengths are 25 and 27 bytes. Each reload reproduced all 256 logits exactly. The top-level `passed` is false for the original constant rate. The second batch is under `repeat`. Both `taper_passed` fields are true. Small backend differences near a selection boundary can alter subsequent training.

All 640 pre-update prompt, depth and seed comparisons matched NumPy's supports. The largest absolute state error was 3.55e-15. The separate float32 Metal check passed on the four mixed-length test strings. It does not validate full training on Metal. The CPU command took 32.93 seconds and 330 MiB peak resident memory for the first fit. The follow-up took 37.79 seconds and 335 MiB including reference checks, both fits, checkpoint I/O, edits and interventions. A second combined run reproduced the JSON byte for byte in 39.40 seconds. These are whole process measurements with no separate inference timing. Energy and joules per correct answer are unmeasured because the local power meter required superuser access.

The two-row regression fixture also lost a previously perfect fit on seed 17, ending at 1/2. Its test verifies the final score against the reloaded checkpoint and checks every parameter group for updates. The 16-row criterion remains unchanged.

## Plan for separating late errors in #1

Starting from d93aace, repeat the entire fixed CPU check above. For each regression that also occurs with the old masks, test whether updating everything **except** the output projection suffices to lose the answer. The block here includes the byte and position tables. Cross the old and new final states with the old and new projections, holding every mask at its pre-update value. The old state with the old projection must be correct by construction. The new state with the new projection must be wrong.

Predict that in more than half of these events, changing the block alone loses the answer and changing the projection alone preserves it. Record both single changes for every qualifying row and update, including cases where either change suffices or both are necessary. In projection-only training, only the projection change should cause any losses. Require all previous scores and checkpoint tensors to reproduce. Do not change optimization. Preserve the same ten seeds, updates 101 through 120, 15 CPU minutes and 4 GiB. Report seed counts and variation across seeds. Repeated losses on one prompt are dependent. No held-out scores or search.

## Seven of 23 persistent losses followed the block change alone

The [plan](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/2079d4c796af002a54ca102236d860c5e44c59e7) predicted a majority. It failed. With pre-update masks fixed throughout, these are the effects of applying the two parts of the actual Adam update separately. Each counted answer was correct before, wrong after and also wrong after normal reselection.

| Seed | Block alone loses, projection alone correct | Projection alone loses, block alone correct | Either alone loses | Both needed to lose |
| ---: | ---: | ---: | ---: | ---: |
| 19 | 2 | 0 | 0 | 0 |
| 20 | 5 | 2 | 8 | 6 |
| Other eight combined | 0 | 0 | 0 | 0 |
| Total | 7 | 2 | 8 | 6 |

Seed 20 contributed 21 events across 11 prompts. Persistent losses averaged 2.3 per seed (sample SD 6.60). Do not count them as independent observations. The one persistent projection-only loss followed the projection change as expected. The [run](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/c7747837878bfc085df7d713903ad5b7cd01deb9) took 36.30 seconds and 337 MiB. The command above now adds the two single-change outcomes under `persistent` with one-based updates and zero-based row IDs. Every previous report field and all ten checkpoint parameter sets reproduced exactly. Each intervention tests an immediate prediction change, without retraining after the intervention.

## One matched change to the update size

Because both parts of the update contributed to losses, test a smaller step for **both** late in training. Keep Adam at 0.005 through update 60. For updates 61 through 120 multiply that rate by the number of updates remaining including the current one, divided by 60 (so update 61 is also at full rate). No search. Compare with constant 0.005 on the same 16 training rows, batch order, initializations 17 through 26, width, precision, routing policy, optimizer state through step 60 and 120-update budget. Use the same reference and checkpoint checks. Budget 15 CPU minutes and 4 GiB. Energy remains unmeasured.

Prediction and primary decision for #1. Require all ten final unrestricted training scores to be 16/16. Also report late regressions, first perfect step and paired differences with sample SD. Keep a failure even if an earlier checkpoint passed. This is a training diagnostic with no generalization inference. If successful, repeat the frozen comparison on seeds 27 through 36 and the second pair by ID at each training length, using the same criterion. No validation or test input enters either batch.

The [first comparison](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/5c6ae8b8e926157ea88f8e1fdde9c3f9b9b395cb) passed. With the decreasing rate the model fit 160/160 instead of 157/160 training answers. The paired mean difference was +1.88 points (sample SD 4.22). Seed 20 first reached a perfect fit at update 87. There was one late regression across all ten seeds. The constant-rate report fields and tensors reproduced exactly. The whole command took 52.61 seconds and 339 MiB. No step size or checkpoint was selected from a search.

Proceed with the [planned repeat](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/f04f3bd942f5988d7feac17c6865e92c0dd2ffb0) unchanged. Use the same full command including the constant-rate route diagnostics and projection control for the second training batch. Changing both seeds and prompts tests repeatability across batches without identifying their separate effects.

## The second batch tied at 160/160

[Both schedules](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/e63e3efbe0e042b713d9e320f54d045c124aba12) reached 16/16 on **every** new seed. The decreasing rate passed the memorization criterion twice. Its advantage over the constant rate did not repeat. Across seeds 27 through 36, the paired difference and sample SD were both zero. The projection control got 119/160. Neither full model lost a correct answer during updates 101 through 120 on the second batch. Nine of ten second-batch seeds had higher final cross entropy with decreasing steps despite the tie in accuracy. The two schedules used the same 17,280 parameters and 49,920 real input bytes per fit. Use the decreasing rate for the first validation experiment because it passed on both batches. No evidence here favors it on unseen graphs.

| Seeds | Pairs | Constant | Decreasing | Late losses, constant | Late losses, decreasing |
| --- | --- | ---: | ---: | ---: | ---: |
| 17 through 26 | train-0000, train-0061 | 157/160 | 160/160 | 27 | 1 |
| 27 through 36 | train-0001, train-0062 | 160/160 | 160/160 | 0 | 0 |

The combined CPU command ran at e63e3ef after starting from d93aace on the same M1 Max, macOS 27.2.1 arm64, CPython 3.13.0, NumPy 2.3.5 and PyTorch 2.10.0. It took 104.95 seconds and 340 MiB peak resident memory. All 40 full-model checkpoint reloads passed. A second run took 106.22 seconds and reproduced the JSON byte for byte and every parameter exactly. We ran 20 fits per schedule and 20 projection controls in total. The second batch used different training families, each with all four views. These are 32 distinct training prompts. No held-out graph was scored here. Energy was unmeasured.
