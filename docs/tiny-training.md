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
