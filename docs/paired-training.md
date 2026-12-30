# Do true scheduling labels give a learning signal?

## Plan before fitting (#1, #11)

The [grouped batches](trained-routing.md#a-training-only-follow-up-for-1) restored both answers. Test the previously specified prediction that true labels are easier to fit than shuffled labels. The exploratory results in #11 used a different learning rate at the second epoch. Keep the original two-epoch decay and both ten-seed arms. Do not select an epoch or a seed.

1. Read just the pinned joint **training** rows. Keep each pair's eight views together in file order, pairs in order of first appearance. Use seeds 37 through 46. Pair each seed with the corresponding column of the first ten of 256 label permutations from 1703. Compute those on all 167 pairs before any split. Check four targets of each class per pair in each arm. Start the arms from identical parameters.
2. Use the existing adaptive decoder and training loop. Keep width 24, four passes, three earlier keys, gain one, 17,280 parameters, CPU float64, one thread and batches of 16. Use Adam at 0.005 for epoch one and taper through epoch two. Score the unrestricted 256-byte argmax after the last update. Budget ten CPU minutes and 4 GiB for 20 fits per comparison. No search. Energy unmeasured.
3. First fit all 1,336 prompts twice, 168 updates and 70,192 real bytes per fit. Score each fit against **its own training targets**. Require the previous true counts to reproduce on this Mac. Report the paired mean in percentage points, sample SD and a two-sided 95% paired t interval over ten seeds (9 degrees of freedom, conditional on these rows). The training criterion requires a mean of at least five points and lower bound above zero. This tests relative ease of fitting. A pass alone would leave transfer unresolved.
4. Separately check transfer within training, regardless of the first result. Withhold every fifth pair in the same order (one-based 5, 10, ..., 165). Fit the remaining 134 pairs from scratch, 134 updates. Score both arms against the **true** answers of all 33 omitted pairs (66 families, 264 prompts). Use the existing split checks, jointly balanced metric and 20,000 crossed draws from 1701. Require a true-label score above 50%, a paired gain of at least five points and a positive lower crossed 95% bound to consider a validation follow-up. Also report seed and pair intervals, missing strata, raw and square-balanced accuracy. These families have been used in earlier training experiments. This exploratory partition uses fewer updates. Independent confirmation would need untouched families.
5. Keep validation, test and larger inputs out of both comparisons. A failure blocks advancing this recipe on these results. It cannot rule out other representations, budgets or routing policies.

## Neither comparison reached five points

**On families withheld from fresh fits, true labels gained 0.582 percentage points over shuffled labels.** The crossed 95% interval ran from -2.770 to +4.093. Both arms received the same prompts at the same budget. A model that always says “no” scores 50% here.

| Fit targets | Correct on all training rows | Raw on omitted pairs | Square balanced | Joint balanced |
| --- | ---: | ---: | ---: | ---: |
| True | 52.552% | 50.038% | 50.312% | 50.207% |
| Shuffled | 51.766% | 49.697% | 51.300% | 49.625% |

The first column of scores comes from separate full fits. All ten true counts reproduced [the previous run](trained-routing.md#a-training-only-follow-up-for-1). The mean paired training difference was +0.786 points, sample SD 1.593, 95% interval -0.354 to +1.926. On the 1,072 rows used for the smaller fits, the models scored 51.502% on true targets and 53.284% on shuffled targets. Each smaller fit used 56,160 real bytes and 1,088 padding positions against 70,192 and 1,312 in the full fits.

For transfer the seed-only interval was -1.362 to +2.321 points and the pair-only interval was -0.958 to +2.580. Three of ten joint strata contained one pair each. In 16,972 of 20,000 draws at least one stratum was absent, averaging 1.502 missing per draw. The four disconnected families are too few for a separate score. The [report](../examples/paired-training.json) lists fit counts by seed, both sets of paired differences, and correctness bits in omitted-pair order, seeds 37 through 46. Each initialization is coupled to a single label permutation.

Keep this recipe off validation. Neither comparison met the criterion. The intervals include zero, so the sign is unresolved. The longer trajectories in #11 used a different schedule and remain unverified here. More training accuracy would still leave transfer in question.

## Reproduce

The [plan](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/d3998b40b053a05ed53dbfc90890921284862ddf) preceded the [40 fits](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/411a538fb0fbcf731012a85e1e8a9f946c3ace4b). Started from e6557ea on an Apple M1 Max with 32 GiB, macOS 27.2.1 arm64, CPython 3.13.0, NumPy 2.3.5 and PyTorch 2.10.0. The whole process took 89.93 seconds and 632 MiB peak resident memory, including both comparisons, checks and intervals. Part overlapped the power calculation. No energy measurement.

```sh
python scheduling.py --joint --seed 17 --views 4
diff -u examples/joint-manifest.json runs/joint/manifest.json
OPENBLAS_NUM_THREADS=1 python -m rtt_train.paired > runs/paired.json
diff -u examples/paired-training.json runs/paired.json
```

## Does full access suffice? (#11)

The three-key model missed the transfer criterion. Give each query every earlier key (k = 0) and test whether the true-label fit now clears that criterion against its own shuffled control. Each question mark then has direct access to both letters in every conflict on every pass. The dense model also admits more triangle products and removes top-k selection. This changes the available computation. Estimate a label effect within each architecture and make no equal-cost routing claim.

Repeat the same 134-update fits and 33-pair check with that single change. Keep seeds 37 through 46, the exact 1703 targets, access to training rows, order, parameter count, steps, bytes, optimizer, readout, weighting and intervals fixed. Require above 50% jointly balanced, at least five points over shuffled and a positive lower crossed 95% bound. Require all previous sparse scores to reproduce. Budget an additional ten CPU minutes and 4 GiB for 20 dense fits. The outcome informs the next hypothesis on these inspected rows. Keep all other splits out.

### Full access also missed the transfer criterion

The dense model scored **50.454% against 50.160%** jointly balanced on the omitted families, a paired +0.294 points. The crossed 95% interval was -4.138 to +4.704, the seed interval -2.144 to +2.602 and the pair interval -2.786 to +3.144. The same strata went missing in the same draws. Raw scores were 49.356% and 49.773%. Square-balanced scores were 51.119% and 48.125%. Both models fit about 53% of their own targets (53.451% true, 53.256% shuffled).

All previous sparse counts, bits and intervals reproduced. Each pass through the 1,072 fitting prompts used 354,240 earlier links under dense access and 77,808 under the three-key rule. Both implementations allocate dense score tensors. Full access alone was insufficient at this budget. Neither label contrast establishes a difference between policies.

The [plan](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/e8ae2be724bd9101b20ccfc91c7970f4a92d4d59) preceded the [combined run](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/119cad334e102e046d814ce32b3eb7b3a8e9fb02). The reproduction command above now runs 60 fits, including 40 repeats. It took 129.79 seconds and 634 MiB on the same CPU, partly overlapping the independent replay audit. See `dense_transfer` and the two `_dense` counts per seed. Total cost across both commands was 100 fits. No validation or test scoring in either command.

Next isolate the answer objective. With three earlier keys, compare training against all 256 logits to training against the two valid logits. Keep the same projection, paired targets, 134 updates and internal split. Score **both** using the same two valid bytes. This separates changing the loss from the [effect of restricting answers after fitting](trained-routing.md#the-apparent-replay-advantage-depends-on-invalid-outputs).

## Does training on two answers help? (#1, #11)

Restricting the readout recovered invalid replay answers on the original checkpoints. Does removing the other 254 classes **during training** improve transfer at a fixed two-answer readout? Predict that the two-answer fit beats the full-vocabulary fit on true labels and clears the existing learning criterion against its own shuffled control.

* Use the previous sparse training partition and no other split. Fit 134 pairs (1,072 prompts) and score the same 33 omitted pairs (264 prompts) against true answers. Use paired initializations 37 through 46 and the existing 1703 shuffled labels assigned before splitting. Train four fresh models per seed, crossing true or shuffled targets with cross entropy over all 256 logits or just columns 48 and 49. For **every** model choose the higher of those two logits at evaluation, breaking ties toward byte 48.
* Preserve the zero-initialized 24 by 256 projection and compute it in full. The other 254 columns receive zero gradient under two-answer training, so 6,096 of 17,280 parameters then stay fixed. The loss costs differ. Keep the existing width, four adaptive passes, three keys, triangle gain one, grouped order, batches of 16 and two-epoch Adam taper. Each fit uses 134 updates, 56,160 real bytes and 1,088 padding positions. Budget 20 CPU minutes and 4 GiB for all 40 one-thread float64 fits and scoring. No search.
* Primary comparison is two-answer minus full-vocabulary accuracy on the true-label fits, jointly balanced. Require a positive lower crossed 95% bound for an improvement. Also require the two-answer true score above 50%, at least five points over its shuffled fit and a positive lower crossed bound for that difference before considering validation. Report the same label contrast for the baseline and the paired difference between label contrasts. Use the existing 20,000 draws from 1701 with seed and whole-pair intervals, missing strata and per-seed differences. Reuse of these families makes this exploratory.
* Check the unrestricted full-vocabulary fit counts and all omitted-pair correctness bits against the previous sparse report. Record invalid bytes and restricted answer counts. Separately compare CPU float64 with Metal float32 inference for the ten true-label two-answer fits on the omitted prompts. Require identical masks and binary answers and maximum logit error at most 0.0001 for device agreement. Budget five minutes and 4 GiB. No energy claim without a meter. Keep validation, test and larger families out of the experiment.

### The first ten seeds missed both criteria

Two-answer training scored **52.796%** jointly balanced compared with **50.207%** for full-vocabulary training. The gain was 2.589 points. The pair-only 95% interval excluded zero, but the crossed interval ran from -1.846 to +6.754. Neither loss produced any invalid answer on the omitted prompts, even before restricting the readout. The difference here comes from fitting with different objectives.

| Loss | Targets | Raw | Square balanced | Joint balanced |
| --- | --- | ---: | ---: | ---: |
| Full | True | 50.038% | 50.312% | 50.207% |
| Full | Shuffled | 49.697% | 51.300% | 49.625% |
| Two answers | True | 51.515% | 51.976% | 52.796% |
| Two answers | Shuffled | 50.606% | 48.861% | 50.497% |

| Joint difference in points | Mean | Seed 95% | Pair 95% | Crossed 95% |
| --- | ---: | ---: | ---: | ---: |
| Two answers minus full, true | +2.589 | -0.382 to +5.536 | +0.317 to +4.287 | -1.846 to +6.754 |
| True minus shuffled, two answers | +2.299 | -1.650 to +6.572 | -0.592 to +4.094 | -3.239 to +6.761 |
| True minus shuffled, full | +0.582 | -1.362 to +2.321 | -0.958 to +2.580 | -2.770 to +4.093 |
| Change in true minus shuffled | +1.717 | -2.165 to +5.966 | -2.243 to +4.256 | -4.615 to +7.065 |

Two-answer training missed five points over shuffled labels. The label advantage ranged from -5.417 to +14.260 points across seeds. These models stay off validation. The original 20 full-vocabulary fit counts and 5,280 omitted-prompt correctness bits matched. The [report](../examples/objective.json) records every restricted correctness bit, number of yes answers and unrestricted fit count. Missing strata follow the identical draws above.

The [plan](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/b9874c28d795ae3c4b7f73ed95daf6651784831b) preceded the [40 fits](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/da89ed64094745708303330bc8e34c13cf12d9eb). Run `OPENBLAS_NUM_THREADS=1 python -m rtt_train.objective` after generating the joint rows. This took 84.49 seconds and 629 MiB peak resident memory on the M1 Max, partly overlapping reference checks. Metal agreed on all 280,640 real query masks and 2,640 answers, maximum absolute logit difference below 8.79e-8. This inference check took 3.08 seconds and 545 MiB. Energy was unmeasured.

### Check dependence on initialization before changing the model (#11)

The interval over pairs alone excluded zero for the primary comparison. Across seeds the sign changed. Test whether the positive mean survives **changing just the initial weights**. Freeze the same 33 omitted pairs, fitting order, learning rates, budgets, readouts, metrics and analysis. Use seeds 47 through 56 with the same ten permutation columns in the same order as 37 through 46. Require the original report to reproduce. Repeat all four fits for each new seed. Budget 40 CPU minutes and 4 GiB for 80 fits including the 40 repeats, plus five minutes and 4 GiB for Metal inference using the same checks on both batches.

Predict a positive mean two-answer advantage on true labels. Use the same positive crossed lower bound to call an improvement. Retain the same above-chance, five-point and positive crossed lower bound requirements against shuffled labels. Report the new group separately regardless of direction. No pooling, selection, additional groups or validation scoring. This isolates sensitivity to weight initialization on inspected families. Even a pass here would require fresh evidence before a reasoning claim.

### Do four presentations of one graph get one answer? (#11)

The four views of a family change meeting names, endpoint orientation and conflict order. They share one label. On these inspected training families, test the exploratory prediction that **more than half** the family and seed combinations give both answers under two-answer training with true labels. Compare with the matched full-vocabulary model. Repeat separately for each seed group above. A constant predictor is perfectly consistent, so interpret this diagnostic alongside accuracy.

Use the stored correctness bits in omitted-pair order. For each seed mark all four rows of each family if any two bits differ. Report the raw number of mixed families out of 660 and the jointly balanced percentage. Compare the latter against 50% and report the paired two-answer minus full difference, with the same crossed 95% intervals from 1701. Require a positive lower bound on the excess over half in both groups for a persistent majority. Count the minimum number of individual answers that must change to achieve family agreement, summing the minority count within each quartet. This count makes no assumption about which answer is correct. No additional fits, scoring, hyperparameter choices or splits. Budget one CPU minute and 2 GiB.
