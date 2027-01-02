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

The first column of scores comes from separate full fits. On the Mac, all ten true counts reproduced [the previous run](trained-routing.md#a-training-only-follow-up-for-1). The mean paired training difference was +0.786 points, sample SD 1.593, 95% interval -0.354 to +1.926. On the 1,072 rows used for the smaller fits, the models scored 51.502% on true targets and 53.284% on shuffled targets. Each smaller fit used 56,160 real bytes and 1,088 padding positions against 70,192 and 1,312 in the full fits.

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

### Linux and Mac retraining differ on four fit counts (#10, #14)

The Mac reproduced both reports byte for byte. [Linux CI](https://github.com/zfifteen/Recurrent-Topological-Transformer/actions/runs/52755435809) at 86776ab reproduced the full [objective report](../examples/objective.json) and every sparse transfer field. Linux retraining gave **25 changed fields** in the paired report. The affected fit counts are below. One additional string changed, the dense true-label correctness bits on seed 40, with 44 of 264 bits different. The other 20 differences are derived quantities. Recalculating both Linux transfer reports from those bits with the Mac evaluator reproduced every score and interval.

| Seed and fit | Mac | Linux |
| --- | ---: | ---: |
| 38, full training set, true | 729 | 732 |
| 40, dense subset, true | 549 | 543 |
| 40, dense subset, shuffled | 533 | 536 |
| 41, dense subset, true | 574 | 573 |

Linux gave +0.808 points on the full training set (seed interval -0.362 to +1.979) and +0.280 on dense transfer (crossed -4.158 to +4.669). Neither cleared the learning criterion. The source of the training divergence remains unresolved. The Mac used CPython 3.13.0 on arm64 and the runner used CPython 3.13.18 on Ubuntu 26.04 x86-64, NumPy 2.3.5 and PyTorch 2.10.0+cpu. Both ran with one thread.

For Linux use the same commands above with one thread each for OpenBLAS, OMP and MKL. The first CI run gave SHA-256 `2ba9e62665fbc33b105f4e78b9f5b44bfdfc90c5879cdbacdfce8bef953cbe58` for the paired report and an empty diff for the objective report. The observed 44-bit discrepancy is specific to this comparison. It supplies no general tolerance for future runs or the examiner's grouped training reproduction.

### A second Linux runner missed the exact digest (#14)

The [next CI run](https://github.com/zfifteen/Recurrent-Topological-Transformer/actions/runs/52757941480) reproduced the objective report again, but its paired digest differed. The first runner was on AWS and the second on Azure. The failed check did not capture the second report, so we cannot attribute the difference to a specific field or to the hardware. The first Linux digest identifies one measured result.

The [first bounded check](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/079845d6d82db4411770ecac17b3b6565b78a4f6) replaced the single paired digest check with an explicit discrepancy test against the Mac. Run `python -m rtt_train.check_paired` after producing `runs/paired.json`. That check used the four observed count differences and 44 changed bits as limits.

The [next Azure run](https://github.com/zfifteen/Recurrent-Topological-Transformer/actions/runs/52759158173/job/163295174284) **failed the one-answer limit on seed 41**. Applying its printed diff to the Mac reference reproduced SHA-256 `82b93dd5087eacc121edd53e419953031ae2598495cea855f60c05747daedf5e`. The same four counts, in table order, were 730, 545, 534 and 571. Again 44 bits changed at seed 40. The two Linux strings differed at zero-based positions 47, 57, 124 and 132. The Mac evaluator reproduced the Azure training difference of +0.793 points (seed interval -0.356 to +1.943) and dense transfer difference of +0.243 (crossed -4.188 to +4.626). Sparse transfer and the full objective report were exact.

For subsequent checks take the largest absolute discrepancy observed at each affected location across **both** verified reports. This changes the seed 41 dense true count limit from one to three. All other limits stand. Allow at most three hits for seed 38 full-set true, six and three for seed 40 dense true and shuffled respectively, and 44 changed binary answers for seed 40 dense true. Require all other counts, bits, seeds, structure, sparse transfer and the objective report to match exactly. Recompute affected summaries and require both mean differences to stay below five points. CI prints the full diff and changed row indices. These outcome-informed regression limits apply to this report alone. They do not establish equivalence or explain the source of the variation.

## Does full access suffice? (#11)

The three-key model missed the transfer criterion. Give each query every earlier key (k = 0) and test whether the true-label fit now clears that criterion against its own shuffled control. Each question mark then has direct access to both letters in every conflict on every pass. The dense model also admits more triangle products and removes top-k selection. This changes the available computation. Estimate a label effect within each architecture and make no equal-cost routing claim.

Repeat the same 134-update fits and 33-pair check with that single change. Keep seeds 37 through 46, the exact 1703 targets, access to training rows, order, parameter count, steps, bytes, optimizer, readout, weighting and intervals fixed. Require above 50% jointly balanced, at least five points over shuffled and a positive lower crossed 95% bound. Require all previous sparse scores to reproduce. Budget an additional ten CPU minutes and 4 GiB for 20 dense fits. The outcome informs the next hypothesis on these inspected rows. Keep all other splits out.

### Full access also missed the transfer criterion

The dense model scored **50.454% against 50.160%** jointly balanced on the omitted families, a paired +0.294 points. The crossed 95% interval was -4.138 to +4.704, the seed interval -2.144 to +2.602 and the pair interval -2.786 to +3.144. The same strata went missing in the same draws. Raw scores were 49.356% and 49.773%. Square-balanced scores were 51.119% and 48.125%. Both models fit about 53% of their own targets (53.451% true, 53.256% shuffled).

All previous sparse counts, bits and intervals reproduced. Each pass through the 1,072 fitting prompts used 354,240 earlier links under dense access and 77,808 under the three-key rule. Both implementations allocate dense score tensors. Full access alone was insufficient at this budget. Neither label contrast establishes a difference between policies.

The [plan](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/e8ae2be724bd9101b20ccfc91c7970f4a92d4d59) preceded the [combined run](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/119cad334e102e046d814ce32b3eb7b3a8e9fb02). The reproduction command above now runs 60 fits, including 40 repeats. It took 129.79 seconds and 634 MiB on the same CPU, partly overlapping the independent replay audit. See `dense_transfer` and the two `_dense` counts per seed. Total cost across both commands was 100 fits. No validation or test scoring in either command.

The [retrieval plan](retrieval.md) now takes priority. The earlier comparison isolated the answer objective. With three earlier keys, compare training against all 256 logits to training against the two valid logits. Keep the same projection, paired targets, 134 updates and internal split. Score **both** using the same two valid bytes. This separates changing the loss from the [effect of restricting answers after fitting](trained-routing.md#the-apparent-replay-advantage-depends-on-invalid-outputs).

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

### A similar mean gain with ten fresh initializations

Seeds 47 through 56 gave a **2.690-point** gain on true labels, positive on eight of ten seeds. The true-label two-answer fit beat its shuffled control by **3.154 points**. Both crossed intervals included zero and the latter estimate was below five. The same direction in both groups supports checking the representation under this objective. Neither group earned a validation comparison.

| Loss | Targets | Raw | Square balanced | Joint balanced |
| --- | --- | ---: | ---: | ---: |
| Full | True | 49.659% | 46.603% | 49.017% |
| Full | Shuffled | 50.530% | 49.698% | 49.932% |
| Two answers | True | 51.364% | 51.603% | 51.706% |
| Two answers | Shuffled | 48.598% | 45.746% | 48.552% |

| Joint difference in points | Mean | Seed 95% | Pair 95% | Crossed 95% |
| --- | ---: | ---: | ---: | ---: |
| Two answers minus full, true | +2.690 | +1.002 to +4.445 | -0.427 to +4.819 | -1.550 to +6.450 |
| True minus shuffled, two answers | +3.154 | -0.128 to +6.270 | +0.823 to +4.601 | -1.607 to +6.879 |
| True minus shuffled, full | -0.916 | -3.995 to +2.498 | -3.678 to +1.978 | -5.426 to +4.085 |
| Change in true minus shuffled | +4.070 | -0.827 to +9.003 | -0.241 to +7.110 | -2.948 to +10.431 |

Each difference uses paired observations before rounding. The same 16,972 draws omitted at least one stratum. Every unrestricted answer on the omitted prompts was valid. The original group reproduced exactly. Both groups used the same inspected families and permutation columns, so changing seeds checks repeatability across initial weights only.

We started from 95e8f5e on an Apple M1 Max with 32 GiB, macOS 27.3.1 arm64, /usr/local/bin/python 3.13.0, NumPy 2.3.5 and PyTorch 2.10.0. The combined command took 165.41 seconds and 631 MiB peak resident memory, partly overlapping other checks. Across the two commands we ran 120 fits, including 40 repeats, with no parameter search. Each arm computed the full projection but used a different number of classes in the loss. There was no inference cost comparison. Energy was unmeasured.

Metal matched all 561,280 real query masks and 5,280 two-answer decisions from the 20 reloaded true-label checkpoints. The maximum absolute difference across all 256 logits was below 1.58e-7. The check took 4.39 seconds and 550 MiB. This checks inference across precision and device. Training used CPU float64 throughout.

### Do four presentations of one graph get one answer? (#11)

The four views of a family change meeting names, endpoint orientation and conflict order. They share one label. On these inspected training families, test the exploratory prediction that **more than half** the family and seed combinations give both answers under two-answer training with true labels. Compare with the matched full-vocabulary model. Repeat separately for each seed group above. A constant predictor is perfectly consistent, so interpret this diagnostic alongside accuracy.

Use the stored correctness bits in omitted-pair order. For each seed mark all four rows of each family if any two bits differ. Report the raw number of mixed families out of 660 and the jointly balanced percentage. Compare the latter against 50% and report the paired two-answer minus full difference, with the same crossed 95% intervals from 1701. Require a positive lower bound on the excess over half in both groups for a persistent majority. Count the minimum number of individual answers that must change to achieve family agreement, summing the minority count within each quartet. This count makes no assumption about which answer is correct. No additional fits, scoring, hyperparameter choices or splits. Budget one CPU minute and 2 GiB.

### Most graphs received both answers

**Four presentations of the same problem produced conflicting answers in 480 of 660 family and seed combinations, then 495 of 660.** Each group contains 66 graphs evaluated on ten seeds. For the two-answer loss the jointly balanced proportion exceeded half in both groups, even at the lower crossed 95% bounds. A correct scheduling rule must give all four views the same answer. Both counts were below the independence expectations of 528.8 and 547.0 based on each seed’s yes rate. [Chance-corrected agreement](naming.md#agreement-relative-to-each-models-answer-frequency) was 0.101 and 0.094. Shuffled-label models also showed positive estimates.

| Seeds | Loss on true labels | Mixed out of 660 | Joint mixed | Crossed 95% | Minimum changes out of 2,640 |
| --- | --- | ---: | ---: | ---: | ---: |
| 37 to 46 | Full | 490 | 74.954% | 66.587 to 83.395% | 667 |
| 37 to 46 | Two answers | 480 | 72.479% | 64.552 to 80.654% | 650 |
| 47 to 56 | Full | 482 | 72.583% | 59.992 to 81.995% | 675 |
| 47 to 56 | Two answers | 495 | 75.092% | 57.544 to 88.036% | 696 |

The paired change from the full loss was -2.475 points (crossed 95% interval -12.586 to +7.330), then +2.508 (-18.261 to +22.524). A reduction in disagreement remains unresolved. The minimum changes count gives the fewest predictions that would have to flip for consistency, even allowing every graph to keep its majority answer. The check took 1.92 seconds and 298 MiB.

We proposed assigning meeting names in order of first occurrence. The [follow-up audit](naming.md#the-first-conflict-became-ab-on-every-row) showed this left four different labeled graphs in every family. We used the original generator maps to hold names fixed across views. Agreement increased while the accuracy criterion failed.

### Reproduce both groups

The [repeat plan](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/33b21b98660c70269b10bcbfd7ccf3b7326b09a8) preceded the [combined command](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/cc97563cbe39607f2dc2b94bcc14c31af89b8f5c). Start from a clean worktree with the [training dependencies](tiny-training.md#reproduce). The original group appears at the top level of the report and the second under `repeat`. The command replaces the 20 local true-label two-answer state dictionaries in `runs/objective/`.

```sh
python scheduling.py --joint --seed 17 --views 4
diff -u examples/joint-manifest.json runs/joint/manifest.json
OPENBLAS_NUM_THREADS=1 python -m rtt_train.objective > runs/objective.json
diff -u examples/objective.json runs/objective.json
```

The [presentation check](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/1c08a71f987e3f539e0e14e7ed8be46c01154c5b) groups by verified family ID within the omitted training rows. It prints each percentage and intervals for its excess over half in points, then the paired difference.

```sh
python - <<'PY'
import json
from pathlib import Path
import numpy as np
from evaluation import Evaluation
from power import intervals, joint_rows, pair_deltas
from rtt_train.paired import grouped

rows, _, held = grouped(joint_rows("train"))
fit = [r for r, h in zip(rows, held) if not h]
check = [r for r, h in zip(rows, held) if h]
metrics = Evaluation(fit, check)
_, family, sizes = np.unique(metrics.families, return_inverse=True, return_counts=True)
assert len(sizes) == 66 and (sizes == 4).all()
report = json.loads(Path("runs/objective.json").read_text())
for group in (report, report["repeat"]):
    print(group["runs"][0]["seed"])
    mixed = {}
    for name in ("full", "binary"):
        bits = group[name]["scores"]["true"]["correct_bits"]
        hits = np.array([list(map(int, row)) for row in bits])
        counts = np.stack([hits[:, family == i].sum(1) for i in range(66)], axis=1)
        minority = np.minimum(counts, 4 - counts)
        mixed[name] = (minority[:, family] > 0).astype(int)
        print(name, np.count_nonzero(minority), minority.sum(), metrics.score(mixed[name])["joint_balanced_pct"])
        print(intervals(*pair_deltas(mixed[name] - 0.5, check, metrics)))
    print(intervals(*pair_deltas(mixed["binary"] - mixed["full"], check, metrics)))
PY
```

For the separate Metal inference check, reload each true-label two-answer fit on the CPU and verify the saved bits before comparing devices.

```sh
python - <<'PY'
import json
from pathlib import Path
import torch
from power import joint_rows
from rtt import Config, initial_parameters
from rtt_train import Decoder
from rtt_train.paired import grouped

torch.set_num_threads(1)
rows, _, held = grouped(joint_rows("train"))
check = [r for r, h in zip(rows, held) if h]
texts = [r["text"] for r in check]
answers = torch.tensor([r["label"] for r in check])
report = json.loads(Path("runs/objective.json").read_text())
bits = [row for group in (report, report["repeat"])
        for row in group["binary"]["scores"]["true"]["correct_bits"]]
queries = moves = flips = 0
error = 0.
with torch.no_grad():
    for seed, expected in enumerate(bits, 37):
        cfg = Config(seed=seed)
        model = Decoder(cfg, initial_parameters(cfg))
        model.load_state_dict(torch.load(f"runs/objective/{seed}.pt", weights_only=True))
        cpu, a = model(texts)
        gpu, b = model.to(device="mps", dtype=torch.float32)(texts)
        pred = cpu[:, 48:50].argmax(1)
        assert "".join(map(str, (pred == answers).int().tolist())) == expected
        flips += (gpu.cpu()[:, 48:50].argmax(1) != pred).sum().item()
        assert cpu.isfinite().all() and gpu.cpu().isfinite().all()
        error = max(error, (cpu - gpu.cpu()).abs().max().item())
        for x, y in zip(a, b, strict=True):
            queries += sum(map(len, texts))
            moves += (x["support"] != y["support"].cpu()).any(-1).sum().item()
print(queries, moves, len(bits) * len(texts), flips, error)
assert moves == flips == 0 and error <= 1e-4
PY
```

### A third Linux result changed both dense label arms (#14)

[Run 52876950436](https://github.com/zfifteen/Recurrent-Topological-Transformer/actions/runs/52876950436/job/163696005748) at 9d8075c failed the six-answer bound. Seed 40 fitted 540 true and 529 shuffled dense targets versus 549 and 533 on the Mac. Seed 41 fitted 572 versus 574 true dense targets. Seed 40 changed 47 of 264 dense true correctness bits and three dense shuffled bits (rows 16, 150 and 254). Applying the logged diff reproduced SHA-256 `5449c695ab613377e426a7e6f523b9a5d32f3564a0e2be81e4d48d55bcbde098`. The Mac evaluator recovered both sets of transfer scores and intervals from the Linux bits. The dense difference was +0.171 points (crossed 95% interval -4.182 to +4.440). Training, sparse transfer and the full objective matched the Mac. The cause of these differences remains unresolved.

**Plan before repeating.** Replace independent limits with exact joint observations. The prior check allowed combinations of counts and bit positions never measured together. Record only the Mac report and three reconstructed Linux outcomes. Require each set of fit counts and changed row indices to occur together, rebuild the summaries from the pinned training split, and check the complete report against the recorded digest. Verify all three reconstructions locally. Reject an unobserved combination, a one-bit move, a changed summary or an unrelated field. Preserve the five-point decision check. Keep the full objective exact. This is a regression check on inspected results, with no claim of cross-host equivalence.

Repeat the existing paired command once on the Mac at 9d8075c. Require the original Mac bytes. Keep the existing seeds 37 through 46, 168 and 134 updates, single-thread float64, training rows and label permutations. Budget 20 CPU minutes and 4 GiB. Use the unchanged Linux CI jobs to check the revised instrument. No new model selection or data.

The Mac rerun matched the original report byte for byte (130.15 seconds, 616 MiB, same M1 Max and Python environment as the [identity study](meeting-identity.md#reproduce-on-the-mac)). All four measured reports reconstructed exactly using the [recorded counts and changed indices](../examples/paired-hosts.json). The [checker](../rtt_train/check_paired.py) requires one of those complete results. Each entry records the four potentially varying counts and zero-based seed 40 flip positions relative to the Mac in both dense arms. The unit test checks every reconstruction against its recorded SHA-256. It also rejects a mixture of observed counts, a new prediction bit, a changed mean and an energy status change. An unseen report requires investigation even if its differences are smaller. This supersedes the independent limits above for this experiment alone.

Reproduce with the pinned joint files and single-thread settings above.

```sh
python -m rtt_train.paired > runs/paired.json
python -m rtt_train.check_paired
python -m unittest discover -s tests -p test_train.py -k paired -v
```
