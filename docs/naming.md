# Does keeping meeting names fixed help the model learn scheduling?

## Plan before inspection and fitting (#1, #14)

Four descriptions of each graph differ in meeting names, conflict order and which endpoint comes first. The [previous plan](paired-training.md#most-graphs-received-both-answers) proposed naming meetings in order of first appearance. That makes names depend on the two other factors. Check #14 on the 1,336 pinned joint training rows. Count distinct unordered sets of letter pairs per family, duplicate texts, initial AB conflicts and the share of ascending conflicts. Require identical family, label, length, conflict order and endpoint positions under a bijection. If first appearance leaves multiple labeled graphs in any family, drop it as a control for shared names.

Instead, replay the exact seed-17 generator to recover the letter assigned to each source vertex in each view. Verify the entire original training sequence against the pinned file. Give each family the names in its first row in that file. Translate the other views position by position. This avoids matching symmetric vertices by an arbitrary isomorphism or exposing a canonical ordering. Require four distinct texts and **one** set of unordered letter pairs per family, both solvers correct, and the same pair, family, label and byte length for every row. Abort before fitting on any failure. This intervention requires generator metadata unavailable for new prompts.

### Agreement audit

First reconstruct all eight [loss experiment](../examples/objective.json) arms from the saved correctness bits and true labels. Check each yes count and count mixed quartets and minimum changes to unanimity. For each seed with yes rate $p$, independent answers give a mixed quartet with probability $1-p^4-(1-p)^4$. Sum the expected counts over seeds. Among the six pairs of views in a quartet with $y$ yes answers, $y(4-y)$ disagree. Report one chance-corrected agreement per arm, $1-\sum D / \sum 2p(1-p)$, with $D$ the mean disagreement fraction per seed. Weight families equally here. A zero denominator is undefined. Shared difficulty or common bytes could also produce agreement. Compare against shuffled training, including for the original prompts. These descriptive checks use no new fits.

Use the same 20,000 paired seed and whole-pair draws as the accuracy analysis (1701), recomputing yes rates and agreement within each draw. Report crossed 95% percentile intervals for agreement and paired changes. Predict that sharing names increases agreement even for shuffled labels. Require a positive lower bound for an increase. A raw majority of mixed quartets does not by itself measure agreement relative to chance.

### Matched training

Predict that sharing names improves true-label accuracy at fixed training budget. Use the two-answer loss, full projection and two-answer readout from [the earlier comparison](paired-training.md#does-training-on-two-answers-help-1-11). Reproduce its original-input report exactly on the Mac. Use the identical 134 fitting pairs, 33 omitted pairs, order, seeds 37 through 46, ten within-pair label permutations from 1703, and true and shuffled targets. Repeat separately on seeds 47 through 56 with the same label permutations and families. Report both groups regardless of sign. No search, pooling or scoring on validation, test or larger families.

Keep 17,280 parameters, width 24, four adaptive passes, three earlier keys, gain one, one CPU thread, float64, batches of 16 and two Adam epochs with the existing taper. Each fit uses 134 updates, 56,160 real bytes and 1,088 padding positions. No new randomness. Budget 20 CPU minutes and 4 GiB for 40 new fits, five minutes and 4 GiB for audits and Metal inference. Check the true-label fits against Metal float32 on omitted inputs, requiring identical answers and real query masks and maximum absolute logit difference at most 0.0001. Energy unmeasured without a meter.

The primary effect is jointly balanced accuracy with shared names minus original names for true-label fits. For each group require a positive crossed 95% lower bound, shared accuracy above 50%, and at least five points over the shared shuffled control with a positive crossed lower bound before considering validation. Report raw and square-balanced scores, each label contrast, their difference, seed and pair uncertainty and missing strata using the existing evaluator. Agreement is a separate diagnostic. To separate the immediate effect of changing letters from retraining, also score the original true-label checkpoints on the shared prompts and count flips on the changed rows. These families have already been inspected. Even a pass requires independent confirmation.

### Reproduction check (#10, #14)

Repeat the existing paired and objective commands on the Mac from 8eb0689, pinned train rows, single CPU thread, 40 CPU minutes and 4 GiB per command. Require exact reports. For Linux, test the reported discrepancy separately from the examiner's E1b validation assignment. Require exact objective and sparse transfer, seeds and structure. Check the reported full and dense differences by seed against #14, including the number of changed prediction bits. Treat observed cross-host differences as discrepancies even if the original decision holds. Do not convert them into general numerical tolerances.

## The first conflict became AB on every row

The [audit](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/daf623b3d77ac466fec8f0ab82c213a3d22f9583) confirmed #14. Naming by first occurrence left **four** labeled graphs in every family. It also made the first conflict identical across all 1,336 prompts. We dropped that intervention. The generator already knows which vertex each letter represents. Reusing its first in-file map gave exactly one labeled graph per family without changing the order of either the conflicts or their endpoints.

| Training text | Labeled graphs per family, all 334 families | First conflict AB | Ascending pairs out of 15,544 | Duplicate prompts |
| --- | ---: | ---: | ---: | ---: |
| Original | 4 | 7 | 7,756 | 0 |
| First occurrence | 4 | 1,336 | 10,049 | 0 |
| Shared names | 1 | 7 | 7,857 | 0 |

Both solvers agreed with the labels throughout. The 334 anchor texts stayed unchanged. Each other text changed by a bijection on its meeting letters. The [report](../examples/shared.json) gives SHA-256 digests of the text in pinned training file order with one LF after each prompt. The model sees the resulting bytes. The auxiliary maps stay outside the model.

## Agreement relative to each model's answer frequency

On the original prompts the two-answer models trained on real labels produced fewer mixed quartets than independent answers with the same yes rates predict. The same was true with shuffled labels. For the two-answer loss, both differences between true and shuffled agreement had crossed intervals including zero. These estimates use the same 66 families in both groups. A mixed count measures departures from unanimity. Its expectation depends on how frequently a model says yes.

| Seeds | Loss | Targets | Yes | Mixed / 660 | Expected | Corrected agreement | Crossed 95% |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 37 to 46 | Full | True | 59.053% | 490 | 503.9 | 0.0308 | -0.0317 to 0.0866 |
| 37 to 46 | Full | Shuffled | 52.652% | 495 | 502.9 | 0.0128 | -0.0510 to 0.0768 |
| 37 to 46 | Two | True | 51.970% | 480 | 528.8 | 0.1008 | 0.0126 to 0.1828 |
| 37 to 46 | Two | Shuffled | 46.742% | 500 | 527.8 | 0.0604 | -0.0158 to 0.1499 |
| 47 to 56 | Full | True | 51.932% | 482 | 532.2 | 0.0914 | -0.0004 to 0.2142 |
| 47 to 56 | Full | Shuffled | 43.712% | 425 | 444.5 | 0.0485 | -0.0321 to 0.1388 |
| 47 to 56 | Two | True | 46.212% | 495 | 547.0 | 0.0944 | -0.0391 to 0.2782 |
| 47 to 56 | Two | Shuffled | 41.856% | 459 | 515.9 | 0.1090 | -0.0205 to 0.2978 |

## Sharing names increased agreement without improving accuracy

For true labels, sharing names reduced mixed quartets from **480 to 361** and **495 to 356**. Both increases in chance-corrected agreement had positive crossed lower bounds. The primary accuracy estimates fell by 2.038 and 3.228 percentage points. Both crossed intervals include zero. Neither group reached five points over shuffled targets. Keep this recipe off validation.

| Seeds | Shared inputs | Raw | Square balanced | Joint balanced | Mixed / 660 | Expected | Corrected agreement | Change vs original [crossed 95%] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 37 to 46 | Fixed original weights | 49.621% | 46.583% | 49.566% | 422 | 534.8 | 0.2256 | +0.1248 [0.0273, 0.2291] |
| 37 to 46 | Refit true | 51.591% | 48.508% | 50.758% | 361 | 521.2 | 0.3283 | +0.2274 [0.0724, 0.3798] |
| 37 to 46 | Refit shuffled | 49.318% | 46.714% | 48.854% | 344 | 484.2 | 0.3029 | +0.2426 [0.0605, 0.4193] |
| 47 to 56 | Fixed original weights | 50.379% | 50.786% | 50.645% | 383 | 547.8 | 0.3212 | +0.2269 [0.1102, 0.3535] |
| 47 to 56 | Refit true | 49.886% | 46.431% | 48.478% | 356 | 502.5 | 0.3113 | +0.2170 [0.0358, 0.3857] |
| 47 to 56 | Refit shuffled | 51.174% | 50.040% | 51.426% | 371 | 532.8 | 0.3166 | +0.2076 [-0.0320, 0.4314] |

The shuffled fits also showed greater agreement by point estimate. The second group's interval crossed zero. With shared names, true minus shuffled agreement was +0.0253 and -0.0053, with both intervals including zero. Agreement alone would reward a model sensitive to repeated letters, even when those letters fail to identify a valid schedule.

| Seeds | Joint accuracy difference in points | Mean | Seed 95% | Pair 95% | Crossed 95% |
| --- | --- | ---: | ---: | ---: | ---: |
| 37 to 46 | Refit true minus original true | -2.038 | -3.814 to -0.146 | -4.262 to +1.608 | -5.955 to +3.717 |
| 47 to 56 | Refit true minus original true | -3.228 | -5.171 to -1.181 | -5.521 to +0.475 | -7.227 to +1.949 |
| 37 to 46 | Refit true minus refit shuffled | +1.904 | -1.156 to +5.134 | -1.920 to +6.029 | -4.130 to +8.289 |
| 47 to 56 | Refit true minus refit shuffled | -2.948 | -6.690 to +0.959 | -5.239 to +0.445 | -8.808 to +3.068 |
| 37 to 46 | Change in true minus shuffled | -0.395 | -5.462 to +4.491 | -4.859 to +5.365 | -8.042 to +8.219 |
| 47 to 56 | Change in true minus shuffled | -6.102 | -9.858 to -1.900 | -8.418 to -1.659 | -12.129 to +1.203 |
| 37 to 46 | Renaming at fixed weights | -3.230 | -5.327 to -1.026 | -5.208 to -0.225 | -6.953 to +1.311 |
| 47 to 56 | Renaming at fixed weights | -1.061 | -3.389 to +1.211 | -3.601 to +1.531 | -5.022 to +2.752 |

The 33 matched pairs represent ten joint strata. In 16,972 of 20,000 draws at least one stratum was missing, averaging 1.502 missing per draw. All contrasts use unrounded scores. At the original weights, just changing letters flipped 42.22% and 41.41% of answers on the 198 changed prompts per seed. All 66 anchors per seed retained their answers.

## Can keeping the earlier routes stabilize the answer? (#1, #14)

At fixed original two-answer checkpoints, changing names flipped 836 and 820 of 1,980 answers on changed rows in the two seed groups. Shared-name retraining increased agreement in both groups while missing the accuracy criteria. Next isolate the effect of letting the selected keys change. This is an exploratory intervention on the same inspected training pairs. It requires the old presentation of the problem.

On the 264 shared prompts, compare adaptive selection to replaying the four masks from the corresponding original prompt. Predict that keeping these masks reduces changes from the original answer. Primary outcome is the drop in the jointly balanced flip rate, in points, over **all** rows including unchanged anchors. Require a positive crossed 95% lower bound in both groups for a reduction. Count prevented and newly induced flips separately on the 198 changed prompts per seed. Require identical original and renamed predictions on all unchanged anchors under adaptive and original-mask replay. Reproduce both adaptive bit matrices. Report the paired jointly balanced accuracy difference against true labels. A stability benefit need not improve correctness.

Also compare adaptive to keeping the first renamed mask on all passes and to a within-length donor permutation of the renamed prompts. For a useful adaptive accuracy gain require at least five points and a positive crossed lower bound against each control in both groups. Keep the same 20,000 draws, weights, binary readout, passes, key budget and precision. Recompute selection and attention in all arms. Report selected-path and edit coverage, off-path edits, self mass, turnover, visible odd cycles and paired outcomes on common witnesses before and after training. Require exact average selected-path coverage under donor permutation and no off-path effects under fixed replay. Donor and original masks cost an additional forward pass to obtain and serve as controls only.

No new fits, additional splits, settings or model selection. Reuse the pre-update initializations and final original true-label checkpoints for seeds 37 through 46 and 47 through 56 separately. Budget 20 CPU minutes and 4 GiB, one thread. Energy unmeasured. This tests the effect of overriding selected indices at inference, including changes to attention weights on those indices. It leaves topology and energy efficiency unresolved.

### Keeping the original routes prevented some flips and introduced others

**Changing just the masks on renamed prompts changed 875 of 1,980 decisions, then 861 of 1,980.** These are the sums of prevented and induced flips. The changes went in both directions. Keeping the earlier masks reduced the jointly balanced flip rate by 1.949 points in one group and increased it by 2.873 in the other. Both intervals include zero. Neither stability nor accuracy met the criteria.

| Seeds | Adaptive flips | Prevented | Induced | Persisted with both | Flips with original masks | Balanced reduction [crossed 95%], points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 37 to 46 | 836 | 457 | 418 | 379 | 797 | +1.949 [-5.843, +9.442] |
| 47 to 56 | 820 | 389 | 472 | 431 | 903 | -2.873 [-8.091, +1.807] |

Each flip compares to the original adaptive prediction. Counts use the 198 changed prompts per seed. The balanced contrast includes all 264 prompts per seed. All 66 unchanged prompts retained their answers under both policies for each seed. A prevented flip preserves the old answer, which could itself be wrong.

| Seeds | Policy on shared prompts | Joint accuracy | Adaptive minus policy, points | Crossed 95% |
| --- | --- | ---: | ---: | ---: |
| 37 to 46 | Adaptive | 49.566% | | |
| 37 to 46 | Original four masks | 49.227% | +0.339 | -3.344 to +3.522 |
| 37 to 46 | Freeze first shared mask | 51.125% | -1.559 | -5.195 to +2.485 |
| 37 to 46 | Same-length donor | 49.178% | +0.388 | -4.292 to +4.401 |
| 47 to 56 | Adaptive | 50.645% | | |
| 47 to 56 | Original four masks | 51.043% | -0.398 | -4.668 to +3.034 |
| 47 to 56 | Freeze first shared mask | 50.562% | +0.082 | -3.423 to +3.943 |
| 47 to 56 | Same-length donor | 48.980% | +1.665 | -3.114 to +5.549 |

All four conditions ran the selector at every pass. The number of prior keys was fixed. Each replay used externally obtained masks. Attention weights, including the weight each query gives itself, were recomputed. Even the original masks leave all the letter-dependent values and attention scores free to change.

| Seeds | After training | Conflicts on selected paths | Both endpoint edits affect state | Final query self mass | Visible odd cycles | Common with adaptive, correct adaptive / control |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 37 to 46 | Adaptive | 42.02% | 61.45% | 19.86% | 18 | |
| 37 to 46 | Original masks | 42.52% | 42.51% | 37.97% | 23 | 8 rows, 4 / 5 |
| 37 to 46 | Freeze first | 28.64% | 44.08% | 28.29% | 1 | 0 rows |
| 37 to 46 | Donor | 42.02% | 42.02% | 40.09% | 29 | 2 rows, 2 / 2 |
| 47 to 56 | Adaptive | 39.06% | 58.38% | 20.47% | 17 | |
| 47 to 56 | Original masks | 39.65% | 39.65% | 40.26% | 25 | 10 rows, 7 / 5 |
| 47 to 56 | Freeze first | 25.88% | 41.46% | 26.80% | 3 | 1 row, 1 / 1 |
| 47 to 56 | Donor | 39.06% | 39.06% | 43.53% | 21 | 5 rows, 5 / 2 |

Self mass averages the final query over all four passes. Odd-cycle counts are numbers of prompts with at least one visible odd cycle, out of 1,320 infeasible seed and prompt combinations per group. Too few witnesses were visible under both policies to support a separate accuracy conclusion. The [report](../examples/name-routes.json) includes donor indices, correctness bits, seed and pair intervals, and the same diagnostics before training. Pre-update logits tied because the projection started at zero. Hard key indices were detached during training.

Donor replay exactly matched adaptive selected-path coverage on average for each seed. Under adaptive selection, edits outside those paths changed the final state in 10,077 of 25,953 and 10,220 of 27,647 cases. Neither fixed replay transmitted any such edit. The policies therefore differed in sensitivity even with comparable path coverage.

### Next test

Keep the information that two positions refer to the same meeting while removing which letter was used. Give every meeting the same embedding and add one fixed logit unit to scores for earlier occurrences of that meeting before selecting keys. Compare with the original decoder and the shared embedding without the equality term. Check prefix causality, NumPy equivalence and exact invariance to bijective renaming before fitting. Use the same grouped batches and true versus shuffled targets. Count the extra comparison work and the change in active embedding parameters. Require transfer before increasing depth or training an expansion policy.

## Reproduce on CPU

Started from GitHub main 8eb06899e37cc751d4a5f71c51645c1f3942a173 in an isolated worktree. Apple M1 Max, 32 GiB, macOS 27.3.1 arm64, /usr/local/bin/python 3.13.0, NumPy 2.3.5 and PyTorch 2.10.0. The [naming plan](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/1817ae6769d5100c316ac1fdab531ae1b140d42f) preceded [the first fits](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/d0e9c74f8d88a550a1c962c2a89d89eae4e58f57). The [intervention plan](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/a6d0f805d2b08dbff3cc6caa2c60271e2e792aa1) preceded [the route test](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/b86e933e4eefa8d1e9a8942bb2d16b278cd783aa).

Use the [training dependencies](tiny-training.md#reproduce). The objective command replaces the local original checkpoints in `runs/objective`. The shared command replaces the true-label checkpoints in `runs/shared`. The route intervention uses the original checkpoints. Generation verifies the split manifest. Only the training rows enter these experiments.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scheduling.py --joint --seed 17 --views 4
diff -u examples/joint-manifest.json runs/joint/manifest.json
python naming.py
python -m rtt_train.objective > runs/objective.json
cmp examples/objective.json runs/objective.json
python -m rtt_train.shared > runs/shared.json
cmp examples/shared.json runs/shared.json
python -m rtt_train.name_routes > runs/name-routes.json
cmp examples/name-routes.json runs/name-routes.json
```

The objective reproduction took 166.45 seconds and 633 MiB peak resident memory for 80 fits. The first 40 shared-name fits took 97.09 seconds and 630 MiB including the input and agreement checks. A repeat at 1f1b453 took 99.28 seconds and 636 MiB with byte-identical output. The [paired reproduction](paired-training.md#linux-and-mac-retraining-differ-on-four-fit-counts-10-14) took another 133.55 seconds and 627 MiB for 60 fits. The route intervention took 371.36 seconds and 713 MiB including the pre-training and post-training edit audits. No parameter search. Some commands overlapped. These wall times include checks and do not measure deployment latency. Energy and joules per correct answer were unmeasured because `powermetrics` required superuser access.

### Metal inference

Reloading all 20 true-label shared checkpoints reproduced the saved CPU answers. Metal float32 matched CPU float64 on 561,280 real query masks and 5,280 two-answer decisions. Maximum absolute error over all 256 logits was below 1.05e-7. The repeat took 8.39 seconds and 555 MiB including generator replay. Training stayed on the CPU.

```sh
python - <<'PY'
import json
from pathlib import Path
import torch
from naming import shared_training
from power import joint_rows
from rtt import Config, initial_parameters
from rtt_train import Decoder
from rtt_train.paired import grouped

torch.set_num_threads(1)
rows, _, held = grouped(shared_training(joint_rows("train"))[0])
check = [r for r, h in zip(rows, held) if h]
texts = [r["text"] for r in check]
answers = torch.tensor([r["label"] for r in check])
report = json.loads(Path("runs/shared.json").read_text())
bits = [row for group in (report, report["repeat"])
        for row in group["shared"]["scores"]["true"]["correct_bits"]]
queries = moves = flips = 0
error = 0.
with torch.no_grad():
    for seed, expected in enumerate(bits, 37):
        cfg = Config(seed=seed)
        model = Decoder(cfg, initial_parameters(cfg))
        model.load_state_dict(torch.load(f"runs/shared/{seed}.pt", weights_only=True))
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
