# Can the decoder use repeated meetings without learning their names?

## Plan before fitting (#1)

[Changing names alone](naming.md) changed roughly two in five answers. Keep the original prompt. For every byte A through M look up the trainable embedding for A. Give each earlier occurrence of the query's original letter a fixed +1 in the scaled attention scores, before both top-three selection and softmax at every pass. Digits, the question mark, padding, self and future positions get no bonus. No graph parser, source map or label enters this calculation.

A bijection on the letters preserves exactly which positions match. With tied lookups it therefore preserves every starting state and score adjustment. Induction over the four passes gives identical states, masks and logits under renaming. Order and endpoint orientation still matter. Check mixed lengths, causal prefixes, gradient sharing, exact masks and NumPy states to absolute tolerance 1e-10 before training. Require unchanged CPU masks and logits under a cyclic renaming of every omitted prompt after fitting.

**Prediction.** The fixed bonus helps on families omitted from training. The primary outcome is jointly balanced accuracy with true targets minus the same fit with shuffled targets. For each of two seed groups require at least five percentage points, a positive crossed 95% lower bound and true accuracy above 50% to consider a validation study. Also require a positive crossed lower bound against the original true-label byte model in both groups to claim an improvement over that representation. No tuning or selection. A pass still needs independent confirmation.

* Compare with zero bonus using the identical tied lookup, equality matrix and score arithmetic. Without the signal, each pair has identical input states across both labels because size and edge count match. Every deterministic two-answer prediction must score exactly half within each pair. Verify this per seed and label arm. Reproduce the [untied baseline](../examples/objective.json) on the same Mac and use its binary fits. Record raw, square-balanced and jointly balanced accuracy, per-seed correctness bits, two-answer fitting counts, number of yes answers and mixed four-view families. Unanimity alone is insufficient.
* Use the pinned joint training file, existing grouped order and omitted every fifth pair. Fit on 134 pairs (1,072 prompts), score 33 pairs (264 prompts). Use seeds 37 through 46 and repeat separately on 47 through 56 with the same ten within-pair permutations from 1703. Each arm uses true or shuffled fitting labels and true scoring labels. Use the original 20,000 draws from 1701, resampling whole pairs and seed rows. Report seed, pair and crossed intervals, reweighting represented strata and recording missing strata. Both groups reuse inspected families. This is exploratory. No model scoring on validation, test or larger families.
* Use the existing binary loss and readout, full projection, width 24, four shared passes, gain one, three earlier keys, and fixed discrete indices for backpropagation. Two epochs with the original Adam taper, batch size 16, 134 updates, 56,160 real bytes and 1,088 padded positions per fit. Record the parameter and work differences. No search. Budget 20 CPU minutes and 4 GiB each for the original objective reproduction and the 80 new fits, single-thread float64. Allow one same-host repeat at the same budget. Require identical reports.
* Save the 20 true-label +1 checkpoints. Compare CPU float64 with Metal float32 on the omitted prompts. Require identical answers and real-query supports and absolute logit error at most 0.0001. Budget five minutes and 4 GiB. Report device discrepancies separately. Energy and joules per correct answer are unmeasured without a meter.

## Plan for interventions at fixed weights (#1)

Use all 20 true-label +1 fits regardless of the learning result. Predict that letting the scores decide whether to keep a route beats both preserving every first-pass route and requiring change. For the last control, on passes two through four take the usual top three unless that set is unchanged from the preceding pass. In that case replace rank three with rank four if available. Use the model's own evolving scores with the usual earlier-index tie break. Queries with three or fewer earlier keys have no choice. This changes the fewest keys needed to enforce a different set at every eligible transition.

* Use the same omitted training pairs, binary readout, seed groups and paired intervals as above. At fixed weights require the original adaptive bits. Keep all four passes, key counts and selector calls. Include same-length donor replay from the existing 1702 permutation. Require equal average selected-path coverage with replay, zero off-path replay changes and a different mask for every eligible forced transition. Count visible odd cycles, shared witnesses and outcomes, attention to self, turnover and next-letter edit effects before and after fitting. The edit test changes the relation between occurrences too. Replay requires donor generation and the forced rule adds comparison and replacement work.
* For a routing gain require the learning criterion above and a five-point adaptive lead with positive crossed lower bound against each four-pass control in each group. Probe stopping by applying the same head at pass two of the adaptive run. Report final minus early accuracy and paired intervals. A positive lower bound and at least five points in both groups would favor spending the extra two passes. The head trained at pass four. An inconclusive difference does not establish that stopping early is safe. No policy search or validation.
* Budget 30 CPU minutes and 4 GiB for the audit, one thread. Separately measure batched inference on the 264 prompts, including selection and answer formation, excluding diagnostics and donor production. Warm each condition once per seed then alternate forward and reverse order over four repetitions. For timing stop after two actual passes and require the same answers as the intermediate readout. Report median and range of seed means. Allow five minutes and 4 GiB. No energy estimate.

## Renaming stopped changing the answer. Accuracy stayed near chance.

**All 80 fits kept every logit and route under cyclic renaming.** These 21,120 checks verify a property imposed by the tied lookup and equality matrix for any weights. Accuracy on omitted families with the +1 bonus was 49.444% and 50.397% jointly balanced. The leads over shuffled labels were below one point. Neither group met the five-point criterion. No new model advanced to validation.

| Seeds | Input signal | Fit targets | Fit hits / 10,720 | Raw % | Square balanced % | Joint % | Mixed / 660 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 37 to 46 | Tied, zero | True or shuffled | 5,360 | 50 | 50 | 50 | 0 |
| 37 to 46 | Tied, +1 | True | 5,446 | 49.394 | 47.923 | 49.444 | 254 |
| 37 to 46 | Tied, +1 | Shuffled | 5,435 | 49.659 | 47.772 | 48.605 | 199 |
| 47 to 56 | Tied, zero | True or shuffled | 5,360 | 50 | 50 | 50 | 0 |
| 47 to 56 | Tied, +1 | True | 5,442 | 49.886 | 49.355 | 50.397 | 212 |
| 47 to 56 | Tied, +1 | Shuffled | 5,417 | 49.659 | 51.573 | 49.821 | 253 |

Each zero-bonus row describes both arms separately. Every seed scored 536 of 1,072 on its fitting labels and 132 of 264 on the omitted prompts. A mixed family receives both answers across four presentations at a given seed. With +1, changing conflict order and endpoint orientation still produced hundreds of mixed families. The experiment leaves their separate contributions unresolved.

The table below gives jointly balanced differences in percentage points and 95% percentile intervals. Each row starts with +1 and true targets. The original byte model uses the same binary objective. The [report](../examples/identity.json) includes each seed. Of 20,000 paired draws, 16,972 missed at least one stratum, averaging 1.502 missing strata per draw.

| Seeds | Subtract | Mean | By seed | By pair | Crossed |
| --- | --- | ---: | ---: | ---: | ---: |
| 37 to 46 | +1 shuffled | +0.839 | -1.539 to +3.550 | -0.861 to +2.010 | -2.492 to +3.850 |
| 47 to 56 | +1 shuffled | +0.576 | -2.085 to +3.644 | -1.250 to +2.679 | -3.106 to +4.222 |
| 37 to 46 | Tied, zero | -0.556 | -2.209 to +1.262 | -1.527 to +0.596 | -2.719 to +1.716 |
| 47 to 56 | Tied, zero | +0.397 | -0.567 to +1.542 | -0.585 to +1.376 | -1.386 to +2.155 |
| 37 to 46 | Original bytes | -3.352 | -5.617 to -0.820 | -4.420 to -1.280 | -6.122 to +0.439 |
| 47 to 56 | Original bytes | -1.309 | -3.183 to +0.485 | -3.417 to +0.868 | -4.932 to +1.975 |

### Keep the batch position fixed when testing renaming

[One Linux run](https://github.com/zfifteen/Recurrent-Topological-Transformer/actions/runs/52878416020/job/163700875336) at 07a5807 failed a unit assertion comparing two renamed strings **in different batch rows**. That assertion had passed on a previous runner and on the Mac. Its log did not record the error magnitude. It changed two variables and cannot identify the cause. On the M1 Max both biases gave zero maximum logit difference in that fixture.

The revised test applies the name swap to the whole batch and requires exactly identical masks, scores, states and logits in place. It separately moves the identical byte string to another row, requiring exact masks and the existing CPU absolute tolerance of 1e-10 for states, scores and logits. The prefix check also holds row and padded width fixed. The 80-fit command already compared each renamed prompt in its original row. Its exact checks, model and results are unchanged.

### What was held fixed

Each fit used 536 examples of each class. Each evaluation used 132 of each. The 33 pairs occupy ten strata, three with one pair each. These sparse strata and the repeated use of the same families limit precision. The intervals describe initialization and pair variation conditional on the training set.

Each model stores 17,280 parameters. Two digits, a question mark and twelve letters use 15 embedding rows in the original model. Tying uses four rows, removing 264 addressable parameters. Counting 27 position rows, six 24 by 24 matrices and two answer columns gives 4,512 parameters available to the original binary loss versus 4,248 with tying. A parameter in that count need not receive a nonzero gradient.

Both tied arms build the same equality matrix once per batch and add its scaled entries four times. Including padding, each two-epoch fit compares 1,529,696 byte pairs and adds 6,118,784 score offsets. The untied baseline skips that work. All three use 622,464 selected earlier links per fit. The dense implementation still forms all scores and triangle tensors. At inference each four-pass policy uses 19,464 earlier links per pass over the 264 prompts. Compulsory changes apply at 17,880 query transitions per seed.

## Two extra passes corrected 950 answers and lost 966

Four passes took 81.73 ms per 264 prompts versus 41.30 ms for two. Reading the same head two passes earlier changed 1,916 of 5,280 answers. With four passes, adaptive routing changed 2,052 predictions relative to frozen masks, correcting 1,018 and losing 1,034. Compared with compulsory changes it corrected 190 answers and lost 220. These are descriptive counts across both groups on the same families. The prespecified jointly balanced contrasts follow separately.

| Seeds | Control | Control joint % | Adaptive minus control, points | Crossed 95% | Changed / 2,640 |
| --- | --- | ---: | ---: | ---: | ---: |
| 37 to 46 | Frozen | 49.755 | -0.311 | -2.667 to +1.994 | 1,126 |
| 47 to 56 | Frozen | 49.647 | +0.750 | -1.176 to +2.373 | 926 |
| 37 to 46 | Forced change | 50.659 | -1.216 | -2.937 to +0.286 | 146 |
| 47 to 56 | Forced change | 50.824 | -0.427 | -2.535 to +1.374 | 264 |
| 37 to 46 | Donor replay | 50.207 | -0.764 | -3.695 to +2.508 | 673 |
| 47 to 56 | Donor replay | 49.911 | +0.485 | -2.747 to +3.547 | 443 |
| 37 to 46 | Pass-four head at pass two | 49.595 | -0.151 | -2.534 to +2.116 | 1,079 |
| 47 to 56 | Pass-four head at pass two | 50.000 | +0.397 | -1.386 to +2.155 | 837 |

The pass-four head gave one answer per meeting count on [17 of 20 seeds](#five-fits-reduced-to-one-decision-per-size-on-the-omitted-rows) at pass two. Neither the reconfiguration criterion nor the extra-depth criterion passed. The intervals include zero. These near-chance fits leave open whether a decoder that learned the task would benefit from more passes or from preserving particular routes.

### What reached the final question mark

Path counts conflicts for which both endpoints reached the question through selected links. Edit counts conflicts where separately changing either letter affected that state. Off-path counts changed states among edits to letters outside those paths. Turnover is the percentage of selected earlier links replaced between passes. Self is final attention to the question mark itself. Odd counts visible odd cycles by affected prompt and seed, out of 2,640 infeasible observations. Percentages average the 20 initializations.

| Stage | Policy | Path % | Edit % | Off-path | Turnover % | Self % | Odd |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | Adaptive | 29.23 | 33.49 | 15,728/63,718 | 21.24 | 23.16 | 14 |
| Initial | Frozen | 18.72 | 14.81 | 7,323/82,446 | 0 | 28.72 | 0 |
| Initial | Forced | 32.52 | 37.12 | 15,726/59,845 | 34.79 | 23.12 | 21 |
| Initial | Replay | 29.23 | 5.24 | 0/63,718 | 21.24 | 23.50 | 3 |
| Fitted | Adaptive | 25.41 | 21.56 | 10,752/72,415 | 20.46 | 32.02 | 14 |
| Fitted | Frozen | 21.61 | 17.85 | 7,983/78,909 | 0 | 38.52 | 2 |
| Fitted | Forced | 28.73 | 26.37 | 12,077/66,541 | 34.88 | 32.23 | 17 |
| Fitted | Replay | 25.41 | 4.52 | 0/72,415 | 20.46 | 32.02 | 10 |

Before fitting, adaptive shared 0, 11 and 1 odd-cycle observations with frozen, forced and replay respectively. All initial answers said no. After fitting those overlaps were 1, 10 and 4. Adaptive and the corresponding control got 0 versus 1, 5 versus 5 and 1 versus 1 correct on those intersections. These samples are too small for a witness-based conclusion. Donor replay preserved average path coverage but sharply reduced edit sensitivity. With tied embeddings a changed letter must affect a match or selection to affect the state.

### Measured cost and reproducibility

| Policy | Milliseconds per batch | Range of seed means |
| --- | ---: | ---: |
| Adaptive | 81.73 | 80.21 to 85.66 |
| Frozen | 81.67 | 80.22 to 82.81 |
| Forced | 82.48 | 81.28 to 84.04 |
| Replay | 82.72 | 81.49 to 85.67 |
| Two passes | 41.30 | 40.81 to 41.82 |

These are medians of 20 seed means, each from four CPU repetitions. All timed answers matched the saved bits. Replay excludes producing the donor masks. The frozen control still ranks every key. No topology is computed for routing decisions.

The baseline took 174.97 seconds and 630 MiB peak resident memory. Two initial 80-fit commands at 04dcaf9 finished training but failed on JSON encoding of a NumPy integer (208.97 and 217.58 seconds). We changed that count to a Python integer and added a regression test. The corrected concurrent runs took 223.77 and 222.97 seconds with 696 and 689 MiB respectively. Their reports matched byte for byte. All nine tensors in each of the 20 saved checkpoints matched across all four executions. No configuration search ran.

The route audit used the first saved weights in a separate worktree while retraining ran. It took 362.65 seconds and 649 MiB, including edits and offline diagnostics. All 5,280 adaptive bits matched the corrected fits. The separate CPU timing check took 39.53 seconds and 446 MiB. Metal float32 matched CPU float64 on all 561,280 real query masks and 5,280 binary answers. Maximum absolute logit difference was below 5.07e-8. That check took 4.79 seconds and 556 MiB. Energy and joules per correct answer were unmeasured because the power meter required superuser access.

### Follow-up

The [conflict-link study](conflict-links.md) checks this proposal after measuring how much of each graph the selected routes expose.

The bias identifies repeated meetings. It does not explicitly link the two endpoints that form a conflict. Test a second fixed +1 from each second endpoint to its own first endpoint. Compare with a +1 to the first endpoint of the preceding conflict at the same queries. Skip the first conflict in both arms so that every control key exists. Keep the current repeated-name signal, tied inputs, original order, shuffled-label controls and 134 updates. The preceding key is two positions farther away, so a difference would still include distance. Check learning on omitted training pairs before increasing width, depth or routing budget.

## Reproduce on the Mac

The [identity plan](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/116e4e5e4aaf86ca3694dd6463f24e94796d13aa) and the [intervention plan](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/fba2619e1b770859d9d1559950885bdb2b41b039) preceded the new fits. Starting from 0aee32c, the original objective ran at e11709a and the [identity fits](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/27d32af0c779e52d5145c52699f39f68db9d2a3a) at 27d32af and the [route audit](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/362bccbd604b0262534d5660984e5937ecafa69a) at 362bccb. The machine was an Apple M1 Max with 32 GiB, macOS 27.3.1 arm64, /usr/local/bin/python 3.13.0, NumPy 2.3.5 and PyTorch 2.10.0. Use the [training setup](tiny-training.md#reproduce).

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scheduling.py --joint --seed 17 --views 4
cmp runs/joint/manifest.json examples/joint-manifest.json
/usr/bin/time -l python -m rtt_train.objective > runs/objective.json
cmp runs/objective.json examples/objective.json
/usr/bin/time -l python -m rtt_train.identity > runs/identity.json
cmp runs/identity.json examples/identity.json
/usr/bin/time -l python -m rtt_train.identity_routes > runs/identity-routes.json
cmp runs/identity-routes.json examples/identity-routes.json
```

The [training report](../examples/identity.json) records each target condition, including the number of fitting predictions matching that condition's targets. The [intervention report](../examples/identity-routes.json) gives one correctness bit per prompt in grouped order for each seed. Donor and witness indices are zero-based positions within the 264 omitted prompts. The before-training two-answer head breaks ties in favor of zero. Recreate the +1 checkpoints locally under `runs/identity/`. The bonus is fixed by the command and is outside the state dictionaries.

### Check Metal and time the CPU

The first command prints the CPU query count, changed masks, answer count, changed answers and maximum absolute logit error. The second prints the median, minimum and maximum of seed means in milliseconds per 264 prompts.

```sh
/usr/bin/time -l python - <<'PY'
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
data = json.loads(Path("runs/identity.json").read_text())
queries = moves = attempts = flips = 0
error = 0.
with torch.no_grad():
    for group in (data, data["repeat"]):
        for run, bits in zip(group["runs"], group["match"]["scores"]["true"]["correct_bits"], strict=True):
            cfg = Config(seed=run["seed"])
            model = Decoder(cfg, initial_parameters(cfg), meeting_bias=1)
            model.load_state_dict(torch.load(f"runs/identity/{cfg.seed}.pt", weights_only=True))
            cpu, a = model(texts)
            gpu, b = model.to(device="mps", dtype=torch.float32)(texts)
            pred = cpu[:, 48:50].argmax(1)
            assert "".join(map(str, (pred == answers).int().tolist())) == bits
            assert cpu.isfinite().all() and gpu.cpu().isfinite().all()
            error = max(error, (cpu - gpu.cpu()).abs().max().item())
            attempts += len(texts)
            flips += (gpu.cpu()[:, 48:50].argmax(1) != pred).sum().item()
            for x, y in zip(a, b, strict=True):
                queries += sum(map(len, texts))
                moves += (x["support"] != y["support"].cpu()).any(-1).sum().item()
print(queries, moves, attempts, flips, error)
assert moves == flips == 0 and error <= 1e-4
PY

/usr/bin/time -l python - <<'PY'
from dataclasses import replace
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
data = json.loads(Path("runs/identity-routes.json").read_text())
times = {name: [] for name in data["scores"]}
with torch.no_grad():
    for group in (data, data["repeat"]):
        for i, run in enumerate(group["runs"]):
            cfg = Config(seed=run["seed"])
            model = Decoder(cfg, initial_parameters(cfg), meeting_bias=1)
            model.load_state_dict(torch.load(f"runs/identity/{cfg.seed}.pt", weights_only=True))
            early = Decoder(replace(cfg, steps=2), initial_parameters(cfg), meeting_bias=1)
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

## Recheck binary answers across hosts (#16)

Use the original fitting plan and Mac bytes. Check every binary answer against
its true label to reconstruct predictions. For zero bonus every input of a given
size has the same embeddings and bias. Require one answer per size across the
omitted rows, including different pairs, and an exact yes count reconstructed
from those answers. Allow those two fields alone to change. All fitting counts,
+1 fields, scores, contrasts and protocol fields must reproduce exactly.
For the two reported examples of sign reversal (seeds 37 and 38, true targets)
inspect the unrounded yes minus no logits after the original 134 updates.
Expect a single sign per size matching the Mac decisions. Report their ranges
without a tolerance or change of argmax. Budget one CPU minute and 2 GiB.

### Five fits reduced to one decision per size on the omitted rows

We recovered the binary answers from all saved correctness bits using the
true labels. The table lists every seed where **all** 11-meeting prompts
received one answer and **all** 12-meeting prompts received one answer. The
two answers can coincide. Each such vector scores 50% under joint balancing
because size matches within every pair. This describes predictions on these
264 prompts. Hidden states and margins can still vary across graphs.

| Fit or intervention | Seeds 37 to 46 | Seeds 47 to 56 |
| --- | --- | --- |
| Zero bonus, true or shuffled | All | All |
| +1 true, adaptive | 46 | 51, 54, 55, 56 |
| +1 shuffled, adaptive | 38 | 47, 54 |
| Frozen | 37, 39, 41, 43, 44, 45 | 47, 48, 49, 51, 52, 55, 56 |
| Forced change | 46 | 51, 54, 55, 56 |
| Donor replay | 46 | 51, 54, 55, 56 |
| Pass-four head at pass two | 37, 39, 40, 41, 43, 44, 46 | All |

All five true adaptive cases had 536 fitting hits and zero mixed families.
[The review](https://github.com/zfifteen/Recurrent-Topological-Transformer/issues/16)
correctly identified the five seeds. None of their vectors equaled its
same-seed zero-bonus Mac vector. For instance seed 46 switched from zero yes
answers to 264. This distinguishes a shared accuracy and failure pattern from
identical decisions. Across 17 of 20 seeds the intermediate readout made no
distinctions within a size. Its head trained on final states. The measured
950 corrections and 966 losses leave the value of a trained exit unresolved.

### The zero-bonus signs depend on the host

The original exact repeats used the same Mac. On that Mac the objective and
identity reports reproduced again from ac84aef. In a separate check at a4d7f77
the minimum and maximum margins for each row of this table were identical.
Positive means yes. The Linux values below are rounded observations
[reported in #16](https://github.com/zfifteen/Recurrent-Topological-Transformer/issues/16),
not a local measurement.

| Seed | Meetings | Rows | Mac margin | Reported Linux margin |
| --- | ---: | ---: | ---: | ---: |
| 37 | 11 | 56 | +0.000442551 | -0.000183 |
| 37 | 12 | 208 | -0.000506706 | +0.000123 |
| 38 | 11 | 56 | +0.000168634 | -0.0000428 |
| 38 | 12 | 208 | +0.000210148 | -0.000271 |

The predictions change when the margins cross zero. This does not identify
the numerical operation that first differed between hosts. Keep the answers
and verify the invariant directly with `python -m rtt_train.check_identity`
after the objective and identity commands. CI checks the identity report in
the objective job. The reference includes the original Mac bytes.

To reproduce the margin check, after generating the joint data run the
following with the same single-thread settings (7.48 seconds, 541 MiB).

```sh
python - <<'PY'
from power import joint_rows
from rtt import Config, initial_parameters
from rtt_train import Decoder
from rtt_train.paired import grouped
from rtt_train.validation import train
import torch
torch.set_num_threads(1)
rows, targets, held = grouped(joint_rows("train"))
texts = [r["text"] for r, h in zip(rows, held) if not h]
prompts = [r["text"] for r, h in zip(rows, held) if h]
for seed in (37, 38):
    cfg = Config(seed=seed)
    model = Decoder(cfg, initial_parameters(cfg), meeting_bias=0)
    train(model, texts, targets[~held, 0], binary_loss=True)
    with torch.no_grad():
        out = model(prompts)[0]
    for n in ("11", "12"):
        gap = (out[:, 49] - out[:, 48])[[t[:2] == n for t in prompts]]
        print(seed, n, len(gap), gap.min().item(), gap.max().item())
PY
```
