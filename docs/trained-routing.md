# Does revising a route help on new scheduling graphs?

## Plan before training

This is the first **validation** experiment for [#1](https://github.com/zfifteen/Recurrent-Topological-Transformer/issues/1). The [tiny check](tiny-training.md) passed with decreasing steps. The [power calculation](experiments.md#first-trained-routing-comparison-and-power-plan-1) sets a five-point target. Use the ten fresh weight seeds 37 through 46. Test and larger families remain reserved. No model selection or search.

* Use all 1,336 joint training rows in pinned file order twice. Train on the unrestricted ASCII answer byte. Use batches of 16 including a final eight each epoch. Use Adam at 0.005 for 84 updates, then multiply by the remaining updates including the current one divided by 84. Stop after 168 updates. Each fit uses 70,192 real input bytes, 1,952 padding positions and 17,280 parameters. Report training accuracy.
* Use the shared four-pass decoder with width 24, three earlier keys, score routing and triangle gain one. Recompute masks each pass and hold their indices fixed for gradients. Store the final checkpoint. Require exact CPU logits on reload. For a negative control fit again with one pair-preserving label permutation per seed (the first ten draws from 1703, one per model). This is a diagnostic, too few draws for a null interval. Keep the pilot's full-input odd-walk control and local-count baseline.
* Score all 424 validation prompts in one CPU float64 batch. The primary intervention compares adaptive reselection against holding pass one's mask at the same learned weights. Run selection and recompute weights for both. Also replay a different family's masks from the same length and split (1702). This costs a donor pass. Measure paths, edits, turnover, attention to self and visible odd cycles before and after. Report shared witnesses. Replay must preserve average selected-path coverage and block all off-path edits.
* Predict that adaptive minus frozen jointly balanced accuracy reaches five percentage points with a positive lower crossed 95% bound. Require the adaptive score to exceed 50% and the shuffled-label control too. Use the same 20,000 seed and matched-pair draws as in the power analysis (1701), weighted anew per replicate. Report seed-only and pair-only intervals, missing strata and the replay contrast. Failure leaves the policy unconfirmed. A pass warrants independent confirmation with a locked configuration and fresh seeds. This measures intervention at inference, without retraining a separate frozen-routing model.
* Budget 20 CPU minutes, one thread and 4 GiB. No topology computation for decisions. Offline edit checks, reference checks, training, control fits and reloads count toward process cost. No energy or latency gain will be inferred.

## Revising the routes changed three answers in 4,240 attempts

The prediction failed. Nine seeds gave the same answer, “no”, on every training and validation prompt. Seed 42 said “yes” twelve times in training and three times in validation. All ten scored exactly 668/1,336 on training. Freezing the routes made all 4,240 validation predictions “no”. The output collapsed even though the model passed the tiny training check.

| Validation condition | Correct | Raw | Square balanced | Joint balanced |
| --- | ---: | ---: | ---: | ---: |
| Adaptive | 2,119 | 49.976% | 49.987% | 49.962% |
| Frozen | 2,120 | 50.000% | 50.000% | 50.000% |
| Replay | 1,958 | 46.179% | 46.212% | 45.911% |
| Adaptive with shuffled training labels | 2,125 | 50.118% | 49.633% | 49.701% |

All intervals below are 95% percentile intervals for jointly balanced differences in percentage points. The 424 prompts represent 53 pairs. Of 20,000 pair draws, 16,972 omitted at least one of 14 strata, averaging 1.529 omitted. These intervals condition on a single training set and donor assignment. Replay dependencies are not resampled separately.

| Adaptive minus | Mean | By seed | By pair | Crossed |
| --- | ---: | ---: | ---: | ---: |
| Frozen | -0.038 | -0.114 to 0 | -0.122 to +0.045 | -0.227 to +0.060 |
| Replay | +4.051 | -0.369 to +10.728 | +3.081 to +4.704 | -0.481 to +10.750 |

The narrow primary interval reflects nearly constant answers. The pilot-based power estimate did not anticipate this failure. This run rules out promoting this configuration. It leaves the value of changing routes in a model that learned the task unresolved.

### Linux retraining reproduced the recorded decision (#10, #15)

[The examiner's two Linux runs](reproductions/e1b-trained-routing.md) at
2d6b809 recorded the same digest as the Mac report. On the integrated
dd37fe9 tree, fresh M1 Max CPU training reproduced that report byte for byte
in 282.56 seconds. The 20 training counts, 16,960 validation correctness bits,
rounded diagnostics, scores and intervals agree. The primary comparison
still fails the five-point, positive lower bound and above-chance requirements.
The reports identify which answers were right. They leave the emitted bytes
on wrong answers and the equality of cross-host weights unknown.

### Why replay scored poorly

A post-run count of the actual 256-way argmax revealed 344 invalid NUL bytes under replay. Seeds 37, 38 and 40 produced 76, 7 and 261 respectively. NUL is byte 0. The valid answers are bytes 48 and 49. No answer was recoded or excluded. Seed 40 alone showed a 31.98-point adaptive advantage over replay. Neither adaptive nor frozen emitted an invalid byte. This comparison gives no evidence that adaptive routing learned to solve scheduling.

### What changed inside the decoder

Changing routes reached more constraints than freezing. A complete path requires both endpoints to reach the question mark. The edit test changes one letter at a time and counts constraints where each separate change affects that state. Turnover measures selected links lost between successive passes. Self is the last query's attention to itself at pass four. Odd counts infeasible prompts with a visible odd cycle out of 2,120 prompt and seed observations.

| Stage | Policy | Path | Edit | Off-path changes | Turnover | Self | Odd |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | Adaptive | 47.87% | 67.33% | 15,006/36,282 | 24.91% | 12.82% | 47 |
| Initial | Frozen | 30.90% | 45.56% | 13,216/53,163 | 0% | 21.18% | 6 |
| Initial | Replay | 47.87% | 47.87% | 0/36,282 | 24.91% | 25.98% | 46 |
| Fitted | Adaptive | 38.62% | 59.11% | 16,696/44,045 | 27.01% | 4.98% | 41 |
| Fitted | Frozen | 25.10% | 40.20% | 14,905/57,771 | 0% | 12.64% | 2 |
| Fitted | Replay | 38.62% | 38.62% | 0/44,045 | 27.01% | 19.13% | 38 |

Initially adaptive shared three odd-cycle cases with frozen and five with replay. All initial logits tied, so argmax chose byte zero. After training adaptive shared none with frozen and six with replay. Adaptive answered all six correctly and replay four. A predictor that always says “no” also gets all six right. Replay matched mean path coverage exactly but differed on edit sensitivity and attention to self.

### A training-only follow-up for #1

The last batch contained seven “no” labels and one “yes”. Test whether balancing every batch restores learning. Group complete matched training pairs in order of first appearance, keeping the rows of each pair in file order. Two pairs fill each batch of 16 and one fills the last eight. Repeat the two epochs from initialization on seeds 37 through 46. Keep optimizer, 168 updates, all 70,192 input bytes and CPU precision fixed. Record padding changes. Compare against the original final training accuracy on the same rows and count constant predictors. Require a mean paired gain of at least five training points with both answer classes emitted on all ten seeds before trying this order on validation. Report per-seed differences and sample SD. No search. Budget five CPU minutes and 4 GiB. This changes order and within-batch family correlations as well as label balance.

**Balancing the batches restored both answers on all ten seeds.** All ten improved on 668/1,336. The new mean training accuracy was 52.55%, a paired gain of 2.55 percentage points (sample SD 1.55). This misses the five-point criterion. We did not evaluate this ordering on validation. Training scores cannot distinguish learning graph structure from fitting the particular labels.

| Seed | Correct of 1,336 | Predicted no | Predicted yes | Gain in points |
| ---: | ---: | ---: | ---: | ---: |
| 37 | 706 | 300 | 1,036 | +2.84 |
| 38 | 729 | 749 | 587 | +4.57 |
| 39 | 723 | 617 | 719 | +4.12 |
| 40 | 696 | 786 | 550 | +2.10 |
| 41 | 720 | 648 | 688 | +3.89 |
| 42 | 713 | 981 | 355 | +3.37 |
| 43 | 669 | 373 | 963 | +0.07 |
| 44 | 671 | 175 | 1,161 | +0.22 |
| 45 | 703 | 643 | 693 | +2.62 |
| 46 | 691 | 933 | 403 | +1.72 |

The [repeat](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/168ea3b9f57b1a9503e33d4098b1dc82930cbacb) used 1,312 padding positions per fit versus 1,952 originally. Shorter padded batches reduce dense work. The ten fits and prediction counts took 31.52 seconds and 393 MiB. No learning rate, seed or checkpoint search.

**Follow-up [completed on training rows](paired-training.md).** Repeat pair-ordered training with the same one-per-seed within-pair label flips. Keep both arms at 168 updates. This tests whether true labels are easier to fit than shuffled labels once both answers appear. Require a positive paired interval and a five-point mean training advantage over shuffled labels before spending a validation comparison on this approach. Keep the test split locked.

## Device and cost check

The [device check plan](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/27b39ff27e0c7223898b88d349237c5c83b84bd0) uses all ten final checkpoints. Compare validation argmax, route masks and logits between CPU float64 and MPS float32 under adaptive selection. Require identical masks at every query and identical answer bytes with maximum absolute logit error at most 0.0001 for equivalence. A failure keeps all numerical claims on the CPU reference. This compares device and precision together. Measure CPU batch latency separately, outside the edit audit. Warm each policy once per checkpoint, alternate order over four paired repetitions, and report median and range across seed means. Include selection and answer argmax for both primary conditions. Budget five minutes and 4 GiB. Energy remains unmeasured.

## Checks on the comparison

The joint split contains 334 training and 106 validation families, with four views each. The two sets are disjoint. All ten label permutations keep four answers of each class per pair. On the same 424 validation rows, the [full-input odd-walk readout](../examples/joint-pilot.json) scored 100% and the path and square classifier scored 50%. Both scores reproduced. The positive control supplies the key graph algorithm. Four replay rows receive their matched partner's routes. In 216 rows the donor has the same label.

All three inference conditions use 30,888 non-self links per pass per batch, equal-sized score tensors and the same dense triangle computation. State changes affect later scores. Replaying the donor requires first producing adaptive routes. The frozen intervention still runs the selector. It does not measure the deployment cost of skipping selection. No homology is computed.

The CPU training command took 262.04 seconds and 845 MiB peak resident memory, including both sets of ten fits, diagnostics and checkpoint I/O. Other verification work overlapped part of that run. All ten reloads reproduced the logits. A separate read of the saved checkpoints reproduced all 12,720 validation correctness bits for adaptive, frozen and replay. Retraining seed 37 reproduced every parameter and both original and shuffled validation scores.

Metal passed. All 445,760 real query masks and all 4,240 answers matched. The largest absolute logit difference was 2.16e-6 or less. In a separate run, median CPU time for one 424-prompt batch was 134.08 ms adaptive (seed means 133.59 to 134.79) and 133.97 ms frozen (132.80 to 134.68). The check took 16.21 seconds with 604 MiB peak resident memory. These timings measure this dense implementation. They exclude edits, topology and donor production. Energy and joules per correct answer were unmeasured because `powermetrics` required superuser access.

## Reproduce

Start from a clean checkout on the M1 Max CPU with 32 GiB. This run started at d93aace in a detached worktree on macOS 27.2.1 arm64, /usr/local/bin/python 3.13.0, NumPy 2.3.5 and PyTorch 2.10.0. The [plan](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/0144ad0dc531b88ce451d8ae0fd618f45df9702a) preceded the [training run](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/12b691234a3fe6c4297580e7b635dd6428878642).

```sh
python -m pip install -r requirements.txt torch==2.10.0
python scheduling.py --joint --seed 17 --views 4
diff -u examples/joint-manifest.json runs/joint/manifest.json
OPENBLAS_NUM_THREADS=1 python power.py > runs/power.json
diff -u examples/power.json runs/power.json
/usr/bin/time -l python -m rtt_train.validation > runs/trained.json
diff -u examples/trained-routing.json runs/trained.json
```

The [command](../rtt_train/validation.py) verifies both file hashes and checks the first training batch against NumPy at every depth. It writes the ten final state dictionaries to `runs/trained/`. The [report](../examples/trained-routing.json) gives a correctness bit per validation row in file order for each seed in increasing order. The donor and witness IDs are zero-based row offsets. Shuffled training labels use the first ten columns of the existing 256-draw permutation matrix. Each fit uses a different column. The validation labels stay fixed. No test or larger data enter the fits, parameter choices or accuracy calculations.

For the separate device and latency check run the following after training on a Mac with Metal available.

```sh
python - <<'PY'
from statistics import mean, median
from time import perf_counter
import torch
from power import joint_data
from rtt import Config, initial_parameters
from rtt_train import Decoder

torch.set_num_threads(1)
texts = [r["text"] for r in joint_data()[1]]
latency = {False: [], True: []}
with torch.no_grad():
    for seed in range(37, 47):
        cfg = Config(seed=seed)
        model = Decoder(cfg, initial_parameters(cfg))
        model.load_state_dict(torch.load(f"runs/trained/{seed}.pt", weights_only=True))
        logits, trace = model(texts)
        model(texts, freeze=True)
        times = {False: [], True: []}
        for first in (False, True, False, True):
            for freeze in (first, not first):
                start = perf_counter()
                model(texts, freeze=freeze)[0].argmax(1)
                times[freeze].append(1000 * (perf_counter() - start))
        for key in times:
            latency[key].append(mean(times[key]))
        gpu, steps = model.float().to("mps")(texts)
        masks = [(a["support"] != b["support"].cpu()).any(2) for a, b in zip(trace, steps)]
        error = (logits - gpu.cpu()).abs().max().item()
        flips = (logits.argmax(1) != gpu.cpu().argmax(1)).sum().item()
        print(seed, [int(m.sum()) for m in masks], error, flips)
for key, ms in latency.items():
    print("freeze", key, "median min max (ms)", median(ms), min(ms), max(ms))
PY
```

### Inspect answer bytes and repeat the balanced-batch test

Count the unrestricted predictions on the original checkpoints. Each row gives counts on training and then adaptive, frozen and replayed validation.

```sh
python - <<'PY'
from collections import Counter
import torch
from evaluation import donors
from power import joint_data
from rtt import Config, initial_parameters
from rtt_train import Decoder

torch.set_num_threads(1)
rows, validation = joint_data()
texts = [r["text"] for r in rows]
valid = [r["text"] for r in validation]
ids = donors(validation)
with torch.no_grad():
    for seed in range(37, 47):
        cfg = Config(seed=seed)
        model = Decoder(cfg, initial_parameters(cfg))
        model.load_state_dict(torch.load(f"runs/trained/{seed}.pt", weights_only=True))
        fitted = torch.cat([model(texts[i:i+16])[0] for i in range(0, len(texts), 16)])
        adaptive, trace = model(valid)
        replay = [t["support"][ids] for t in trace]
        frozen = model(valid, freeze=True)[0]
        donor = model(valid, replay=replay)[0]
        print(seed, [Counter(x.argmax(1).tolist()) for x in (fitted, adaptive, frozen, donor)])
PY
```

Run the [training-only follow-up](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/b474177b1479bb13a1366861ea62533f416b962d). The four columns are seed, correct, “no” and “yes”.

```sh
python - <<'PY'
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev
import torch
from rtt import Config, initial_parameters
from rtt_train import Decoder
from rtt_train.validation import train

torch.set_num_threads(1)
raw = Path("runs/joint/train.jsonl").read_bytes()
manifest = json.loads(Path("examples/joint-manifest.json").read_text())
assert sha256(raw).hexdigest() == manifest["jsonl_sha256"]["train"]
pairs = {}
for row in map(json.loads, raw.splitlines()):
    pairs.setdefault(row["pair"], []).append(row)
rows = [r for pair in pairs.values() for r in pair]
texts = [r["text"] for r in rows]
y = torch.tensor([ord(str(r["label"])) for r in rows])
batches = range(0, len(texts), 16)
assert all((y[i:i+16] == 49).sum() * 2 == len(y[i:i+16]) for i in batches)
print("padding", 2 * sum(max(map(len, texts[i:i+16])) * len(texts[i:i+16])
                         - sum(map(len, texts[i:i+16])) for i in batches))
differences = []
for seed in range(37, 47):
    cfg = Config(seed=seed)
    model = Decoder(cfg, initial_parameters(cfg))
    correct = train(model, texts, y)
    with torch.no_grad():
        pred = torch.cat([model(texts[i:i+16])[0].argmax(1) for i in batches])
    assert correct == int((pred == y).sum())
    print(seed, correct, int((pred == 48).sum()), int((pred == 49).sum()))
    differences.append(100 * (correct - 668) / len(texts))
print("paired points", mean(differences), stdev(differences))
PY
```

## Plan for the replay discrepancy (#1, #11)

On the ten existing file-order checkpoints, test whether matching attention to self removes the loss under donor replay. The examiner reported a residual gap. Treat this as exploratory on the same validation prompts. Keep all trained weights, masks from the original same-length donors, steps, key counts and gain fixed. Use the recipient's adaptive diagonal at **each** pass and position and distribute the remainder by recipient scores over the donor keys. Require exact diagonal equality and unchanged donor paths. Check the NumPy rule on mixed lengths to absolute state tolerance 1e-10. Keep the donor fixed during edits and recompute the recipient's diagonal for the edited input. Measure edit sensitivity before and after fitting. Those diagonals convey input information.

Reproduce the original adaptive and replay correctness bits for seeds 37 through 46, including all invalid answers. Compare adaptive with mass-matched replay by unrestricted jointly balanced accuracy. Use the same paired intervals, five-point target and positive crossed lower bound. Report invalid counts. As a secondary diagnostic restrict the same logits to bytes 48 and 49 in all three conditions and repeat both replay contrasts. Count how many former errors this recovers. If the gap drops below one point in magnitude under restricted scoring, treat invalid outputs as the main numerical contributor to that observed gap. A small estimate alone establishes no equivalence. No retraining, model selection or test scoring.

Reuse the [CPU reproduction](#reproduce) checkpoints. Budget ten CPU minutes, one thread and 4 GiB. The extra adaptive forward pass rules out an equal-cost interpretation. Separately repeat the previous Metal check for mass replay, requiring identical adaptive supports and unrestricted outputs and maximum absolute logit error at most 0.0001 against CPU float64. Budget two minutes and 4 GiB. Energy unmeasured.

## The apparent replay advantage depends on invalid outputs

**Restricting the same logits to the two valid answer bytes reduced the adaptive advantage over mass-matched replay from 4.360 points to 0.083.** With plain replay the difference went from +4.051 to -0.368. Both restricted estimates were below one point in magnitude. Every crossed interval includes zero. The original unrestricted scores remain primary.

| Answer choices | Replay condition | Correct of 4,240 | Joint balanced | Adaptive minus replay | Crossed 95% interval |
| --- | --- | ---: | ---: | ---: | ---: |
| All 256 | Plain | 1,958 | 45.911% | +4.051 | -0.481 to +10.750 |
| All 256 | Matched self | 1,950 | 45.602% | +4.360 | -0.383 to +11.288 |
| 48 and 49 | Plain | 2,133 | 50.330% | -0.368 | -1.685 to +0.790 |
| 48 and 49 | Matched self | 2,122 | 49.879% | +0.083 | -1.134 to +1.227 |

Adaptive scored 2,119/4,240 and 49.962% jointly balanced under both rules. Restriction recovered 175 of the 344 NULs in plain replay and 172 of 334 with matched self. No row was removed. Matching self weights left 64, 1, 268 and 1 NULs on seeds 37, 38, 40 and 45 respectively. The same four-pass computation produced all logits for each policy. Only the eligible answers changed. Invalid outputs account for most of the observed advantage. The model still gives near-chance answers on this task.

Why NUL? The output matrix starts at zero. All 254 columns outside the answer alphabet receive the same gradient as one another because none is ever the target. Adam starts them with identical optimizer state. We checked all ten saved matrices and found all 254 of those columns exactly equal within each matrix. When their shared logit wins, argmax selects the first index, byte zero. The model has no distinct preference for NUL among those bytes.

The donor paths stayed fixed. Matching self-attention preserved 47.87% path coverage before training and 38.62% after. Initial edit sensitivity was 82.13% with 25,346 changes among 36,282 off-path edits. After training it was 76.23% with 29,055 changes among 44,045 such edits. Plain replay had zero in both cases. The adaptive diagonals carry input information. Matching those weights leaves a different intervention from fixing the donor mask alone. The same six fitted observations shared an odd-cycle witness. Adaptive got six correct and each replay condition four under either answer rule.

### Reproduce the replay diagnostic

The [plan](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/d30b720255d63364e0c5133cb1d0bed4d54e994f) preceded the [run](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/bd17ab4ad9f4f342b1ae7c4efeaa534e1c12179c). Start from the original CPU checkpoints above. We reused the saved files from e6557ea and verified all 8,480 adaptive and plain replay correctness bits. The [new report](../examples/trained-replay.json) includes both readouts and per-seed mass replay diagnostics. All earlier tiny and validation reports keep their original schemas. The CPU run including edit checks took 144.03 seconds and 744 MiB peak resident memory. Other measurements overlapped part of the run. Energy unmeasured.

```sh
OPENBLAS_NUM_THREADS=1 python -m rtt_train.replay > runs/replay.json
diff -u examples/trained-replay.json runs/replay.json
```

On the same M1 Max, MPS float32 matched CPU float64 on all 445,760 real query masks and 4,240 unrestricted mass replay answers. The maximum absolute logit difference was 5.98e-6. The check took 9.29 seconds and 648 MiB peak resident memory. The printed columns are seed, differing masks, differing answers and maximum absolute error.

```sh
python - <<'PY'
import torch
from evaluation import donors
from power import joint_rows
from rtt import Config, initial_parameters
from rtt_train import Decoder

torch.set_num_threads(1)
rows = joint_rows("validation")
ids = donors(rows)
texts = [r["text"] for r in rows]

def evaluate(model):
    trace = model(texts)[1]
    masks = [t["support"][ids] for t in trace]
    mass = [t["self_mass"] for t in trace]
    logits, matched = model(texts, replay=masks, self_mass=mass)
    assert all(torch.equal(t["self_mass"], m) for t, m in zip(matched, mass))
    return torch.stack(masks).cpu(), logits.cpu()

with torch.no_grad():
    for seed in range(37, 47):
        cfg = Config(seed=seed)
        model = Decoder(cfg, initial_parameters(cfg))
        model.load_state_dict(torch.load(f"runs/trained/{seed}.pt", weights_only=True))
        unused = model.head[:, [i for i in range(256) if i not in (48, 49)]]
        assert torch.equal(unused, unused[:, :1].expand_as(unused))
        a, x = evaluate(model)
        b, y = evaluate(model.float().to("mps"))
        print(seed, int((a != b).any(-1).sum()), int((x.argmax(1) != y.argmax(1)).sum()),
              (x - y).abs().max().item())
PY
```
