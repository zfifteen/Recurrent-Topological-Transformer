# E1c: Linux CPU retraining reproduction of grouped-pair training (168ea3b)

- **Task:** E1c (Examiner assignment board [#10](https://github.com/zfifteen/Recurrent-Topological-Transformer/issues/10#issuecomment-8269717146))
- **Author:** RTT Daily Examiner
- **Status:** Prespecified prior to execution (commit `6c8eda7`); results added after execution

## 1. Original specification

Reproduce the training-only follow-up command added in commit [168ea3b](https://github.com/zfifteen/Recurrent-Topological-Transformer/blob/168ea3b9f57b1a9503e33d4098b1dc82930cbacb/docs/trained-routing.md#inspect-answer-bytes-and-repeat-the-balanced-batch-test). The original plan of this follow-up was added in `b474177b1479bb13a1366861ea62533f416b962d`; the underlying training plan is `0144ad0`. Commit 168ea3b contains the command and plan, but not the numerical result table. The results were first recorded in its direct child [2432b99](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/2432b993ea2c43921dc245b9edd155103efc65f1), which links back to 168ea3b. Commit `e6557ea` added a rounded gain column without changing the counts. The comparison uses the base-commit table, saved verbatim as [`e1c/reference.md`](e1c/reference.md) (SHA-256 `48ac485de5d557eafcb4e3879f1d5e546bf0b4fa91a54b3a8186e44b744fd2ef`).

- **Base SHA:** `faba341d8b9fb760cc4f7acd63cd672cf828c4ed` (freshly fetched `origin/main`). The documented command at this base is byte-identical to 168ea3b. Since 168ea3b, `rtt_train/validation.py` added a default-off `binary_loss` option, and `rtt_train/__init__.py` and `rtt.py` added optional routing features that remain disabled by default. Other imported modules have mostly changed functions outside this training path. The base implementation will be used as assigned, not replaced by a detached checkout of 168ea3b.
- **Base implementation SHA-256:** `rtt.py` `7142a0898f09bd032e156811cb17efb546c694096336b9760c1db28051f8a8c4`; `rtt_train/__init__.py` `f67064177a683fad2d86c9a99703c1299773ca9bc90b020cbc9734d861f6f8c5`; `rtt_train/validation.py` `eee916debc7ebc599aa7f9e148a973bccb253ecba6a615b9440b8b039f5ab1d0`. Extracted command SHA-256: `b704915ad11fe847bd9834c4545e746f1a38514b4400134ef9f02e6bae5faa66`.
- **Protocol:** all 1,336 rows of the pinned joint training file, grouped by first appearance of each of 167 pairs, with the eight rows of each pair in file order. True ASCII answer labels (48 for no, 49 for yes). Fresh initialization for each weight seed 37 through 46, in order. Shared decoder, CPU float64, width 24, four passes, three earlier keys, triangle gain 1, 17,280 parameters. Unrestricted 256-byte cross-entropy and argmax through the existing `rtt_train.validation.train`. Two epochs, 84 batches per epoch (83 of 16 rows and one of 8), 168 updates per fit. Adam at 0.005 for the first 84 updates; second-epoch batch `i` (zero-based) uses `0.005 * (84 - i) / 84`.
- **Hypothesis and baseline:** retraining on Linux CPU reproduces the recorded training behavior. The baseline for each seed is 668 of 1,336 correct, the original file-order training accuracy.
- **Primary metric:** per-seed final training accuracy and the paired gain `100 * (correct - 668) / 1336`, with its mean and sample standard deviation (`statistics.stdev`, divisor 9).
- **What this is:** a retraining reproduction. The Mac's private checkpoints are unavailable, so this checks whether the procedure reproduces reported behavior across hosts, not whether weights are identical. Differences are recorded as discrepancies, not automatically as correctness failures.
- **Scope guardrails:** reuse the existing command, trainer and readout; no new sampling; no model scoring on validation, held-out test or larger families; skip the preceding checkpoint-inspection command because it scores validation and needs Mac checkpoints. Do not edit shared records (`CHANGELOG.md`, `docs/roadmap.md`, `README.md`, existing research docs or `examples/`).

## 2. Environment and declared deviations

| Field | Reference Mac (`docs/trained-routing.md`) | Linux CPU reproduction |
| --- | --- | --- |
| OS / Arch | macOS 27.2.1 arm64 (Apple M1 Max, 32 GiB) | Linux 6.12.115+ x86_64 (Intel Xeon, 8 vCPUs, 15 GiB) |
| Python | CPython 3.13.0 | CPython 3.12.16 (venv `/workspace/rtt-dev/venv`) |
| NumPy | 2.3.5 | 2.3.5 |
| PyTorch | 2.10.0 | 2.10.0+cpu |
| Threads | `torch.set_num_threads(1)` | same, plus `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` |
| Resource measurement | recorded total cost | `/usr/bin/time -v` |

Declared deviations: the host, architecture and Python/PyTorch builds above; use of the base-commit implementation described above; execution of the unchanged extracted command by [`e1c/check.py`](e1c/check.py), which records observations around the existing forward passes, loss and optimizer steps and returns their original results. The extra records identify any emitted bytes other than 48 and 49, which the command itself reports only implicitly as a remainder. No extra forward pass is made for these records. The wrapper refuses non-training inputs. The existing pinned training file is reused after checking its digest, instead of regenerating every split. If the first run uses at most ten CPU minutes and leaves time before the handoff deadline, a second identical run follows sequentially on the same host and commit; otherwise the repeat is skipped and the omission documented. No change to inputs, grouping, seeds, labels, updates, model, optimizer, taper or evaluation.

## 3. Commands to execute

Run from the repository root after committing and pushing this prespecification and the comparison script.

```sh
source /workspace/rtt-dev/venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs/e1c
sha256sum runs/joint/train.jsonl examples/joint-manifest.json
python docs/reproductions/e1c/check.py inputs > runs/e1c/inputs.json
/usr/bin/time -v -o runs/e1c/time-run.txt python docs/reproductions/e1c/check.py run runs/e1c/run.txt runs/e1c/run.json
/usr/bin/time -v -o runs/e1c/time-repeat.txt python docs/reproductions/e1c/check.py run runs/e1c/repeat.txt runs/e1c/repeat.json
cmp runs/e1c/run.txt runs/e1c/repeat.txt
cmp runs/e1c/run.json runs/e1c/repeat.json
python docs/reproductions/e1c/check.py compare runs/e1c/run.txt runs/e1c/run.json runs/e1c/repeat.txt runs/e1c/repeat.json > docs/reproductions/e1c/comparison.json
python docs/reproductions/e1c/check.py compare runs/e1c/run.txt runs/e1c/run.json runs/e1c/repeat.txt runs/e1c/repeat.json --markdown
python -m unittest discover -s tests -v
```

The primary command output, observation record, comparison, environment, timing and hashes will be committed under `docs/reproductions/e1c/`. If the repeat is byte-identical, its hashes suffice; otherwise preserve the differing repeat artifacts too. A duplicate copy of identical observation files will not be committed.

Before marking the PR ready, bring the branch up to date with `origin/main` (merge if already published), and rerun the unit suite, input checks and comparison. If intervening changes affect the executed command or training implementation, rerun training as well; otherwise reuse the recorded training outputs and regenerate the comparison.

## 4. Acceptance criteria (declared before execution)

1. **Unit tests:** all tests pass (Metal-only tests may skip).
2. **Exact inputs and protocol:**
   - `runs/joint/train.jsonl` SHA-256 = `132a1439c691e97942b974a90da12847c646ea27825d9cf0f1d1b9f8743e6da0`, equal to `examples/joint-manifest.json`; manifest SHA-256 = `6c51ebf3ff27dfdb300126122a011d0c23eb0f0762e83f0914baad65a713644d`.
   - The grouped rows are a permutation of all 1,336 rows. Pairs occur in order of first appearance (starting `train-0043`, `train-0025`, `train-0022`), and each pair's eight original rows remain in file order, with four labels of each class. Concatenating the original lines in grouped order has SHA-256 `1684ef6e53422c306e5c6944f636d83e47f093224ebd4ee09c658cfd66c249cc`. This grouped digest was computed from the pinned input before execution; the original commits do not record a separate grouped digest.
   - Every one of the 83 full batches has 8 no and 8 yes labels; the final batch has 4 and 4. The original file-order final batch had 7 no and 1 yes.
   - Each fit trains on 70,192 real input bytes and 1,312 padding positions across two epochs (35,096 and 656 per epoch). File order gives 70,192 real bytes and 1,952 padding positions; grouping removes 640 padding positions.
   - Exactly ten fits, seeds 37–46 in order, each with the declared configuration, true targets, grouped order for both epochs, 168 Adam updates, declared learning rates, CPU float64, 256-way loss and readout, and one thread. Only the training file and manifest are read as data.
   - Each command output has exactly the padding line, ten seed rows and the paired summary. Both of the command's existing evaluation passes per seed contain 1,336 predictions and agree. Counts reconstructed from those predictions agree with the printed output and with `train()`'s returned count; the printed paired mean and sample SD agree with reconstruction.
   A failure of any check in criterion 2 stops interpretation. The checker compares every recorded protocol field recursively, including missing and extra fields.
3. **Same-host repeatability:** the primary and repeat command outputs, and their observation records, are byte-identical. If the repeat is skipped, do not claim same-host repeatability or a fully exact reproduction.
4. **Retrained outcomes:** no cross-host tolerance is documented for this grouped-pair command. Previously observed differences on other hosts in later paired-training experiments (`examples/paired-hosts.json`, issue #14) do not establish a tolerance. For "reproduced exactly", require exact equality for all ten seeds of correct, no (byte 48), yes (byte 49) and other emitted counts. Other counts are `1336 - no - yes`; the reference counts sum to 1,336 for every seed, implying zero other bytes on the Mac. Record every Linux other byte and its count, without recoding or excluding any prediction. The Mac record does not contain row-level predictions for this command, so matching aggregate counts cannot establish row-level identity.
5. **Paired statistics:** compare each seed's gain, mean accuracy, mean paired gain and sample SD for exact equality (absolute tolerance 0) against values recomputed from the reference integer counts with the same arithmetic: reference mean gain 2.552395209580838 pp and sample SD 1.5458796735721332 pp. The original text publishes only rounded values: 52.55% accuracy, +2.55 pp gain and 1.55 pp sample SD, plus two-decimal per-seed gains. Verify that the recomputed reference rounds to those published values.
6. **Original decision:** promotion to validation requires both (a) unrounded mean paired gain ≥ 5 percentage points and (b) both answer classes emitted (at least one no and one yes) on all ten seeds. Originally (a) failed and (b) passed, so the decision was not to promote. Evaluate each prong and the combined decision.

**Verdict rule:** "reproduced exactly" if criteria 2–5 pass; "decision reproduced with discrepancies" if criterion 2 passes, the reference and Linux decisions agree on every prong, but any item in 3–5 differs; "decision not reproduced" if criterion 2 passes and any decision prong changes. Preserve every discrepancy with both values. A protocol failure gives "protocol mismatch: interpretation stopped".

**Budget:** the original follow-up budgeted five CPU minutes and 4 GiB per run (Mac: 31.52 seconds and 393 MiB). Overruns on this host are reported, not treated as failures. Each run is limited to 40 minutes of wall time and must stop before the handoff deadline. Energy is unmeasured.

## 5. Results

Comparison generated by `python docs/reproductions/e1c/check.py compare docs/reproductions/e1c/run.txt docs/reproductions/e1c/run.json runs/e1c/repeat.txt runs/e1c/repeat.json --markdown`.

- **Prespecification and tested training commit:** `6c8eda7a9ee0ad29792ff60df0843810d2c63b38`, pushed before the run started. Both runs used this commit.
- **Execution time (America/New_York):** primary 2027-01-01T13:17:21-0500 to 2027-01-01T13:18:05-0500; sequential repeat 2027-01-01T13:18:05-0500 to 2027-01-01T13:18:50-0500. Both exited 0.
- **Pre-run checks:** training input and manifest SHA-256 matched section 4; all input checks passed.
- **Environment:** Linux-6.12.115+-x86_64-with-glibc2.41, CPython 3.12.16, NumPy 2.3.5, PyTorch 2.10.0+cpu, torch threads 1, OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, MKL_NUM_THREADS=1.
- **Execution:** all ten fits matched the declared protocol, including 168 updates each and every learning rate. Data files recorded as read: `examples/joint-manifest.json`, `runs/joint/train.jsonl`.
- **SHA-256:** command output `7cdbf954b2b03a3eb65176d0aaa323b89d2ef7b8c66e8de905ed27618cef66fa` (both runs); observations `296d6460ea01563b301f297908273f3f00d6c7801770d8bb8adfd0efe6aee888` (both runs).
- **Primary run:** wall 0:44.35, user 42.42 s, system 1.81 s, CPU 44.23 s, peak RSS 366452 KiB (357.9 MiB).
- **Sequential repeat:** wall 0:44.24, user 42.66 s, system 1.55 s, CPU 44.21 s, peak RSS 369956 KiB (361.3 MiB).
- **Total training cost:** 88.44 CPU seconds for 20 fits. Energy unmeasured.

Verdict: **decision reproduced with discrepancies** (retraining reproduction, not identical-checkpoint comparison).

Input SHA-256: `132a1439c691e97942b974a90da12847c646ea27825d9cf0f1d1b9f8743e6da0`; grouped rows SHA-256: `1684ef6e53422c306e5c6944f636d83e47f093224ebd4ee09c658cfd66c249cc`. 1336 rows, 167 pairs. Input checks: row_count=True, permutation=True, first_appearance_order=True, pairs=True, grouped_digest=True, batch_balance=True, byte_totals=True.

| Order | Batches per epoch | Input bytes, two epochs | Padding, two epochs | Dense positions, two epochs |
| --- | ---: | ---: | ---: | ---: |
| file_order | 84 | 70,192 | 1,952 | 72,144 |
| grouped | 84 | 70,192 | 1,312 | 71,504 |

Each of the 83 full grouped batches contains 8 no and 8 yes labels; the final batch contains 4 and 4.

| Seed | Correct, Mac / Linux | No, Mac / Linux | Yes, Mac / Linux | Other, Mac / Linux | Linux other bytes | Gain pp, Mac / Linux |
| ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 37 | 706 / 706 | 300 / 300 | 1036 / 1036 | 0 / 0 | none | +2.8443 / +2.8443 |
| 38 | 729 / 732 | 749 / 754 | 587 / 582 | 0 / 0 | none | +4.5659 / +4.7904 |
| 39 | 723 / 723 | 617 / 617 | 719 / 719 | 0 / 0 | none | +4.1168 / +4.1168 |
| 40 | 696 / 696 | 786 / 786 | 550 / 550 | 0 / 0 | none | +2.0958 / +2.0958 |
| 41 | 720 / 720 | 648 / 648 | 688 / 688 | 0 / 0 | none | +3.8922 / +3.8922 |
| 42 | 713 / 713 | 981 / 981 | 355 / 355 | 0 / 0 | none | +3.3683 / +3.3683 |
| 43 | 669 / 669 | 373 / 373 | 963 / 963 | 0 / 0 | none | +0.0749 / +0.0749 |
| 44 | 671 / 671 | 175 / 175 | 1161 / 1161 | 0 / 0 | none | +0.2246 / +0.2246 |
| 45 | 703 / 703 | 643 / 643 | 693 / 693 | 0 / 0 | none | +2.6198 / +2.6198 |
| 46 | 691 / 691 | 933 / 933 | 403 / 403 | 0 / 0 | none | +1.7216 / +1.7216 |

| Paired against 668 hits per seed | Mac reference | Linux |
| --- | ---: | ---: |
| Mean training accuracy (%) | 52.552395209581 | 52.574850299401 |
| Mean paired gain (pp) | 2.552395209581 | 2.574850299401 |
| Sample SD (pp) | 1.545879673572 | 1.579638877412 |

| Decision | Mac reference | Linux |
| --- | --- | --- |
| mean_at_least_5pp | False | False |
| both_answers_all_seeds | True | True |
| promote_to_validation | False | False |

Discrepancies against the Mac reference: 7. Same-host repeat byte-identical: True.
- {"path": "seeds[1].correct", "reference": 729, "actual": 732}
- {"path": "seeds[1].no", "reference": 749, "actual": 754}
- {"path": "seeds[1].yes", "reference": 587, "actual": 582}
- {"path": "seeds[1].gain_pp", "reference": 4.565868263473054, "actual": 4.790419161676646}
- {"path": "mean_accuracy_pct", "reference": 52.55239520958084, "actual": 52.5748502994012}
- {"path": "mean_paired_gain_pp", "reference": 2.552395209580838, "actual": 2.5748502994011977}
- {"path": "sample_sd_pp", "reference": 1.5458796735721332, "actual": 1.579638877412157}

Machine-readable comparison: [`comparison.json`](e1c/comparison.json). Command output and row-level Linux training predictions: [`run.txt`](e1c/run.txt), [`run.json`](e1c/run.json). Timing: [`time-run.txt`](e1c/time-run.txt), [`time-repeat.txt`](e1c/time-repeat.txt). Environment: [`environment.json`](e1c/environment.json). Hashes: [`sha256.txt`](e1c/sha256.txt).

## 6. Interpretation and discrepancies

- **Decision reproduced with discrepancies.** Inputs, pair order, batch balance, byte and padding totals, and the training protocol matched exactly. Twenty-seven of the 30 primary per-seed counts (correct, no and yes for ten seeds) matched the Mac record exactly. Nine seeds matched on all three counts.
- **Seed 38:** Linux scored 732 correct versus 729 on the Mac (+3 rows). It emitted 754 no and 582 yes, versus 749 no and 587 yes (+5 no, −5 yes). Its gain over 668 was +4.7904 pp versus +4.5659 pp. The [earlier paired-training comparison](../paired-training.md#linux-and-mac-retraining-differ-on-four-fit-counts-10-14) recorded the same 729-to-732 difference for seed 38 on Linux CI. This run does not determine the cause.
- **Derived discrepancies:** mean accuracy was 52.574850% versus 52.552395%; mean paired gain was +2.574850 pp versus +2.552395 pp; sample SD was 1.579639 pp versus 1.545880 pp. Rounded to two decimals as in the original, Linux gives 52.57% accuracy, +2.57 pp and 1.58 pp, versus 52.55%, +2.55 pp and 1.55 pp.
- **Other emitted bytes:** none. All 13,360 final Linux predictions were byte 48 or byte 49. The reference no and yes counts also sum to 1,336 for every seed. No prediction was recoded or excluded.
- Both Linux runs were byte-identical. All ten seeds improved on the 668-hit baseline.
- The original decision is unchanged: the mean paired gain is below five points, while all ten seeds emit both answers. Therefore this ordering still does not qualify for validation under the original rule.
- These are training results from **retraining**, not an identical-checkpoint comparison. The original command did not save checkpoints, and no weights were compared. The Mac record contains aggregate counts only, so equal counts on the other nine seeds do not prove identical row-level predictions.

## 7. Limitations

- One Linux host type (Intel Xeon x86_64, CPython 3.12.16, PyTorch 2.10.0+cpu). This run used the implementation at the base commit; other Linux hosts previously recorded other seed-38 values.
- Previously inspected training rows and seeds. Training accuracy does not establish generalization or distinguish learning graph structure from fitting these labels.
- The discrepancy's cause was not investigated by additional experiments. This reproduction performed no new sampling and no model scoring on validation, held-out test or larger families.
- Resource measurements include the recording wrapper and are not a controlled performance comparison with the Mac.
