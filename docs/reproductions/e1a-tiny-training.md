# E1a: Linux CPU reproduction of tiny-training (5c6ae8b and e63e3ef)

- **Task:** E1a (Examiner assignment board [#10](https://github.com/zfifteen/Recurrent-Topological-Transformer/issues/10#issuecomment-8186354337))
- **Author:** RTT Daily Examiner
- **Status:** Prespecified prior to execution

## 1. Original specification

Reproduce the two tiny-training comparisons from commits `5c6ae8b` (batch 0, seeds 17–26, constant vs tapered Adam) and `e63e3ef` (disjoint repeat batch 1, seeds 27–36, constant vs tapered Adam) as documented in `docs/tiny-training.md`, using the existing combined command `python -m rtt_train` and the pinned seed-17 four-view joint training file verified against `examples/joint-manifest.json`.

- **Base SHA:** `f297538e09d2c99cd3876fed5afc7decd54422c3` (assignment was posted when `main` was `e6557ea6df3c3b091939cae562454c6f5ac5d684`; between `e6557ea` and `f297538`, `examples/tiny-training.json` and `examples/joint-manifest.json` are unchanged, and `rtt_train/__main__.py` only extracted `diagnostics()` from `audit()` with no change to `audit()`'s call path).
- **Reference artifacts:** `examples/joint-manifest.json`, `examples/tiny-training.json`.
- **Scope guardrails:** Reuse existing commands and row construction; no new sampling; no held-out test scoring; do not edit shared research record files.

## 2. Environment and declared deviations

| Field | Reference Mac (`docs/tiny-training.md`) | Linux CPU reproduction (this run) |
| --- | --- | --- |
| OS / Arch | macOS 27.2.1 arm64 (Apple M1 Max, 32 GiB) | Linux 6.12.115+ x86_64 (Intel Xeon, 8 vCPUs) |
| Python | CPython 3.13.0 | CPython 3.12.16 (`uv` venv at `/workspace/rtt-dev/venv`) |
| NumPy | 2.3.5 | 2.3.5 |
| PyTorch | 2.10.0 (macOS arm64) | `2.10.0+cpu` (`--index-url https://download.pytorch.org/whl/cpu`) |
| Thread settings | 1 CPU thread (`torch.set_num_threads(1)` in `rtt_train/__main__.py`) | `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` plus `torch.set_num_threads(1)` in `rtt_train/__main__.py` |
| Metal check | Separate float32 Metal check on MPS | Skipped on Linux CPU (no MPS device) |

Declared deviations: Linux x86_64 CPU instead of macOS arm64, CPython 3.12.16 instead of 3.13.0, PyTorch `2.10.0+cpu` wheel, and skipping the MPS-only Metal test. No changes to inputs, seeds, model, optimizer, or evaluation code.

## 3. Commands to execute

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scheduling.py --joint --seed 17 --views 4
diff -u examples/joint-manifest.json runs/joint/manifest.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m rtt_train > runs/tiny.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m rtt_train > runs/tiny-repeat.json
cmp runs/tiny.json runs/tiny-repeat.json
```

Wall-clock timing and peak RSS will be recorded with Python's `resource.getrusage` / `time.perf_counter` wrapper around `python -m rtt_train`.

## 4. Acceptance criteria (declared before execution)

No cross-platform floating-point tolerance is documented in `docs/tiny-training.md`. Per #10 and #11, criteria are declared prior to execution and are not inferred from previously reported discrepancies:

1. **Unit tests:** All non-Metal tests in `tests/` pass (0 failures; only `test_metal_reference` skipped).
2. **Exact discrete inputs and protocol settings:**
   - `runs/joint/manifest.json` matches `examples/joint-manifest.json` byte for byte (`diff -u` empty), including `jsonl_sha256.train`.
   - Exact agreement on `pairs`, `donors`, `rows`, `energy`, seed lists (`17..26` and `27..36`), and batch order in both batch 0 and `repeat`.
3. **Built-in exact invariants:**
   - `verify()` passes on all 640 pre-update prompt/depth/seed checks (identical support masks and max abs state error <= `1e-10` vs NumPy).
   - Checkpoint save/reload exact logit equality (`torch.equal`) passes on all 40 checkpoints.
   - Replay path and zero off-path edit invariants pass on all seeds.
4. **Same-host repeatability:** Two consecutive runs of `python -m rtt_train` on this Linux CPU host produce byte-identical JSON (`cmp` exit 0).
5. **Cross-platform discrete outcomes:**
   - Exact match on all four batch pass booleans: `passed == false`, `taper_passed == true`, `repeat.passed == true`, `repeat.taper_passed == true`.
   - Exact match on per-seed final answer counts and IDs (`after.*.correct`, `after.*.correct_ids`, `head_correct`, `taper.correct_ids`) across all 20 seeds.
   - Any difference in intermediate discrete fields (`before.*.correct`, `odd_ids`, `off_path_changes`, `late`, `head_late`, `taper.late`) is recorded as a discrepancy for inspection.
6. **Cross-platform floating-point diagnostics (prior non-circular bounds):**
   - **Pre-update (`before`) floats** (single forward pass before any optimizer step, rounded to 6 decimals): max absolute difference <= `1e-6` (at most 1 ULP at 6-decimal rounding).
   - **Post-update route/attention diagnostics** (`constraint_coverage`, `edit_rate`, `off_path_rate`, `turnover`, `self_final`, `self_except_first`, `replaced_since_init`): max absolute difference <= `1e-3` (0.1 percentage point).
   - **Post-update cross-entropy losses** (`full_loss`, `head_loss`, `taper.loss`): max absolute difference <= `1e-3` (0.001 nats).
   - **Full discrepancy preservation:** Every differing field (JSON path, Mac reference value, Linux CPU value, signed and absolute difference) is preserved and reported regardless of whether it falls within tolerance.

## 5. Results

- **Prespecification commit SHA:** `a831b9e06fe3f7842ddb06a89b2c26c96eb39f75`
- **Execution date:** 2026-12-29 (America/New_York)
- **Actual environment:** Linux `6.12.115+` x86_64 (Intel Xeon, 8 vCPUs), CPython `3.12.16`, NumPy `2.3.5`, PyTorch `2.10.0+cpu` (`cuda_available=False`), `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`, plus `torch.set_num_threads(1)` inside `rtt_train/__main__.py`.

### Summary of acceptance criteria

| # | Criterion | Observed | Verdict |
| --- | --- | --- | --- |
| 1 | Unit tests (all non-Metal tests pass) | 83 ran, 82 passed, 1 skipped (`test_metal_reference`), 0 failed (28.362 s) | **PASS** |
| 2 | Exact discrete inputs & protocol settings | `runs/joint/manifest.json` byte-identical to `examples/joint-manifest.json` (`train.jsonl` SHA-256 `132a1439c691e97942b974a90da12847c646ea27825d9cf0f1d1b9f8743e6da0`); `pairs`, `donors`, `rows`, `energy`, seeds `17..26` and `27..36`, and batch order all exact | **PASS** |
| 3 | Built-in exact invariants | Each batch passed 640 pre-update comparisons (16 prompts × 4 depths × 10 seeds), giving 1,280 in total. All 40 checkpoint reloads and all replay invariants passed. | **PASS** |
| 4 | Same-host repeatability | Run 1 (148.30 s, peak RSS 378,244 KiB) and Run 2 (147.34 s, peak RSS 374,392 KiB) byte-identical (`cmp` exit 0, SHA-256 `45fb51054248b8cbc530e5d19a4d6f8f64429b0f75563ba486fc790c3d1e0cd0`) | **PASS** |
| 5 | Cross-platform discrete outcomes | **All 1,913 non-float values matched.** The first batch failed the constant-rate target and passed the tapered target. The repeat passed both. | **PASS** |
| 6a | Pre-update (`before`) floats (`<= 1e-6`) | **0 differences** (`max_abs_diff = 0`) | **PASS** |
| 6b | Post-update route/attention floats (`<= 1e-3`) | **26 differences** (all in `self_final` / `self_except_first`), `max_abs_diff = 5e-6` | **PASS** |
| 6c | Post-update cross-entropy losses (`<= 1e-3`) | **2 differences** (`repeat` seed 34 `taper.loss` `+1.29e-4`; `batch0` seed 20 `full_loss` `-1e-6`), `max_abs_diff = 1.29e-4` | **PASS** |

### Artifact digests and timings

- `examples/tiny-training.json` (Mac reference): SHA-256 `4bab70caa5b8444482f4ee457fbe94348310d27ac78ce666506c24127535ae87`
- `runs/tiny.json` (Linux CPU run 1): SHA-256 `45fb51054248b8cbc530e5d19a4d6f8f64429b0f75563ba486fc790c3d1e0cd0`, wall time `148.30 s`, peak RSS `378,244 KiB` (~369.4 MiB)
- `runs/tiny-repeat.json` (Linux CPU run 2): SHA-256 `45fb51054248b8cbc530e5d19a4d6f8f64429b0f75563ba486fc790c3d1e0cd0`, wall time `147.34 s`, peak RSS `374,392 KiB` (~365.6 MiB)
- Local artifacts are kept under `runs/` (gitignored) in the examiner workspace; 40 checkpoints were written and verified under `runs/tiny/`.

### Preserved floating-point discrepancies (28 of 1,520 float values)

The totals count scalar values in the decoded JSON, including individual list entries. With Python’s default `json.loads`, both files contain 1,520 floats, 1,834 integers, 52 booleans, 21 nulls and 6 strings. The last four groups account for the 1,913 non-float values. The 640 comparisons specified in Section 4 cover one batch. The combined command runs the same check on both batches.

Sixteen of the twenty seeds (`17–19`, `21–24`, `26–33`, `35`) matched `examples/tiny-training.json` identically on every field. All 28 differences occurred on four seeds (`batch0` seeds `20` and `25`; `repeat` seeds `34` and `36`):

| Batch | Seed | Field | Category | Mac reference | Linux CPU | Signed diff | Abs diff |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| repeat | 34 | `taper.loss` | post_loss_float | 0.000895 | 0.001024 | +0.000129 | 0.000129 |
| repeat | 34 | `after.replay.self_final[3]` | post_route_float | 0.05648 | 0.056485 | +0.000005 | 0.000005 |
| repeat | 34 | `after.frozen.self_except_first[3]` | post_route_float | 0.161325 | 0.161328 | +0.000003 | 0.000003 |
| repeat | 34 | `after.replay.self_except_first[0]` | post_route_float | 0.258031 | 0.258028 | -0.000003 | 0.000003 |
| repeat | 34 | `after.adaptive.self_except_first[0]` | post_route_float | 0.13252 | 0.132518 | -0.000002 | 0.000002 |
| repeat | 34 | `after.adaptive.self_except_first[2]` | post_route_float | 0.121118 | 0.12112 | +0.000002 | 0.000002 |
| repeat | 34 | `after.adaptive.self_except_first[3]` | post_route_float | 0.134044 | 0.134046 | +0.000002 | 0.000002 |
| repeat | 34 | `after.frozen.self_except_first[0]` | post_route_float | 0.13252 | 0.132518 | -0.000002 | 0.000002 |
| repeat | 34 | `after.frozen.self_except_first[2]` | post_route_float | 0.154506 | 0.154508 | +0.000002 | 0.000002 |
| repeat | 34 | `after.replay.self_except_first[2]` | post_route_float | 0.277274 | 0.277276 | +0.000002 | 0.000002 |
| repeat | 34 | `after.replay.self_except_first[3]` | post_route_float | 0.279136 | 0.279138 | +0.000002 | 0.000002 |
| repeat | 34 | `after.adaptive.self_except_first[1]` | post_route_float | 0.116968 | 0.116969 | +0.000001 | 0.000001 |
| repeat | 34 | `after.replay.self_except_first[1]` | post_route_float | 0.250232 | 0.250231 | -0.000001 | 0.000001 |
| repeat | 34 | `after.replay.self_final[2]` | post_route_float | 0.012808 | 0.012809 | +0.000001 | 0.000001 |
| repeat | 36 | `after.adaptive.self_except_first[3]` | post_route_float | 0.108473 | 0.108472 | -0.000001 | 0.000001 |
| repeat | 36 | `after.replay.self_final[3]` | post_route_float | 0.172108 | 0.172109 | +0.000001 | 0.000001 |
| batch0 | 20 | `after.adaptive.self_except_first[0]` | post_route_float | 0.0874 | 0.087401 | +0.000001 | 0.000001 |
| batch0 | 20 | `after.adaptive.self_except_first[3]` | post_route_float | 0.195717 | 0.195718 | +0.000001 | 0.000001 |
| batch0 | 20 | `after.adaptive.self_final[3]` | post_route_float | 0.102543 | 0.102544 | +0.000001 | 0.000001 |
| batch0 | 20 | `after.frozen.self_except_first[0]` | post_route_float | 0.0874 | 0.087401 | +0.000001 | 0.000001 |
| batch0 | 20 | `after.frozen.self_except_first[3]` | post_route_float | 0.295401 | 0.295402 | +0.000001 | 0.000001 |
| batch0 | 20 | `after.frozen.self_final[3]` | post_route_float | 0.173859 | 0.17386 | +0.000001 | 0.000001 |
| batch0 | 20 | `after.replay.self_except_first[1]` | post_route_float | 0.29033 | 0.290331 | +0.000001 | 0.000001 |
| batch0 | 20 | `after.replay.self_final[1]` | post_route_float | 0.154126 | 0.154127 | +0.000001 | 0.000001 |
| batch0 | 20 | `full_loss` | post_loss_float | 0.431742 | 0.431741 | -0.000001 | 0.000001 |
| batch0 | 25 | `after.adaptive.self_except_first[1]` | post_route_float | 0.059165 | 0.059166 | +0.000001 | 0.000001 |
| batch0 | 25 | `after.frozen.self_except_first[1]` | post_route_float | 0.070718 | 0.070719 | +0.000001 | 0.000001 |
| batch0 | 25 | `after.frozen.self_except_first[2]` | post_route_float | 0.067962 | 0.067961 | -0.000001 | 0.000001 |

### Interpretation and independent review

- **E1a passed on Linux CPU.** All 20 seeds agreed with the Mac on recorded correct-answer counts, correct row IDs and batch decisions. The first constant-rate batch still missed the all-correct target on seeds 19 and 20. The tapered schedule reached 16/16 on every seed in both batches. This measures memorization on the training rows.
- **Numerical agreement.** The two Linux runs produced identical files. Against the Mac, all pre-update fields matched. After training, the largest absolute differences were `0.000005` for attention and `0.000129` nats for loss. Both met the prespecified absolute limit of `0.001`.
- **Limits of the comparison.** The difference count and largest reported loss difference agree with the earlier Linux CPU run in [#11](https://github.com/zfifteen/Recurrent-Topological-Transformer/issues/11). These runs do not isolate the cause of the differences. The pre-update support checks compare PyTorch with NumPy on the same host. The saved reports omit the full trained routing masks and individual wrong answer bytes, so they cannot establish equality of those quantities across hosts.
- **Independent review.** During [PR #13](https://github.com/zfifteen/Recurrent-Topological-Transformer/pull/13), a separate Linux CPU run at `2c6ce4e` reproduced the examiner’s JSON byte for byte. Applying the 28 changes listed above to the Mac reference also reproduced the Linux file’s SHA-256 digest. The review corrected the reported counts in Section 5. The original criteria and all 28 table entries remain unchanged.
