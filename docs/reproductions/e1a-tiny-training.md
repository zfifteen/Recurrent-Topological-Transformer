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

_Pending execution._
