# Laptop lab guide

[Home](../README.md) · [Expected traces](../examples/README.md) · [Run record](run-template.md)

## Setup

From a checkout or extracted source folder, open a terminal in the directory containing `rtt.py`. Use an isolated environment so that NumPy versions from other projects do not affect your run.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import platform, numpy; print(platform.machine(), platform.python_version(), numpy.__version__)"
python -m unittest discover -s tests -v
```

The reference run used Python 3.12.16 with NumPy 2.3.5 on Linux. The control suite also passed locally on Python 3.13.5 with NumPy 2.2.4. Keep the pinned environment for reference results. On Apple silicon, look for arm64 when checking the machine type. The example only uses the CPU. There is no CUDA or Metal setup. On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

For the [trainable decoder](tiny-training.md#reproduce), also install `torch==2.10.0` before running the suite. Discovery reports a skip for those tests without PyTorch. The Metal equivalence check requires an MPS device. The reference commands below still need just NumPy.

## A ten-minute investigation

First run `python matched.py`. Check that the first Betti numbers are 2 and 1. That calculation depends only on the supplied masks. It requires no random sampling.

Now vary the routing budget while keeping the input, seed and recurrent depth fixed.

```sh
mkdir -p runs
python rtt.py --k 0 > runs/dense.json
python rtt.py --k 1 > runs/tree.json
python rtt.py --k 2 > runs/two.json
python rtt.py --k 3 > runs/sparse.json
python rtt.py --k 3 --gain 0 > runs/pairwise.json
```

Check whether dense and tree routing give identical loop counts despite different edge counts. For k = 2, add the triangle count to the first Betti number at each step. The sum must stay constant. For k = 3, this identity need no longer hold. Compare the first rows of the sparse and pairwise traces before looking at later steps.

## Command reference

| Flag | Default | Meaning |
| --- | --- | --- |
| `--text` | `A implies B. B implies C. A?` | Between 1 and 64 UTF-8 bytes |
| `--k` | 3 | Initial budget of earlier positions per query, with 0 meaning dense |
| `--policy` | `score` | Keep top scores, `swap` one key or `expand` by one for [triangle coverage](triangle-routing.md) |
| `--steps` | 4 | Positive number of passes through the shared block |
| `--width` | 24 | Positive hidden dimension |
| `--gain` | 1 | Finite multiplier for the triangle message, with 0 disabling it |
| `--seed` | 17 | Nonnegative integer for embedding and matrix initialization |

## Read the output

The top-level JSON includes the configuration, byte count, Python version, NumPy version and a list of per-step records. It omits the input text. Save a copy of any shareable custom input separately for reproducibility. Command-line arguments may be visible in shell history.

| Field | Interpretation |
| --- | --- |
| step | One-based recurrent pass |
| vertices | Number of bytes, including spaces and punctuation |
| edges | Selected earlier keys summed over queries, excluding self |
| triangles | Fully connected triples in the support |
| beta0 | Number of connected components |
| beta1 | Independent loops modulo filled triangle boundaries |
| changed_edges | Added plus removed edges since the last step, null on the first |

For fixed k and length under `score` or `swap`, every new edge replaces another, so the change count is even. Under `expand` the budget can vary. A zero change count still allows the attention weights to change.

## Python interface

```python
from rtt import Config, run

states, trace = run("ABC", Config(k=2, steps=3))
assert states.shape == (3, 24)
assert trace[-1]["beta1"] == 0
print(states[-1, :4])
```

## Troubleshooting

If Python cannot import NumPy, check that `python -m pip --version` points inside the environment. If tests find zero cases, run the exact discovery command from the repository root. For a length error, measure `len(text.encode("utf-8"))`. A non-ASCII character can occupy multiple positions.

If a trace differs, compare input bytes, width, seed, versions and machine type. Very close scores can change order across numerical libraries. Use the integer graph examples and test suite to distinguish arithmetic changes from topology defects.
