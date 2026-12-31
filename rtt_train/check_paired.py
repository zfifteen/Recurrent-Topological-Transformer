"""Verify whole cross-host outcomes in the paired training report (#14)."""
from copy import deepcopy
from difflib import unified_diff
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from evaluation import Evaluation
from power import joint_rows
from rtt_train.paired import grouped, training_summary, transfer


def reconstruct(expected, changes, fit, check):
    """Recompute a measured report from the Mac reference and the raw differences."""
    ref = deepcopy(expected)
    ref["runs"][1]["true"] = changes["full_true_38"]
    ref["runs"][3]["true_dense"] = changes["dense_true_40"]
    ref["runs"][3]["shuffled_dense"] = changes["dense_shuffled_40"]
    ref["runs"][4]["true_dense"] = changes["dense_true_41"]
    scores = ref["dense_transfer"]["scores"]
    for arm in ("true", "shuffled"):
        bits = scores[arm]["correct_bits"]
        row = list(bits[3])
        for i in changes[arm + "_flips_40"]:
            row[i] = str(1 - int(row[i]))
        bits[3] = "".join(row)
    hits = {k: np.array([list(map(int, b)) for b in v["correct_bits"]]) for k, v in scores.items()}
    ref["dense_transfer"] = transfer(hits, fit, check, Evaluation(fit, check))
    ref["training"] = training_summary(ref["runs"], len(fit) + len(check))
    return ref


def compare(expected, actual, fit, check):
    observations = Path(__file__).resolve().parents[1] / "examples/paired-hosts.json"
    digest = sha256(actual.encode()).hexdigest()
    changes = json.loads(observations.read_text()).get(digest)
    if changes is None:
        raise AssertionError(f"Unverified paired result {digest}. Inspect the full diff.")
    ref = reconstruct(expected, changes, fit, check)
    if json.dumps(ref, indent=2) + "\n" != actual:
        raise AssertionError("Recorded counts and prediction changes do not reproduce the report")
    if (ref["training"]["mean_pp"] >= 5 or
            ref["dense_transfer"]["true_minus_shuffled"]["mean_pp"] >= 5):
        raise AssertionError("Recheck the five-point learning criterion")


if __name__ == "__main__":
    expected = Path("examples/paired-training.json").read_text()
    actual = Path("runs/paired.json").read_bytes().decode()
    print("".join(unified_diff(expected.splitlines(True), actual.splitlines(True), "Mac", "current")))
    rows, _, held = grouped(joint_rows("train"))
    fit = [r for r, h in zip(rows, held) if not h]
    check = [r for r, h in zip(rows, held) if h]
    compare(json.loads(expected), actual, fit, check)
