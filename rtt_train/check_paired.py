"""Bound the specific cross-host deviations in the paired training report (#14)."""
from copy import deepcopy
from difflib import unified_diff
import json
from pathlib import Path

import numpy as np

from evaluation import Evaluation
from power import joint_rows
from rtt_train.paired import grouped, training_summary, transfer


def compare(expected, actual, fit, check):
    # Change the four affected counts and one bit string in a copy of the
    # reference, then require every field to follow from those changes.
    ref = deepcopy(expected)
    for seed, field, limit in ((38, "true", 3), (40, "true_dense", 6),
                               (40, "shuffled_dense", 3), (41, "true_dense", 1)):
        run = ref["runs"][seed-37]
        value = actual["runs"][seed-37][field]
        if type(value) is not int or abs(value - run[field]) > limit:
            raise AssertionError(f"Seed {seed} {field} outside {limit} answers")
        run[field] = value
    scores = ref["dense_transfer"]["scores"]
    bits = scores["true"]["correct_bits"]
    observed = actual["dense_transfer"]["scores"]["true"]["correct_bits"][3]
    changes = [i for i, (a, b) in enumerate(zip(bits[3], observed, strict=True)) if a != b]
    print("Seed 40 dense true changed rows", changes)
    if set(observed) - {"0", "1"} or len(changes) > 44:
        raise AssertionError("Expected at most 44 different binary answers")
    bits[3] = observed
    hits = {k: np.array([list(map(int, b)) for b in v["correct_bits"]]) for k, v in scores.items()}
    ref["dense_transfer"] = transfer(hits, fit, check, Evaluation(fit, check))
    ref["training"] = training_summary(ref["runs"], len(fit) + len(check))
    if json.dumps(actual, sort_keys=True) != json.dumps(ref, sort_keys=True):
        raise AssertionError("Unexpected paired report change outside the verified inputs")
    if (ref["training"]["mean_pp"] >= 5 or
            ref["dense_transfer"]["true_minus_shuffled"]["mean_pp"] >= 5):
        raise AssertionError("Recheck the five-point learning criterion")


if __name__ == "__main__":
    expected = Path("examples/paired-training.json").read_text()
    actual = Path("runs/paired.json").read_text()
    print("".join(unified_diff(expected.splitlines(True), actual.splitlines(True), "Mac", "current")))
    rows, _, held = grouped(joint_rows("train"))
    fit = [r for r, h in zip(rows, held) if not h]
    check = [r for r, h in zip(rows, held) if h]
    compare(json.loads(expected), json.loads(actual), fit, check)
