"""Validation-only orientation stress test with fixed training rows and donor IDs."""
import argparse
import json
from pathlib import Path
import random

import numpy as np

from evaluation import Evaluation, donors
from probe import check_inputs, evaluate
from reporting import ENERGY
from rtt import Config


def reorient(rows, seed):
    rng = random.Random(seed)
    result = []
    for row in rows:
        text = row["text"]
        pairs = [text[i:i+2] for i in range(2, len(text)-1, 2)]
        body = "".join(pair[::-1] if rng.getrandbits(1) else pair for pair in pairs)
        result.append(dict(row, text=text[:2] + body + "?"))
    return result


def ordered_conflicts(rows):
    """Ignore endpoint order only. Keep row order, names, conflict order and metadata."""
    result = []
    for row in rows:
        text = row["text"]
        pairs = [sorted(text[i:i+2]) for i in range(2, len(text)-1, 2)]
        result.append(dict(row, text=(text[:2], pairs, text[-1:])))
    return result


def compare(train, validation, seeds=range(17, 22), orientations=range(1801, 1806)):
    seeds = check_inputs(train, validation, seeds)
    orientations = list(orientations)
    if not orientations:
        raise ValueError("Need at least one orientation draw")
    expected = ordered_conflicts(validation)
    variants = [validation] + [reorient(validation, seed) for seed in orientations]
    if any(ordered_conflicts(rows) != expected for rows in variants):
        raise ValueError("Expected only endpoint orientation changes")
    combined = [row for variant in variants for row in variant]
    metrics = Evaluation(train, combined)
    # Apply the same donor permutation separately inside each presentation.
    ids = donors(train)
    local = donors(validation)
    for _ in variants:
        offset = len(ids)
        ids.extend(offset + i for i in local)
    groups = {k: [] for k in ("adaptive", "frozen", "replay", "mass_replay", "swap", "expand")}
    for seed in seeds:
        routes = targets = None
        for key, runs in groups.items():
            policy = key if key in ("swap", "expand") else "score"
            mode = key if policy == "score" else "adaptive"
            result = evaluate(train, combined, Config(seed=seed, gain=1), metrics,
                              mode=mode, policy=policy, save_routes=key == "adaptive",
                              donor_ids=ids, routes=routes, targets=targets)
            if key == "adaptive":
                routes, targets = result["routes"], result["targets"]
            runs.append(result["correct"].reshape(len(variants), -1))

    def describe(values):
        return dict(original=round(float(values[0]), 3),
                    draws=values[1:].round(3).tolist(),
                    mean=round(float(values[1:].mean()), 3),
                    sd=round(float(values[1:].std()), 3))

    report = dict(weight_seeds=seeds, gain=1, orientation_seeds=orientations,
                  energy=ENERGY, validation=len(validation), results={})
    for key, runs in groups.items():
        correct = np.stack(runs)
        # Binary labels are unchanged, so a correctness flip is a prediction flip.
        flips = (correct != correct[:, :1]).mean(axis=(0, 2))
        delta = np.stack(groups["adaptive"]) - correct
        report["results"][key] = dict(
            accuracy_pct=describe(100 * correct.mean(axis=(0, 2))),
            prediction_flip_pct=describe(100 * flips),
            adaptive_minus_condition_pp=describe(100 * delta.mean(axis=(0, 2))))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("runs/scheduling"))
    args = parser.parse_args()
    data = [list(map(json.loads, (args.data / f"{split}.jsonl").read_text().splitlines()))
            for split in ("train", "validation")]
    print(json.dumps(compare(*data), indent=2))
