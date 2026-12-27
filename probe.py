"""Exploratory frozen-weight routing comparison using train and validation only."""
import argparse
import json
from pathlib import Path

import numpy as np

from rtt import Config, run


def readout(train, y, validation):
    """Ridge with unit penalty, training-only scaling and unpenalized intercept."""
    mean = train.mean(0)
    scale = train.std(0)
    scale[scale < 1e-10] = 1
    x = (train - mean) / scale
    w = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (y - y.mean()))
    return ((validation - mean) / scale @ w + y.mean() >= 0.5).astype(int)


def compare(train, validation, seed, gain):
    """Fit each readout independently. Preserve row alignment across conditions."""
    cfg = Config(seed=seed, gain=gain)
    rows = train + validation
    y = np.array([row["label"] for row in rows])
    cut = len(train)
    scores = {}
    by_mode = {}
    for mode in ("adaptive", "frozen"):
        states, loops = [], []
        for row in rows:
            x, trace = run(row["text"], cfg, freeze_routes=mode == "frozen")
            states.append(x[-1])
            loops.append([t["beta1"] for t in trace])
        for name, values in [("state", states), ("loops", loops)]:
            features = np.array(values)
            predictions = readout(features[:cut], y[:cut], features[cut:])
            scores[f"{mode}_{name}"] = int((predictions == y[cut:]).sum())
            if name == "state":
                by_mode[mode] = (predictions == y[cut:]).astype(int)
    delta = by_mode["adaptive"] - by_mode["frozen"]
    return dict(seed=seed, gain=gain, **scores), delta


def paired_summary(deltas, validation):
    """Average over views before resampling. Separate seed and family uncertainty."""
    rng = np.random.default_rng(1701)
    families = np.array([r["family"] for r in validation])
    matrix = np.array(deltas, dtype=float)
    grouped = np.stack([matrix[:, families == f].mean(axis=1)
                        for f in np.unique(families)], axis=1)

    def interval(values):
        means = rng.choice(values, size=(10_000, len(values))).mean(axis=1)
        return np.round(100 * np.quantile(means, [0.025, 0.975]), 3).tolist()

    return dict(mean_pp=round(float(grouped.mean()) * 100, 3),
                by_seed_pp=np.round(grouped.mean(axis=1) * 100, 3).tolist(),
                seed_ci95_pp=interval(grouped.mean(axis=1)),
                family_ci95_pp=interval(grouped.mean(axis=0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("runs/scheduling"))
    args = parser.parse_args()
    train, validation = [
        [json.loads(line) for line in (args.data / f"{split}.jsonl").read_text().splitlines()]
        for split in ("train", "validation")
    ]
    if {r["family"] for r in train} & {r["family"] for r in validation}:
        raise ValueError("Family overlap between training and validation")
    scores = []
    deltas = {0: [], 1: []}
    for seed in range(17, 22):
        for gain in deltas:
            counts, delta = compare(train, validation, seed, gain)
            scores.append(counts)
            deltas[gain].append(delta)
    report = dict(train=len(train), validation=len(validation), energy="unmeasured",
                  correct=scores, adaptive_minus_frozen_state={
                      gain: paired_summary(values, validation) for gain, values in deltas.items()
                  })
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
