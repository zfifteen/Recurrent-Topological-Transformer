"""Compare how keys are chosen with the ordinary and triangle messages."""
import argparse
import json
from pathlib import Path

import numpy as np

from probe import paired_summary, readout
from rtt import POLICIES, Config, run


def evaluate(train, validation, seed, gain, policy):
    cfg = Config(seed=seed, gain=gain)
    states = []
    edges = 0
    for row in train + validation:
        x, trace = run(row["text"], cfg, policy=policy)
        states.append(x[-1])
        edges += sum(step["edges"] for step in trace)
    features = np.stack(states)
    cut = len(train)
    predicted = readout(features[:cut], np.array([r["label"] for r in train]), features[cut:])
    correct = (predicted == np.array([r["label"] for r in validation])).astype(int)
    return correct, edges


def compare(train, validation, seeds=range(17, 22)):
    if {r["family"] for r in train} & {r["family"] for r in validation}:
        raise ValueError("Family overlap between training and validation")
    report = {}
    for gain in (0, 1):
        results = {}
        for policy in POLICIES:
            runs = [evaluate(train, validation, seed, gain, policy) for seed in seeds]
            correct = np.stack([run[0] for run in runs])
            edges = [run[1] for run in runs]
            record = dict(correct_by_seed=correct.sum(axis=1).tolist(),
                          mean_accuracy_pct=round(100 * float(correct.mean()), 3),
                          edges_by_seed=edges)
            if policy == "score":
                baseline = correct
            else:
                record["minus_score"] = paired_summary(correct - baseline, validation)
            results[policy] = record
        report[gain] = results
    return dict(train=len(train), validation=len(validation), seeds=list(seeds),
                width=24, steps=4, k=3, energy="unmeasured", by_gain=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("runs/scheduling"))
    args = parser.parse_args()
    datasets = [[json.loads(line) for line in
                 (args.data / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
                for split in ("train", "validation")]
    print(json.dumps(compare(*datasets), indent=2))
