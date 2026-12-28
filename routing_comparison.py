"""Compare how keys are chosen with the ordinary and triangle messages."""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluation import Evaluation, common_witness
from probe import check_inputs, evaluate, local_control, paired_summary, permuted_labels, summarize
from reporting import ENERGY
from rtt import POLICIES, Config


def compare(train, validation, seeds=range(17, 22)):
    seeds = check_inputs(train, validation, seeds)
    metrics = Evaluation(train, validation)
    null_y = permuted_labels(train)
    report = {}
    for gain in (0, 1):
        results = {}
        for policy in POLICIES:
            runs = [evaluate(train, validation, Config(seed=seed, gain=gain), metrics,
                             policy=policy, null_y=null_y) for seed in seeds]
            correct = np.stack([run["correct"] for run in runs])
            edges = [run["edges"] for run in runs]
            record = dict(correct_by_seed=correct.sum(axis=1).tolist(),
                          mean_accuracy_pct=round(100 * float(correct.mean()), 3),
                          edges_by_seed=edges, **summarize(runs, metrics))
            if policy == "score":
                baseline, reference = correct, runs
            else:
                record["minus_score"] = paired_summary(correct - baseline, validation)
                record["common_odd_witness_by_seed"] = [
                    common_witness(a, b, metrics) for a, b in zip(runs, reference)]
            results[policy] = record
        report[gain] = results
    return dict(train=len(train), validation=len(validation), seeds=list(seeds),
                cycle4_lookup=metrics.shortcut, local_ridge=local_control(train, metrics),
                width=24, steps=4, k=3, energy=ENERGY, by_gain=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("runs/scheduling"))
    args = parser.parse_args()
    datasets = [[json.loads(line) for line in
                 (args.data / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
                for split in ("train", "validation")]
    print(json.dumps(compare(*datasets), indent=2))
