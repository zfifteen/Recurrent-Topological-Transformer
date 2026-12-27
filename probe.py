"""Exploratory frozen-weight routing comparison using train and validation only."""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluation import Evaluation, access, access_summary, common_witness, donors
from reporting import ENERGY
from rtt import Config, run
from scheduling import parse


def ridge(train, y, validation):
    """Ridge with unit penalty, training-only scaling and unpenalized intercept."""
    mean = train.mean(0)
    scale = train.std(0)
    scale[scale < 1e-10] = 1
    x = (train - mean) / scale
    center = y.mean(axis=0)
    w = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (y - center))
    return (validation - mean) / scale @ w + center


def readout(train, y, validation):
    return (ridge(train, y, validation) >= 0.5).astype(int)


def parity_feature(text):
    """Full-input positive control. Propagate walks and detect an odd return."""
    n, edges = parse(text)
    graph = np.zeros((n, n), dtype=bool)
    for a, b in edges:
        graph[a, b] = graph[b, a] = True
    walks = np.eye(n, dtype=bool)
    for length in range(1, n + 1):
        walks = walks @ graph
        if length % 2 and walks.diagonal().any():
            return [1]
    return [0]


def permuted_labels(rows, draws=256):
    """Exchange the two training labels together within each matched pair."""
    pairs, index = np.unique([r["pair"] for r in rows], return_inverse=True)
    flips = np.random.default_rng(1703).integers(2, size=(len(pairs), draws))
    return np.array([r["label"] for r in rows])[:, None] ^ flips[index]


def evaluate(train, validation, cfg, metrics, *, policy="score", mode="adaptive",
             donor_ids=None, save_routes=False, routes=None, loops=False, null_y=None):
    """Rerun selection in all conditions and recompute weights on recipient inputs."""
    if mode not in ("adaptive", "frozen", "replay"):
        raise ValueError("Unknown routing mode")
    cut = len(train)
    states, betti, records, saved = [], [], [], []
    edges = 0
    for i, row in enumerate(train + validation):
        replay = routes[donor_ids[i]] if mode == "replay" else None
        x, trace = run(row["text"], cfg, policy=policy, freeze_routes=mode == "frozen",
                       capture=save_routes or i >= cut, replay_routes=replay,
                       diagnostics="full" if loops else "edges")
        states.append(x[-1])
        edges += sum(t["edges"] for t in trace)
        if save_routes:
            saved.append([t["support"] for t in trace])
        if loops:
            betti.append([t["beta1"] for t in trace])
        if i >= cut:
            records.append(access(row["text"], trace))
    y = np.array([r["label"] for r in train])
    target = np.array([r["label"] for r in validation])

    def fit(values, labels=y):
        features = np.stack(values)
        return readout(features[:cut], labels, features[cut:])

    # Separate regression probe. Square counts never enter the state classifier.
    predicted = ridge(np.stack(states[:cut]), metrics.train_counts, np.stack(states[cut:]))
    result = dict(correct=(fit(states) == target).astype(int), edges=edges,
                  square_mse=np.mean((predicted - metrics.squares)**2),
                  access=records, routes=saved)
    if loops:
        result["loops"] = (fit(betti) == target).astype(int)
    if null_y is not None:
        result["null"] = (fit(states, null_y) == target[:, None]).T
    return result


def paired_summary(deltas, validation):
    """Keep views together, then resample matched pairs and seeds."""
    rng = np.random.default_rng(1701)
    matrix = np.array(deltas, dtype=float)

    def group(key):
        ids = np.array([r[key] for r in validation])
        return np.stack([matrix[:, ids == f].mean(axis=1) for f in np.unique(ids)], axis=1)

    def bounds(means):
        return np.round(100 * np.quantile(means, [0.025, 0.975]), 3).tolist()

    def interval(values):
        return bounds(rng.choice(values, size=(10_000, len(values))).mean(axis=1))

    grouped = group("family")
    report = dict(mean_pp=round(float(grouped.mean()) * 100, 3),
                  by_seed_pp=np.round(grouped.mean(axis=1) * 100, 3).tolist(),
                  seed_ci95_pp=interval(grouped.mean(axis=1)),
                  family_ci95_pp=interval(grouped.mean(axis=0)))
    if all("pair" in r for r in validation):
        pairs = group("pair")
        report["pair_ci95_pp"] = interval(pairs.mean(axis=0))
        seeds = rng.integers(len(pairs), size=(10_000, len(pairs), 1))
        columns = rng.integers(pairs.shape[1], size=(10_000, 1, pairs.shape[1]))
        report["seed_pair_ci95_pp"] = bounds(pairs[seeds, columns].mean(axis=(1, 2)))
    return report


def summarize(runs, metrics):
    correct = np.stack([r["correct"] for r in runs])
    record = metrics.score(correct)
    record["cycle4_probe_mse"] = round(float(np.mean([r["square_mse"] for r in runs])), 6)
    record["cycle4_mean_baseline_mse"] = round(float(np.mean(
        (metrics.train_counts.mean() - metrics.squares)**2)), 6)
    record.update(access_summary([a for r in runs for a in r["access"]], metrics.y))
    if "loops" in runs[0]:
        record["loops"] = metrics.score([r["loops"] for r in runs])
    if "null" in runs[0]:
        null = np.mean([r["null"] for r in runs], axis=0)
        def band(v):
            return np.round(100 * np.quantile(v, [0.025, 0.975]), 3).tolist()
        record["permutation_null"] = dict(draws=len(null), raw_pct=band(null.mean(axis=1)),
                                           cycle4_balanced_pct=band(null @ metrics.weights)
                                           if metrics.weights.any() else None)
    return record


def compare(train, validation, seeds=range(17, 22)):
    if any("pair" not in r for r in train + validation):
        raise ValueError("Missing pair IDs. Regenerate the data with scheduling.py")
    metrics = Evaluation(train, validation)
    local = dict(train=donors(train), validation=donors(validation))
    ids = local["train"] + [len(train) + j for j in local["validation"]]
    null_y = permuted_labels(train)
    positive = readout(np.array([parity_feature(r["text"]) for r in train]),
                       np.array([r["label"] for r in train]),
                       np.array([parity_feature(r["text"]) for r in validation]))
    report = dict(train=len(train), validation=len(validation), energy=ENERGY,
                  cycle4_lookup=metrics.shortcut, parity_control=metrics.score(positive == metrics.y),
                  correct=[], adaptive_minus_frozen_state={}, adaptive_minus_replay_state={},
                  by_gain={}, donor_rows=local)
    for gain in (0, 1):
        groups = {mode: [] for mode in ("adaptive", "frozen", "replay")}
        for seed in seeds:
            counts = dict(seed=seed, gain=gain)
            routes = None
            for mode, runs in groups.items():
                result = evaluate(train, validation, Config(seed=seed, gain=gain), metrics,
                                  mode=mode,
                                  loops=True, save_routes=mode == "adaptive", donor_ids=ids,
                                  routes=routes, null_y=null_y)
                if mode == "adaptive":
                    routes = result.pop("routes")
                counts[mode + "_state"] = int(result["correct"].sum())
                counts[mode + "_loops"] = int(result["loops"].sum())
                runs.append(result)
            report["correct"].append(counts)
        for mode in ("frozen", "replay"):
            paired = list(zip(groups["adaptive"], groups[mode]))
            delta = [a["correct"] - b["correct"] for a, b in paired]
            summary = paired_summary(delta, validation)
            summary["common_odd_witness_by_seed"] = [common_witness(a, b, metrics) for a, b in paired]
            report[f"adaptive_minus_{mode}_state"][gain] = summary
        conditions = {m: summarize(r, metrics) for m, r in groups.items()}
        if conditions["adaptive"]["constraint_coverage"] != conditions["replay"]["constraint_coverage"]:
            raise AssertionError("Donor permutation changed aggregate coverage")
        report["by_gain"][gain] = conditions
    report["correct"].sort(key=lambda r: (r["seed"], r["gain"]))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("runs/scheduling"))
    args = parser.parse_args()
    datasets = [[json.loads(line) for line in (args.data / f"{split}.jsonl").read_text().splitlines()]
                for split in ("train", "validation")]
    print(json.dumps(compare(*datasets), indent=2))


if __name__ == "__main__":
    main()
