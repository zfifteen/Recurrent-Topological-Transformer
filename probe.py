"""Exploratory frozen-weight routing comparison using train and validation only."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from evaluation import (Evaluation, access, access_summary, balanced_cells,
                        cell_accuracy, common_witness, donors)
from reporting import ENERGY
from rtt import Config, run
from scheduling import family, feasible, parse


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


def check_inputs(train, validation, seeds):
    seeds = list(seeds)
    if not seeds or any(type(i) is not int or i < 0 for i in seeds):
        raise ValueError("Provide a nonempty sequence of nonnegative integer seeds")
    if not train or not validation or any(not r.get("pair") for r in train + validation):
        raise ValueError("Missing data or pair IDs. Regenerate the data with scheduling.py")
    if {r["pair"] for r in train} & {r["pair"] for r in validation}:
        raise ValueError("Pair overlap between training and validation")
    # Never trust caller-supplied family IDs as a split barrier.
    for split in (train, validation):
        pairs, owners = {}, {}
        for row in split:
            n, edges = parse(row["text"])
            fid, pair = row["family"], row["pair"]
            if fid != family(n, edges) or row["label"] != feasible(n, edges):
                raise ValueError("Family or label disagrees with prompt")
            if owners.setdefault(fid, pair) != pair:
                raise ValueError("Family appears in multiple pairs")
            pairs.setdefault(pair, {})[fid] = row["label"]
        if any(sorted(members.values()) != [0, 1] for members in pairs.values()):
            raise ValueError("Expected one family of each label per pair")
    return seeds


def local_control(train, metrics):
    pred = readout(metrics.train_local, np.array([r["label"] for r in train]),
                   metrics.validation_local)
    return metrics.score(pred == metrics.y)


def donor_summary(rows, ids):
    return dict(rows=len(rows),
                donor_is_pair_partner=sum(r["pair"] == rows[j]["pair"] for r, j in zip(rows, ids)),
                donor_same_label=sum(r["label"] == rows[j]["label"] for r, j in zip(rows, ids)))


def evaluate(train, validation, cfg, metrics, *, policy="score", mode="adaptive",
             donor_ids=None, save_routes=False, routes=None, targets=None, loops=False, null_y=None):
    """Rerun selection in all conditions and recompute weights on recipient inputs."""
    if mode not in ("adaptive", "frozen", "replay", "mass_replay"):
        raise ValueError("Unknown routing mode")
    cut = len(train)
    rows = train + validation
    replaying = mode in ("replay", "mass_replay")
    if replaying:
        if (routes is None or donor_ids is None or len(routes) != len(rows)
                or len(donor_ids) != len(rows) or any(type(j) is not int for j in donor_ids)
                or sorted(donor_ids) != list(range(len(rows)))):
            raise ValueError("Replay needs routes and a donor permutation for every row")
        for i, j in enumerate(donor_ids):
            if ((i < cut) != (j < cut) or rows[i]["family"] == rows[j]["family"]
                    or len(rows[i]["text"].encode()) != len(rows[j]["text"].encode())):
                raise ValueError("Donors must match split and byte length and differ in family")
        if mode == "mass_replay" and (targets is None or len(targets) != len(rows)):
            raise ValueError("Mass replay needs adaptive targets for every recipient")
    states, betti, records, saved, masses = [], [], [], [], []
    edges = 0
    for i, row in enumerate(rows):
        replay = routes[donor_ids[i]] if replaying else None
        x, trace = run(row["text"], cfg, policy=policy, freeze_routes=mode == "frozen",
                       self_mass=targets[i] if mode == "mass_replay" else None,
                       capture=save_routes or i >= cut, replay_routes=replay,
                       diagnostics="full" if loops else "edges")
        states.append(x[-1])
        edges += sum(t["edges"] for t in trace)
        if save_routes:
            masses.append([t["self_mass"] for t in trace])
            saved.append([t["support"] for t in trace])
        if loops:
            betti.append([t["beta1"] for t in trace])
        if i >= cut:
            record = access(row["text"], trace)
            record["mass"] = np.stack([t["self_mass"] for t in trace])
            if mode == "mass_replay" and not np.array_equal(record["mass"], targets[i]):
                raise AssertionError("Replay missed the adaptive self-mass target")
            records.append(record)
    y = np.array([r["label"] for r in train])
    target = np.array([r["label"] for r in validation])

    def fit(values, labels=y):
        features = np.stack(values)
        return readout(features[:cut], labels, features[cut:])

    # Separate regression probe. Square counts never enter the state classifier.
    predicted = ridge(np.stack(states[:cut]), metrics.train_counts, np.stack(states[cut:]))
    result = dict(correct=(fit(states) == target).astype(int), edges=edges,
                  square_mse=np.mean((predicted - metrics.squares)**2),
                  access=records, routes=saved, targets=masses)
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


def permutation_band(draws, cells):
    """Interpolate the 2.5 and 97.5 percentiles before rounding either endpoint."""
    cells = list(cells)
    if not cells:
        return None
    rates = [cell_accuracy(draw, cells) for draw in draws]
    bounds = np.quantile(rates, [Fraction(1, 40), Fraction(39, 40)])
    return [float(round(100 * rate, 3)) for rate in bounds]


def summarize(runs, metrics):
    correct = np.stack([r["correct"] for r in runs])
    record = metrics.score(correct)
    record["cycle4_probe_mse"] = round(float(np.mean([r["square_mse"] for r in runs])), 6)
    record["cycle4_mean_baseline_mse"] = round(float(np.mean(
        (metrics.train_counts.mean() - metrics.squares)**2)), 6)
    records = [a for r in runs for a in r["access"]]
    record.update(access_summary(records, metrics.y))
    mass = [a["mass"] for a in records]
    record["self_final"] = np.mean([m[:, -1] for m in mass], axis=0).round(6).tolist()
    record["self_except_first"] = np.concatenate([m[:, 1:] for m in mass], axis=1).mean(1).round(6).tolist()
    if "loops" in runs[0]:
        record["loops"] = metrics.score([r["loops"] for r in runs])
    if "null" in runs[0]:
        null = np.stack([r["null"] for r in runs], axis=1)  # draw, seed, prompt
        record["permutation_null"] = dict(
            draws=len(null), raw_pct=permutation_band(null, [slice(None)]),
            cycle4_balanced_pct=permutation_band(null, balanced_cells(metrics.squares, metrics.y)),
            joint_balanced_pct=permutation_band(null, balanced_cells(metrics.joint, metrics.y)))
    return record


def compare(train, validation, seeds=range(17, 22)):
    seeds = check_inputs(train, validation, seeds)
    metrics = Evaluation(train, validation)
    local = dict(train=donors(train), validation=donors(validation))
    ids = local["train"] + [len(train) + j for j in local["validation"]]
    null_y = permuted_labels(train)
    positive = readout(np.array([parity_feature(r["text"]) for r in train]),
                       np.array([r["label"] for r in train]),
                       np.array([parity_feature(r["text"]) for r in validation]))
    report = dict(train=len(train), validation=len(validation), energy=ENERGY,
                  local_ridge=local_control(train, metrics),
                  one_edit_training_labels={f: sorted(y) for f, y in metrics.neighbors.items()},
                  donor_summary=dict(train=donor_summary(train, local["train"]),
                                     validation=donor_summary(validation, local["validation"])),
                  cycle4_lookup=metrics.shortcut, parity_control=metrics.score(positive == metrics.y),
                  correct=[], adaptive_minus_frozen_state={}, adaptive_minus_replay_state={},
                  by_gain={}, donor_rows=local, adaptive_minus_mass_replay_state={})
    for gain in (0, 1):
        groups = {mode: [] for mode in ("adaptive", "frozen", "replay", "mass_replay")}
        for seed in seeds:
            counts = dict(seed=seed, gain=gain)
            routes = targets = None
            for mode, runs in groups.items():
                result = evaluate(train, validation, Config(seed=seed, gain=gain), metrics,
                                  mode=mode,
                                  loops=True, save_routes=mode == "adaptive", donor_ids=ids,
                                  routes=routes, targets=targets, null_y=null_y)
                if mode == "adaptive":
                    routes = result.pop("routes")
                    targets = result.pop("targets")
                counts[mode + "_state"] = int(result["correct"].sum())
                counts[mode + "_loops"] = int(result["loops"].sum())
                runs.append(result)
            report["correct"].append(counts)
        for mode in ("frozen", "replay", "mass_replay"):
            paired = list(zip(groups["adaptive"], groups[mode]))
            delta = [a["correct"] - b["correct"] for a, b in paired]
            summary = paired_summary(delta, validation)
            summary["common_odd_witness_by_seed"] = [common_witness(a, b, metrics) for a, b in paired]
            report[f"adaptive_minus_{mode}_state"][gain] = summary
        conditions = {m: summarize(r, metrics) for m, r in groups.items()}
        if conditions["adaptive"]["constraint_coverage"] != conditions["replay"]["constraint_coverage"]:
            raise AssertionError("Donor permutation changed aggregate coverage")
        partner = np.array([r["pair"] == validation[j]["pair"]
                            for r, j in zip(validation, local["validation"])])
        for mode in ("replay", "mass_replay"):
            correct = np.stack([r["correct"] for r in groups[mode]])
            conditions[mode]["donor_raw_pct"] = {
                k: round(float(correct[:, mask].mean()) * 100, 3) if mask.any() else None
                for k, mask in (("partner", partner), ("other", ~partner))}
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
