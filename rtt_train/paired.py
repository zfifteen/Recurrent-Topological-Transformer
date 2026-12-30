"""Compare true and permuted labels on the pinned joint training split."""
import json

import numpy as np
import torch

from evaluation import Evaluation
from power import intervals, joint_rows, pair_deltas
from probe import check_inputs, permuted_labels
from reporting import ENERGY
from rtt import Config, initial_parameters
from rtt_train import Decoder
from rtt_train.validation import train


def grouped(rows):
    pairs = {}
    for row in rows:
        pairs.setdefault(row["pair"], []).append(row)
    if any(len(pair) != 8 for pair in pairs.values()):
        raise ValueError("Expected eight rows per pair")
    rows = [r for pair in pairs.values() for r in pair]
    labels = np.array([r["label"] for r in rows])
    # Keep the original 256-column draw layout, even for the smaller fit.
    targets = np.column_stack((labels, permuted_labels(rows)[:, :10]))
    if not (targets.reshape(-1, 8, 11).sum(1) == 4).all():
        raise ValueError("Unbalanced targets within a pair")
    held = np.arange(len(rows)) // 8 % 5 == 4
    return rows, torch.tensor(targets + ord("0")), held


def main():
    torch.set_num_threads(1)
    rows, targets, held = grouped(joint_rows("train"))
    fit = [r for r, omit in zip(rows, held) if not omit]
    check = [r for r, omit in zip(rows, held) if omit]
    seeds = check_inputs(fit, check, range(37, 47))
    metrics = Evaluation(fit, check)
    texts = [r["text"] for r in rows]
    train_texts = [r["text"] for r in fit]
    prompts = [r["text"] for r in check]
    answers = torch.tensor(metrics.y + ord("0"))
    runs = []
    sparse = {"true": [], "shuffled": []}
    dense = {"true": [], "shuffled": []}
    for col, seed in enumerate(seeds, 1):
        cfg = Config(seed=seed)
        record = dict(seed=seed)
        for arm, y in (("true", targets[:, 0]), ("shuffled", targets[:, col])):
            model = Decoder(cfg, initial_parameters(cfg))
            record[arm] = train(model, texts, y)
            # No parameters or optimizer state from the full fit enter this fit.
            for name, k, hits in (("subset", 3, sparse), ("dense", 0, dense)):
                config = Config(seed=seed, k=k)
                fresh = Decoder(config, initial_parameters(config))
                record[arm + "_" + name] = train(fresh, train_texts, y[~held])
                with torch.no_grad():
                    hits[arm].append((fresh(prompts)[0].argmax(1) == answers).int().numpy())
        runs.append(record)

    print(json.dumps(dict(energy=ENERGY, runs=runs, training=training_summary(runs, len(rows)),
                          transfer=transfer(sparse, fit, check, metrics),
                          dense_transfer=transfer(dense, fit, check, metrics)), indent=2))


def training_summary(runs, count):
    gains = np.array([r["true"] - r["shuffled"] for r in runs]) * 100 / count
    sd = gains.std(ddof=1)
    half = 2.262157 * sd / np.sqrt(10)  # two-sided 95%, 9 degrees of freedom
    return dict(rows=count, by_seed_pp=gains.round(3).tolist(),
                mean_pp=round(gains.mean(), 3), sd_pp=round(sd, 3),
                seed_ci95_pp=np.round([gains.mean()-half, gains.mean()+half], 3).tolist())


def transfer(hits, fit, check, metrics):
    scores = {}
    for arm, correct in hits.items():
        scores[arm] = dict(**metrics.score(correct),
                           correct_bits=["".join(map(str, row)) for row in correct])
    diff = np.subtract(hits["true"], hits["shuffled"])
    return dict(fit_rows=len(fit), check_rows=len(check), scores=scores,
                true_minus_shuffled=intervals(*pair_deltas(diff, check, metrics)))


if __name__ == "__main__":
    main()
