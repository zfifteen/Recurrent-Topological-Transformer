"""Fit the two prespecified six-key links and the dense identity control."""
import json
from pathlib import Path

import numpy as np
import torch

from evaluation import Evaluation
from power import intervals, joint_rows, pair_deltas
from probe import check_inputs
from reporting import ENERGY
from rtt import Config, initial_parameters
from rtt_train import Decoder
from rtt_train.__main__ import verify
from rtt_train.identity import evaluate, size_only
from rtt_train.paired import grouped, transfer
from rtt_train.validation import train
from rtt_train.visibility import evidence


ARMS = {"endpoint": (6, 1), "preceding": (6, 3), "dense": (0, None)}


@torch.no_grad()
def inspect_fit(model, prompts, metrics, correct):
    logits, steps = model(prompts)
    margin = (logits[:, 49] - logits[:, 48]).numpy()
    pred = margin > 0
    if not np.isfinite(margin).all() or not np.array_equal(pred == metrics.y, correct):
        raise AssertionError("Nonfinite or inconsistent binary output")
    visible, hits = evidence(prompts, steps, metrics)
    if not model.cfg.k and (visible["coverage"] != 1 or not hits.all()):
        raise AssertionError("Dense support lost a conflict or a witness")
    return dict(size_only=size_only(prompts, pred), mean_abs_margin=float(abs(margin).mean()),
                visible=visible)


def comparison(first_seed):
    rows, targets, held = grouped(joint_rows("train"))
    fit = [r for r, h in zip(rows, held) if not h]
    check = [r for r, h in zip(rows, held) if h]
    seeds = check_inputs(fit, check, range(first_seed, first_seed + 10))
    metrics = Evaluation(fit, check)
    texts = [r["text"] for r in fit]
    prompts = [r["text"] for r in check]
    families = np.argsort(metrics.families).reshape(-1, 4)
    output = Path("runs/conflict-links")
    output.mkdir(parents=True, exist_ok=True)
    hits = {name: {"true": [], "shuffled": []} for name in ARMS}
    runs = []
    for col, seed in enumerate(seeds, 1):
        record = dict(seed=seed)
        for name, (k, offset) in ARMS.items():
            cfg = Config(k=k, seed=seed)
            record[name] = {}
            for arm, y in (("true", targets[:, 0]), ("shuffled", targets[:, col])):
                model = Decoder(cfg, initial_parameters(cfg), meeting_bias=1, conflict_offset=offset)
                if arm == "true":
                    verify(model, texts[:16])
                train(model, texts, y[~held], binary_loss=True)
                correct, counts = evaluate(model, texts, y[~held], prompts, metrics.y, families)
                hits[name][arm].append(correct)
                record[name][arm] = counts | inspect_fit(model, prompts, metrics, correct)
                if arm == "true":
                    torch.save(model.state_dict(), output / f"{name}-{seed}.pt")
        runs.append(record)
    report = {name: transfer(outcomes, fit, check, metrics) for name, outcomes in hits.items()}
    delta = np.subtract(hits["endpoint"]["true"], hits["preceding"]["true"])
    return dict(runs=runs, **report, endpoint_minus_preceding=intervals(*pair_deltas(delta, check, metrics)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    initial = json.loads(Path("runs/visibility.json").read_text())
    if any(initial[name]["joint_pct"] < 55 for name in ("k6_endpoint", "k6_preceding")):
        raise ValueError("Six-key controls missed the initial visibility criterion")
    print(json.dumps(dict(energy=ENERGY, **comparison(37), repeat=comparison(47)), indent=2))
