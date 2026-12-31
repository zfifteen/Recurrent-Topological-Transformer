"""Check the odd-cycle rule on omitted training prompts before fitting (#16)."""
import json

import numpy as np
import torch

from evaluation import Evaluation, visible_conflicts
from power import intervals, joint_rows, pair_deltas
from probe import check_inputs
from reporting import ENERGY
from rtt import Config, initial_parameters
from rtt_train import Decoder
from rtt_train.paired import grouped


def evidence(texts, steps, metrics):
    routes = torch.stack([step["support"] for step in steps]).numpy()
    coverage, odd = [], []
    for i, text in enumerate(texts):
        n = len(text)
        _, fraction, witness = visible_conflicts(text, routes[:, i, :n, :n])
        coverage.append(fraction)
        if witness:
            odd.append(i)
    if metrics.y[odd].any():
        raise AssertionError("Odd cycle on a feasible graph")
    correct = metrics.y.copy()  # Yes everywhere except a visible odd cycle.
    correct[odd] = 1
    return dict(coverage=round(float(np.mean(coverage)), 6), odd_ids=odd,
                joint_pct=metrics.score(correct)["joint_balanced_pct"]), correct


@torch.no_grad()
def initial():
    rows, _, held = grouped(joint_rows("train"))
    fit = [r for r, h in zip(rows, held) if not h]
    check = [r for r, h in zip(rows, held) if h]
    seeds = check_inputs(fit, check, range(37, 57))
    texts = [r["text"] for r in check]
    metrics = Evaluation(fit, check)
    results = {}
    for k, offset in ((3, None), (3, 1), (3, 3), (6, None), (6, 1), (6, 3), (0, None)):
        runs, hits = [], []
        for seed in seeds:
            cfg = Config(k=k, seed=seed)
            model = Decoder(cfg, initial_parameters(cfg), meeting_bias=1, conflict_offset=offset)
            stats, correct = evidence(texts, model(texts)[1], metrics)
            if not k and (stats["coverage"] != 1 or not correct.all()):
                raise AssertionError("Dense support lost a conflict or a witness")
            runs.append(dict(seed=seed, **stats))
            hits.append(correct)
        results[f"k{k}_" + {None: "identity", 1: "endpoint", 3: "preceding"}[offset]] = dict(
            runs=runs, coverage=round(float(np.mean([r["coverage"] for r in runs])), 6),
            odd=sum(len(r["odd_ids"]) for r in runs),
            joint_pct=metrics.score(hits)["joint_balanced_pct"],
            over_always_yes=intervals(*pair_deltas(np.subtract(hits, metrics.y), check, metrics)))
    return dict(energy=ENERGY, **results)


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(initial(), indent=2))
