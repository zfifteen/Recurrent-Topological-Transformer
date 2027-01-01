"""Test repeated meeting identity on the fixed joint training partition (#1)."""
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
from rtt_train.paired import grouped, transfer
from rtt_train.validation import train


def size_only(prompts, pred):
    """Can meeting count alone reproduce every binary answer in this sample?"""
    sizes = np.array([int(t[:2]) for t in prompts])
    return all(np.unique(pred[sizes == size]).size == 1 for size in np.unique(sizes))


@torch.no_grad()
def evaluate(model, texts, targets, prompts, answers, families):
    fit_logits = torch.cat([model(texts[i:i+16])[0][:, 48:50]
                            for i in range(0, len(texts), 16)])
    fitted = fit_logits.argmax(1)
    logits, trace = model(prompts)
    renamed = []
    for text in prompts:
        names = "ABCDEFGHIJKLM"[:int(text[:2])]
        renamed.append(text.translate(str.maketrans(names, names[1:] + names[0])))
    other, steps = model(renamed)
    if not torch.equal(logits, other) or any(not torch.equal(a["support"], b["support"])
                                             for a, b in zip(trace, steps, strict=True)):
        raise AssertionError("Renaming changed a logit or route")
    pred = logits[:, 48:50].argmax(1).numpy()
    if model.meeting_bias == 0:
        if (np.ptp(pred.reshape(-1, 8), axis=1).any()
                or np.ptp(fitted.numpy().reshape(-1, 8), axis=1).any()):
            raise AssertionError("Tied inputs distinguished members of a matched pair")
    mixed = int(np.count_nonzero(np.ptp(pred[families], axis=1)))
    counts = dict(fit_correct=int((fitted == targets - 48).sum()), yes=int(pred.sum()), mixed=mixed)
    if model.match_gain is not None:
        ce = torch.nn.functional.cross_entropy(fit_logits, targets - 48).item()
        margin = (logits[:, 49] - logits[:, 48]).numpy()
        if not np.isfinite(ce) or not np.isfinite(margin).all():
            raise AssertionError("Nonfinite fitting loss or omitted margin")
        counts.update(fit_ce=ce, median_abs_margin=float(np.median(abs(margin))))
    return (pred == answers).astype(int), counts


def comparison(baseline, first_seed):
    rows, targets, held = grouped(joint_rows("train"))
    fit = [r for r, h in zip(rows, held) if not h]
    check = [r for r, h in zip(rows, held) if h]
    seeds = check_inputs(fit, check, range(first_seed, first_seed + 10))
    if [r["seed"] for r in baseline["runs"]] != seeds:
        raise ValueError("Expected the original paired seeds")
    metrics = Evaluation(fit, check)
    texts = [r["text"] for r in fit]
    prompts = [r["text"] for r in check]
    families = np.argsort(metrics.families).reshape(-1, 4)
    output = Path("runs/identity")
    output.mkdir(parents=True, exist_ok=True)
    hits = {name: {"true": [], "shuffled": []} for name in ("tied", "match")}
    runs = []
    for col, seed in enumerate(seeds, 1):
        cfg = Config(seed=seed)
        record = dict(seed=seed)
        for name, bias in (("tied", 0), ("match", 1)):
            record[name] = {}
            for arm, y in (("true", targets[:, 0]), ("shuffled", targets[:, col])):
                model = Decoder(cfg, initial_parameters(cfg), meeting_bias=bias)
                if arm == "true":
                    verify(model, texts[:16])
                train(model, texts, y[~held], binary_loss=True)
                correct, stats = evaluate(model, texts, y[~held], prompts, metrics.y, families)
                hits[name][arm].append(correct)
                record[name][arm] = stats
                if bias and arm == "true":
                    torch.save(model.state_dict(), output / f"{seed}.pt")
        runs.append(record)

    original = baseline["binary"]["scores"]["true"]["correct_bits"]
    controls = dict(tied=hits["tied"]["true"], original=[list(map(int, b)) for b in original])
    contrasts = {name: intervals(*pair_deltas(np.subtract(hits["match"]["true"], bits), check, metrics))
                 for name, bits in controls.items()}
    report = {name: transfer(outcomes, fit, check, metrics) for name, outcomes in hits.items()}
    return dict(runs=runs, **report, match_minus=contrasts)


if __name__ == "__main__":
    torch.set_num_threads(1)
    baseline = Path("runs/objective.json").read_bytes()
    if baseline != Path("examples/objective.json").read_bytes():
        raise ValueError("Reproduce the original objective report before comparing identity")
    data = json.loads(baseline)
    print(json.dumps(dict(energy=ENERGY, **comparison(data, 37),
                          repeat=comparison(data["repeat"], 47)), indent=2))
