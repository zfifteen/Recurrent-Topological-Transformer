"""Hold source vertex names fixed across the four views of each training graph."""
import json
from pathlib import Path

import numpy as np
import torch

from evaluation import Evaluation
from naming import agreement, shared_training
from power import intervals, joint_rows, pair_deltas
from probe import check_inputs
from reporting import ENERGY
from rtt import Config, initial_parameters
from rtt_train import Decoder
from rtt_train.paired import grouped, transfer
from rtt_train.validation import train


@torch.no_grad()
def hits(model, prompts, answers):
    logits = model(prompts)[0]
    return (logits[:, 48:50].argmax(1) == answers).int().numpy()


def comparison(baseline, seeds, original, rows, targets, held):
    fit = [r for r, h in zip(rows, held) if not h]
    check = [r for r, h in zip(rows, held) if h]
    old = [r["text"] for r, h in zip(original, held) if h]
    seeds = check_inputs(fit, check, seeds)
    if [r["seed"] for r in baseline["runs"]] != seeds:
        raise ValueError("Expected paired initializations")
    metrics = Evaluation(fit, check)
    texts = [r["text"] for r in fit]
    prompts = [r["text"] for r in check]
    changed = np.array(old) != prompts
    answers = torch.tensor(metrics.y)
    scores = {}
    agreements = {}
    estimates = {}
    for loss in ("full", "binary"):
        for arm, record in baseline[loss]["scores"].items():
            name = loss + "_" + arm
            bits = np.array([list(map(int, b)) for b in record["correct_bits"]])
            if (bits == metrics.y).sum(1).tolist() != [r[loss][arm]["yes"] for r in baseline["runs"]]:
                raise AssertionError("Baseline yes counts changed")
            scores[name] = bits
            summary, value, draws = agreement(check, bits)
            agreements[name] = summary
            estimates[name] = value, draws

    output = Path("runs/shared")
    output.mkdir(parents=True, exist_ok=True)
    frozen, runs = [], []
    shared = {"true": [], "shuffled": []}
    for col, seed in enumerate(seeds, 1):
        cfg = Config(seed=seed)
        model = Decoder(cfg, initial_parameters(cfg))
        model.load_state_dict(torch.load(f"runs/objective/{seed}.pt", weights_only=True))
        previous = scores["binary_true"][col-1]
        np.testing.assert_array_equal(hits(model, old, answers), previous)
        current = hits(model, prompts, answers)
        np.testing.assert_array_equal(current[~changed], previous[~changed])
        frozen.append(current)
        record = dict(seed=seed, changed_rows=int(changed.sum()), flips=int((current != previous).sum()))
        for arm, y in (("true", targets[:, 0]), ("shuffled", targets[:, col])):
            model = Decoder(cfg, initial_parameters(cfg))
            record[arm] = train(model, texts, y[~held], binary_loss=True)
            shared[arm].append(hits(model, prompts, answers))
            if arm == "true":
                torch.save(model.state_dict(), output / f"{seed}.pt")
        runs.append(record)

    for arm, bits in (("fixed_weights", frozen), ("shared_true", shared["true"]),
                      ("shared_shuffled", shared["shuffled"])):
        summary, value, draws = agreement(check, bits)
        agreements[arm] = summary
        estimates[arm] = value, draws

    def change(left, right):
        a, x = estimates[left]
        b, y = estimates[right]
        return dict(delta=round(a-b, 4), crossed_ci95=np.quantile(x-y, [.025, .975]).round(4).tolist())

    def difference(delta):
        return intervals(*pair_deltas(delta, check, metrics))

    true = shared["true"] - scores["binary_true"]
    shuffled = shared["shuffled"] - scores["binary_shuffled"]
    return dict(runs=runs, shared=transfer(shared, fit, check, metrics),
                shared_minus_original=difference(true), label_interaction=difference(true-shuffled),
                fixed_weights=dict(**metrics.score(frozen),
                                   correct_bits=["".join(map(str, v)) for v in frozen],
                                   minus_original=difference(frozen - scores["binary_true"])),
                agreement=agreements,
                agreement_change=dict(true=change("shared_true", "binary_true"),
                                      shuffled=change("shared_shuffled", "binary_shuffled"),
                                      fixed_weights=change("fixed_weights", "binary_true"),
                                      original_labels=change("binary_true", "binary_shuffled"),
                                      shared_labels=change("shared_true", "shared_shuffled")))


if __name__ == "__main__":
    torch.set_num_threads(1)
    baseline = Path("runs/objective.json").read_bytes()
    if baseline != Path("examples/objective.json").read_bytes():
        raise ValueError("Reproduce the original objective report before comparing names")
    report = json.loads(baseline)
    train_rows = joint_rows("train")
    shared, audit = shared_training(train_rows)
    original, targets, held = grouped(train_rows)
    rows, labels, omit = grouped(shared)
    np.testing.assert_array_equal(held, omit)
    torch.testing.assert_close(targets, labels, rtol=0, atol=0)
    print(json.dumps(dict(energy=ENERGY, audit=audit,
                          **comparison(report, range(37, 47), original, rows, targets, held),
                          repeat=comparison(report["repeat"], range(47, 57), original, rows, targets, held)),
                     indent=2))
