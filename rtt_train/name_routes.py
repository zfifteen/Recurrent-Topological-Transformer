"""Intervene on support selection when meeting letters change (#1, #14)."""
import json
from pathlib import Path

import numpy as np
import torch

from evaluation import Evaluation, donors
from naming import shared_training
from power import intervals, joint_rows, pair_deltas
from probe import check_inputs
from reporting import ENERGY
from rtt import Config, initial_parameters
from rtt_train import Decoder
from rtt_train.__main__ import diagnostics
from rtt_train.paired import grouped


@torch.no_grad()
def intervene(model, old, texts, answers, ids):
    previous, source = model(old)
    adaptive, trace = model(texts)
    controls = dict(adaptive={}, original_masks=dict(replay=[s["support"] for s in source]),
                    frozen=dict(freeze=True), donor=dict(replay=[s["support"][ids] for s in trace]))
    correct = {}
    witnesses = {}
    report = {}
    for mode, options in controls.items():
        logits, steps = (adaptive, trace) if mode == "adaptive" else model(texts, **options)
        binary = logits[:, 48:50]
        stats = diagnostics(model, texts, answers, binary, steps, **options)
        correct[mode] = (binary.argmax(1) == answers).int().numpy()
        del stats["correct_ids"]
        witnesses[mode] = set(stats.pop("odd_ids"))
        stats["visible_odd"] = len(witnesses[mode])
        report[mode] = stats
    if report["donor"]["constraint_coverage"] != report["adaptive"]["constraint_coverage"]:
        raise AssertionError("Donor permutation changed average selected-path coverage")
    for mode in ("original_masks", "donor"):
        if report[mode]["off_path_changes"]:
            raise AssertionError("Fixed replay transmitted an off-path edit")
    for mode in ("original_masks", "frozen", "donor"):
        common = sorted(witnesses["adaptive"] & witnesses[mode])
        report[mode]["common"] = dict(rows=len(common), adaptive=int(correct["adaptive"][common].sum()),
                                      control=int(correct[mode][common].sum()))
    original = (previous[:, 48:50].argmax(1) == answers).int().numpy()
    return report, original, correct


def comparison(baseline, shared, old, fit, check, ids):
    metrics = Evaluation(fit, check)
    answers = torch.tensor(metrics.y)
    texts = [r["text"] for r in check]
    anchors = np.array(old) == texts
    hits = {name: [] for name in ("adaptive", "original_masks", "frozen", "donor")}
    stability, runs = [], []
    for i, run in enumerate(baseline["runs"]):
        seed = run["seed"]
        cfg = Config(seed=seed)
        model = Decoder(cfg, initial_parameters(cfg))
        before = intervene(model, old, texts, answers, ids)[0]
        model.load_state_dict(torch.load(f"runs/objective/{seed}.pt", weights_only=True))
        after, original, correct = intervene(model, old, texts, answers, ids)
        if ("".join(map(str, original)) != baseline["binary"]["scores"]["true"]["correct_bits"][i]
                or "".join(map(str, correct["adaptive"])) != shared["fixed_weights"]["correct_bits"][i]):
            raise AssertionError("Original or renamed adaptive answers changed")
        for mode in ("adaptive", "original_masks"):
            np.testing.assert_array_equal(correct[mode][anchors], original[anchors])
        adaptive = correct["adaptive"] != original
        kept = correct["original_masks"] != original
        stability.append(adaptive.astype(int) - kept.astype(int))
        runs.append(dict(seed=seed, prevented=int((adaptive & ~kept).sum()),
                         induced=int((kept & ~adaptive).sum()), persistent=int((adaptive & kept).sum()),
                         before=before, after=after))
        for mode in hits:
            hits[mode].append(correct[mode])

    scores = {mode: dict(**metrics.score(bits), correct_bits=["".join(map(str, b)) for b in bits])
              for mode, bits in hits.items()}
    paired = {mode: intervals(*pair_deltas(np.subtract(hits["adaptive"], bits), check, metrics))
              for mode, bits in hits.items() if mode != "adaptive"}
    return dict(runs=runs, scores=scores, adaptive_minus=paired,
                flip_reduction=intervals(*pair_deltas(np.stack(stability), check, metrics)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    baseline = json.loads(Path("examples/objective.json").read_text())
    shared = json.loads(Path("examples/shared.json").read_text())
    train_rows = joint_rows("train")
    rows, _, held = grouped(shared_training(train_rows)[0])
    fit = [r for r, h in zip(rows, held) if not h]
    check = [r for r, h in zip(rows, held) if h]
    check_inputs(fit, check, range(37, 57))
    old = [r["text"] for r, h in zip(grouped(train_rows)[0], held) if h]
    ids = donors(check)
    print(json.dumps(dict(energy=ENERGY, donors=ids,
                          **comparison(baseline, shared, old, fit, check, ids),
                          repeat=comparison(baseline["repeat"], shared["repeat"], old, fit, check, ids)),
                     indent=2))
