"""Pass the weight on earlier occurrences of a name into a dense message (#1)."""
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
from rtt_train.fit_loss import LIMIT
from rtt_train.identity import evaluate, size_only
from rtt_train.paired import grouped, transfer
from rtt_train.validation import train


@torch.no_grad()
def ablate(model, prompts, answers, correct):
    """Remove the direct message at the same true-label weights."""
    control = Decoder(model.cfg, initial_parameters(model.cfg), meeting_bias=1, match_gain=0)
    control.load_state_dict(model.state_dict())
    logits, active = model(prompts)
    off, disabled = control(prompts)
    if not logits.isfinite().all() or not off.isfinite().all():
        raise AssertionError("Nonfinite answer logits")
    pred = logits[:, 48:50].argmax(1).numpy()
    np.testing.assert_array_equal(pred == answers, correct)
    hits = (off[:, 48:50].argmax(1).numpy() == answers).astype(int)
    query = torch.arange(len(prompts)), torch.tensor([len(t) - 1 for t in prompts])
    repeats = [(i, j) for i, t in enumerate(prompts) for j, c in enumerate(t)
               if "A" <= c <= "M" and c in t[:j]]
    positions = tuple(zip(*repeats))
    mass, change = [], []
    for a, b in zip(active, disabled, strict=True):
        mass.append(a["match_mass"][positions].mean().item())
        delta = a["states"][query] - b["states"][query]
        change.append(delta.norm(dim=1).mean().item())
    if change[0] != 0:
        raise AssertionError("A simultaneous update changed the first question-mark state")
    return hits, dict(mean_match_mass=mass, mean_query_change=change,
                      corrected=int((correct > hits).sum()), lost=int((correct < hits).sum()))


def comparison(first_seed):
    rows, targets, held = grouped(joint_rows("train"))
    fit = [r for r, h in zip(rows, held) if not h]
    check = [r for r, h in zip(rows, held) if h]
    seeds = check_inputs(fit, check, range(first_seed, first_seed + 10))
    metrics = Evaluation(fit, check)
    texts = [r["text"] for r in fit]
    prompts = [r["text"] for r in check]
    families = np.argsort(metrics.families).reshape(-1, 4)
    output = Path("runs/match-mass")
    output.mkdir(parents=True, exist_ok=True)
    hits = {name: {"true": [], "shuffled": []} for name in ("zero", "direct")}
    runs, disabled = [], []
    for col, seed in enumerate(seeds, 1):
        cfg = Config(seed=seed, k=0)
        record = dict(seed=seed)
        for gain, name in enumerate(("zero", "direct")):
            record[name] = {}
            for arm, y in (("true", targets[:, 0]), ("shuffled", targets[:, col])):
                model = Decoder(cfg, initial_parameters(cfg), meeting_bias=1, match_gain=gain)
                if arm == "true":
                    verify(model, texts[:16])
                train(model, texts, y[~held], binary_loss=True)
                correct, counts = evaluate(model, texts, y[~held], prompts, metrics.y, families)
                pred = np.where(correct, metrics.y, 1 - metrics.y)
                counts["size_only"] = size_only(prompts, pred)
                counts["below_limit"] = counts["fit_ce"] < LIMIT
                record[name][arm] = counts
                hits[name][arm].append(correct)
                if arm == "true":
                    torch.save(model.state_dict(), output / f"{name}-{seed}.pt")
                    if gain:
                        off, record["ablation"] = ablate(model, prompts, metrics.y, correct)
                        disabled.append(off)
        runs.append(record)
    report = {name: transfer(outcomes, fit, check, metrics) for name, outcomes in hits.items()}
    direct = hits["direct"]["true"]
    return dict(runs=runs, **report,
                direct_minus_zero=intervals(*pair_deltas(np.subtract(direct, hits["zero"]["true"]), check, metrics)),
                direct_minus_disabled=intervals(*pair_deltas(np.subtract(direct, disabled), check, metrics)),
                disabled_bits=["".join(map(str, row)) for row in disabled])


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(dict(energy=ENERGY, **comparison(37), repeat=comparison(47)), indent=2))
