"""Compare two-answer and full-byte losses on the existing training partition."""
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
from rtt_train.paired import grouped, transfer
from rtt_train.validation import train


def comparison(first_seed):
    rows, targets, held = grouped(joint_rows("train"))
    fit = [r for r, omit in zip(rows, held) if not omit]
    check = [r for r, omit in zip(rows, held) if omit]
    seeds = check_inputs(fit, check, range(first_seed, first_seed + 10))
    metrics = Evaluation(fit, check)
    texts = [r["text"] for r in fit]
    prompts = [r["text"] for r in check]
    answers = torch.tensor(metrics.y)
    previous = json.loads(Path("examples/paired-training.json").read_text())
    output = Path("runs/objective")
    output.mkdir(parents=True, exist_ok=True)
    hits = {name: {"true": [], "shuffled": []} for name in ("full", "binary")}
    runs = []
    for col, seed in enumerate(seeds, 1):
        cfg = Config(seed=seed)
        record = dict(seed=seed)
        for name, outcomes in hits.items():
            record[name] = {}
            for arm, y in (("true", targets[:, 0]), ("shuffled", targets[:, col])):
                model = Decoder(cfg, initial_parameters(cfg))
                count = train(model, texts, y[~held], binary_loss=name == "binary")
                with torch.no_grad():
                    logits = model(prompts)[0]
                pred = logits.argmax(1)
                invalid = (pred != 48) & (pred != 49)
                binary = logits[:, 48:50].argmax(1)
                outcomes[arm].append((binary == answers).int().numpy())
                record[name][arm] = dict(fit_unrestricted=count, invalid=int(invalid.sum()),
                                         yes=int(binary.sum()))
                if name == "full" and first_seed == 37:
                    saved = previous["transfer"]["scores"][arm]["correct_bits"][col-1]
                    bits = "".join(map(str, (pred == answers + 48).int().tolist()))
                    if bits != saved or count != previous["runs"][col-1][arm + "_subset"]:
                        raise AssertionError(f"Full-byte baseline changed for {seed} {arm}")
                if name == "binary" and arm == "true":
                    torch.save(model.state_dict(), output / f"{seed}.pt")
        runs.append(record)

    true = np.subtract(hits["binary"]["true"], hits["full"]["true"])
    shuffled = np.subtract(hits["binary"]["shuffled"], hits["full"]["shuffled"])
    report = {name: transfer(outcomes, fit, check, metrics) for name, outcomes in hits.items()}
    return dict(runs=runs, **report,
                binary_minus_full=intervals(*pair_deltas(true, check, metrics)),
                label_interaction=intervals(*pair_deltas(true - shuffled, check, metrics)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(dict(energy=ENERGY, **comparison(37), repeat=comparison(47)), indent=2))
