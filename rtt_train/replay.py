"""Recheck the original trained checkpoints with matched self-attention and two readouts."""
import json
from pathlib import Path

import numpy as np
import torch

from evaluation import Evaluation, donors
from power import intervals, joint_data, pair_deltas
from reporting import ENERGY
from rtt import Config, initial_parameters
from rtt_train import Decoder
from rtt_train.__main__ import diagnostics


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    train, validation = joint_data()
    metrics = Evaluation(train, validation)
    texts = [r["text"] for r in validation]
    answers = torch.tensor(metrics.y + 48)
    ids = donors(validation)
    original = json.loads(Path("examples/trained-routing.json").read_text())
    if ids != original["donors"]:
        raise AssertionError("Replay donors changed")
    runs = []
    hits = {key: [] for key in ("adaptive", "replay", "mass_replay")}
    restricted = {key: [] for key in hits}
    for i, seed in enumerate(range(37, 47)):
        cfg = Config(seed=seed)
        model = Decoder(cfg, initial_parameters(cfg))
        record = dict(seed=seed)
        for stage in ("before", "after"):
            if stage == "after":
                model.load_state_dict(torch.load(f"runs/trained/{seed}.pt", weights_only=True))
            adaptive, trace = model(texts)
            masks = [t["support"][ids] for t in trace]
            mass = [t["self_mass"] for t in trace]
            matched, steps = model(texts, replay=masks, self_mass=mass)
            if any(not torch.equal(t["self_mass"], m) for t, m in zip(steps, mass)):
                raise AssertionError("Adaptive self mass changed")
            audit = diagnostics(model, texts, answers, matched, steps, replay=masks, self_mass=mass)
            del audit["correct_ids"]
            plain = original["runs"][i][stage]["replay"]
            for key in ("constraint_coverage", "off_path_letters", "odd_ids", "turnover"):
                if audit[key] != plain[key]:
                    raise AssertionError(f"Replayed paths changed at {key}")
            record[stage] = audit

        replay = model(texts, replay=masks)[0]
        record["invalid"] = {}
        for mode, logits in (("adaptive", adaptive), ("replay", replay), ("mass_replay", matched)):
            pred = logits.argmax(1)
            binary = logits[:, 48:50].argmax(1) + 48
            invalid = pred[(pred != 48) & (pred != 49)]
            if invalid.any():
                raise AssertionError("Unexpected invalid byte other than NUL")
            record["invalid"][mode] = len(invalid)
            hits[mode].append((pred == answers).int().numpy())
            restricted[mode].append((binary == answers).int().numpy())
        runs.append(record)

    contrasts = {}
    scores = {}
    for name, outcomes in (("unrestricted", hits), ("binary", restricted)):
        scores[name] = {}
        contrasts[name] = {}
        for mode, correct in outcomes.items():
            bits = ["".join(map(str, row)) for row in correct]
            if name == "unrestricted" and mode != "mass_replay":
                if bits != original["scores"][mode]["correct_bits"]:
                    raise AssertionError(f"Original {mode} predictions changed")
            scores[name][mode] = dict(**metrics.score(correct), correct_bits=bits)
            if mode != "adaptive":
                diff = np.subtract(outcomes["adaptive"], correct)
                contrasts[name][mode] = intervals(*pair_deltas(diff, validation, metrics))
    print(json.dumps(dict(energy=ENERGY, scores=scores, adaptive_minus=contrasts, runs=runs), indent=2))


if __name__ == "__main__":
    main()
