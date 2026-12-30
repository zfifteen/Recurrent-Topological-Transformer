"""Two epochs on joint training families, then a paired validation intervention."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from evaluation import Evaluation, donors
from power import intervals, joint_data, pair_deltas
from probe import permuted_labels
from reporting import ENERGY
from rtt import Config, initial_parameters
from rtt_train import Decoder
from rtt_train.__main__ import audit, verify


def train(model, texts, targets, *, binary_loss=False):
    """Fit the shared block and return unrestricted training hits for reproduction."""
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    batches = range(0, len(texts), 16)
    for epoch in range(2):
        for i, start in enumerate(batches):
            if epoch:
                optimizer.param_groups[0]["lr"] = 0.005 * ((len(batches) - i) / len(batches))
            optimizer.zero_grad()
            logits, _ = model(texts[start:start+16])
            y = targets[start:start+16]
            if binary_loss:
                logits, y = logits[:, 48:50], y - 48
            cross_entropy(logits, y).backward()
            optimizer.step()
    with torch.no_grad():
        logits = torch.cat([model(texts[i:i+16])[0] for i in batches])
    return int((logits.argmax(1) == targets).sum())


def main():
    torch.set_num_threads(1)
    rows, validation = joint_data()
    metrics = Evaluation(rows, validation)
    texts = [r["text"] for r in rows]
    targets = torch.tensor([ord(str(r["label"])) for r in rows])
    valid = [r["text"] for r in validation]
    answers = torch.tensor(metrics.y + ord("0"))
    ids = donors(validation)
    shuffled = torch.tensor(permuted_labels(rows)[:, :10].T + ord("0"))
    output = Path("runs/trained")
    output.mkdir(parents=True, exist_ok=True)
    runs = []
    outcomes = {k: [] for k in ("adaptive", "frozen", "replay", "shuffled")}
    for seed, null_targets in enumerate(shuffled, 37):
        cfg = Config(seed=seed)
        model = Decoder(cfg, initial_parameters(cfg))
        verify(model, texts[:16])
        before, _ = audit(model, valid, answers, ids)
        correct = train(model, texts, targets)
        path = output / f"{seed}.pt"
        torch.save(model.state_dict(), path)
        restored = Decoder(cfg, initial_parameters(cfg))
        restored.load_state_dict(torch.load(path, weights_only=True))
        with torch.no_grad():
            if not torch.equal(model(valid)[0], restored(valid)[0]):
                raise AssertionError("Reloaded validation logits changed")
        after, _ = audit(restored, valid, answers, ids)
        control = Decoder(cfg, initial_parameters(cfg))
        null_correct = train(control, texts, null_targets)
        with torch.no_grad():
            null = control(valid)[0].argmax(1) == answers
        outcomes["shuffled"].append(null.int().numpy())
        for mode, record in after.items():
            hits = np.zeros(len(valid), dtype=int)
            hits[record.pop("correct_ids")] = 1
            outcomes[mode].append(hits)
        runs.append(dict(seed=seed, train_correct=correct, shuffled_train_correct=null_correct,
                         before=before, after=after))
    scores = {}
    for mode, matrix in outcomes.items():
        hits = np.stack(matrix)
        scores[mode] = dict(**metrics.score(hits),
                            by_seed_pct=np.round(100 * (hits @ metrics.joint_weights), 3).tolist(),
                            correct_bits=["".join(map(str, v)) for v in hits])
    paired = {}
    for mode in ("frozen", "replay"):
        difference = np.subtract(outcomes["adaptive"], outcomes[mode])
        paired[mode] = intervals(*pair_deltas(difference, validation, metrics))
    print(json.dumps(dict(energy=ENERGY, scores=scores, adaptive_minus=paired,
                          donors=ids, runs=runs), indent=2))


if __name__ == "__main__":
    main()
