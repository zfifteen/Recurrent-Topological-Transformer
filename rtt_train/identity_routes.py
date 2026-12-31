"""Four-pass route interventions and a two-pass readout on the identity fits."""
import json
from pathlib import Path

import numpy as np
import torch

from evaluation import Evaluation, donors
from power import intervals, joint_rows, pair_deltas
from probe import check_inputs
from reporting import ENERGY
from rtt import Config, initial_parameters
from rtt_train import Decoder
from rtt_train.__main__ import diagnostics
from rtt_train.paired import grouped


@torch.no_grad()
def audit(model, texts, answers, ids):
    logits, steps = model(texts)
    masks = torch.stack([s["support"] for s in steps])
    last = torch.tensor([len(t) - 1 for t in texts])
    middle = steps[1]["states"][torch.arange(len(texts)), last] @ model.head
    hits = dict(early=(middle[:, 48:50].argmax(1) == answers).int().numpy())
    modes = dict(adaptive={}, frozen=dict(freeze=True), forced=dict(force_change=True),
                 replay=dict(replay=masks[:, ids]))
    report = {}
    for name, options in modes.items():
        if options:
            logits, steps = model(texts, **options)
        if name == "forced":
            routes = torch.stack([s["support"] for s in steps])
            changed = (routes[1:] != routes[:-1]).any(-1)
            pos = torch.arange(routes.size(-1))
            eligible = (pos > model.cfg.k) & (pos <= last[:, None])
            if not torch.equal(changed, eligible.expand_as(changed)):
                raise AssertionError("Forced route did not change exactly where possible")
            if not torch.equal(routes.sum(-1), masks.sum(-1)):
                raise AssertionError("Forced route changed the key budget")
        binary = logits[:, 48:50]
        record = diagnostics(model, texts, answers, binary, steps, **options)
        hits[name] = (binary.argmax(1) == answers).int().numpy()
        del record["correct_ids"]
        report[name] = record
    if (report["replay"]["off_path_changes"] or
            report["replay"]["constraint_coverage"] != report["adaptive"]["constraint_coverage"]):
        raise AssertionError("Unexpected donor coverage or off-path edit")
    for name in ("frozen", "forced", "replay"):
        common = sorted(set(report["adaptive"]["odd_ids"]) & set(report[name]["odd_ids"]))
        report[name]["common"] = dict(rows=len(common), adaptive=int(hits["adaptive"][common].sum()),
                                      control=int(hits[name][common].sum()))
    return report, hits


def comparison(baseline, check, metrics, ids):
    texts = [r["text"] for r in check]
    answers = torch.tensor(metrics.y)
    runs = []
    hits = {name: [] for name in ("adaptive", "frozen", "forced", "replay", "early")}
    expected = baseline["match"]["scores"]["true"]["correct_bits"]
    for run, bits in zip(baseline["runs"], expected, strict=True):
        cfg = Config(seed=run["seed"])
        model = Decoder(cfg, initial_parameters(cfg), meeting_bias=1)
        before, _ = audit(model, texts, answers, ids)
        model.load_state_dict(torch.load(f"runs/identity/{cfg.seed}.pt", weights_only=True))
        after, correct = audit(model, texts, answers, ids)
        if "".join(map(str, correct["adaptive"])) != bits:
            raise AssertionError("Checkpoint changed the adaptive answers")
        for name in hits:
            hits[name].append(correct[name])
        runs.append(dict(seed=cfg.seed, before=before, after=after))
    scores = {name: dict(**metrics.score(rows), correct_bits=["".join(map(str, b)) for b in rows])
              for name, rows in hits.items()}
    contrasts = {name: intervals(*pair_deltas(np.subtract(hits["adaptive"], rows), check, metrics))
                 for name, rows in hits.items() if name != "adaptive"}
    return dict(runs=runs, scores=scores, adaptive_minus=contrasts)


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = json.loads(Path("runs/identity.json").read_text())
    rows, _, held = grouped(joint_rows("train"))
    fit = [r for r, h in zip(rows, held) if not h]
    check = [r for r, h in zip(rows, held) if h]
    seeds = check_inputs(fit, check, range(37, 57))
    if [r["seed"] for r in data["runs"] + data["repeat"]["runs"]] != seeds:
        raise ValueError("Expected the original seed groups")
    metrics = Evaluation(fit, check)
    ids = donors(check)
    print(json.dumps(dict(energy=ENERGY, donors=ids, **comparison(data, check, metrics, ids),
                          repeat=comparison(data["repeat"], check, metrics, ids)), indent=2))
