"""How many same-name message flips does a constant logit shift explain?"""
import json
from pathlib import Path

import numpy as np
import torch

from evaluation import Evaluation
from power import intervals, joint_rows, pair_deltas
from reporting import ENERGY
from rtt import Config, initial_parameters
from rtt_train import Decoder
from rtt_train.paired import grouped


def margins(model, texts):
    logits = model(texts)[0]
    return (logits[:, 49] - logits[:, 48]).numpy()


def changes(active, disabled, shifted):
    """Partition binary answer changes using correctness on the same rows."""
    changed = active != disabled
    matched = active == shifted
    return dict(reproduced=int((changed & matched).sum()), missed=int((changed & ~matched).sum()),
                introduced=int((~changed & ~matched).sum()), shifted_bits="".join(map(str, shifted)))


@torch.no_grad()
def comparison(group, fit, check, metrics):
    texts = [r["text"] for r in fit]
    prompts = [r["text"] for r in check]
    sizes = np.array([int(t[:2]) for t in texts])
    batches = [texts[j:j+16] for j in range(0, len(texts), 16)]
    runs, outcomes = [], []
    for i, run in enumerate(group["runs"]):
        seed = run["seed"]
        cfg = Config(k=0, seed=seed)
        on = Decoder(cfg, initial_parameters(cfg), meeting_bias=1, match_gain=1)
        on.load_state_dict(torch.load(f"runs/match-mass/direct-{seed}.pt", weights_only=True))
        off = Decoder(cfg, initial_parameters(cfg), meeting_bias=1, match_gain=0)
        off.load_state_dict(on.state_dict())
        delta = np.concatenate([margins(on, batch) - margins(off, batch) for batch in batches])
        offsets = {n: float(delta[sizes == n].mean()) for n in (11, 12)}
        active, disabled = margins(on, prompts), margins(off, prompts)
        if not all(np.isfinite(v).all() for v in (delta, active, disabled)):
            raise AssertionError("Nonfinite margin")
        shift = np.array([offsets[int(t[:2])] for t in prompts])
        shifted = disabled + shift
        common = float(delta.mean())
        hits = np.stack([(v > 0) == metrics.y for v in (active, disabled, shifted, disabled + common)]).astype(int)
        reference = group["direct"]["scores"]["true"]["correct_bits"][i]
        for row, bits in zip(hits[:2], (reference, group["disabled_bits"][i]), strict=True):
            if "".join(map(str, row)) != bits:
                raise AssertionError("Checkpoint answers changed")
        direction = (active > 0).astype(int) - (disabled > 0).astype(int)
        runs.append(dict(seed=seed, offsets=offsets, **changes(*hits[:3]),
                         median_abs_disabled=float(np.median(abs(disabled))),
                         toward_offset=int((direction * shift > 0).sum()),
                         common=dict(offset=common, **changes(hits[0], hits[1], hits[3]))))
        outcomes.append(hits)
    active, disabled, by_size, common = np.stack(outcomes, axis=1)
    original = (active == disabled).astype(int)
    two = (active == by_size).astype(int)
    one = (active == common).astype(int)

    def paired(delta):
        return intervals(*pair_deltas(delta, check, metrics))

    return dict(runs=runs, original_disagreement_pct=metrics.score(1 - original)["joint_balanced_pct"],
                agreement_gain=paired(two - original), active_minus_shifted=paired(active - by_size),
                common_agreement_gain=paired(one - original), active_minus_common=paired(active - common),
                two_minus_one_agreement=paired(two - one))


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows, _, held = grouped(joint_rows("train"))
    fit = [r for r, h in zip(rows, held) if not h]
    check = [r for r, h in zip(rows, held) if h]
    metrics = Evaluation(fit, check)
    ref = json.loads(Path("examples/match-mass.json").read_bytes())
    print(json.dumps(dict(energy=ENERGY, **comparison(ref, fit, check, metrics),
                          repeat=comparison(ref["repeat"], fit, check, metrics)), indent=2))
