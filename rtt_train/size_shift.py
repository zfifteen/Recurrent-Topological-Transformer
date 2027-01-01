"""How many same-name message flips does a size-specific logit shift explain?"""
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


@torch.no_grad()
def comparison(group, fit, check, metrics):
    texts = [r["text"] for r in fit]
    prompts = [r["text"] for r in check]
    sizes = np.array([int(t[:2]) for t in texts])
    batches = [texts[j:j+16] for j in range(0, len(texts), 16)]
    runs, agreement, accuracy, original = [], [], [], []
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
        shifted = disabled + [offsets[int(t[:2])] for t in prompts]
        same = (active > 0) == (disabled > 0)
        matched = (active > 0) == (shifted > 0)
        true, base, approx = [(v > 0) == metrics.y for v in (active, disabled, shifted)]
        reference = group["direct"]["scores"]["true"]["correct_bits"][i]
        for hits, bits in ((true, reference), (base, group["disabled_bits"][i])):
            if "".join(map(str, hits.astype(int))) != bits:
                raise AssertionError("Checkpoint answers changed")
        runs.append(dict(seed=seed, offsets=offsets, reproduced=int((~same & matched).sum()),
                         missed=int((~same & ~matched).sum()), introduced=int((same & ~matched).sum()),
                         shifted_bits="".join(map(str, approx.astype(int)))))
        original.append(~same)
        agreement.append(matched.astype(int) - same)
        accuracy.append(true.astype(int) - approx)
    return dict(runs=runs, original_disagreement_pct=metrics.score(original)["joint_balanced_pct"],
                agreement_gain=intervals(*pair_deltas(np.stack(agreement), check, metrics)),
                active_minus_shifted=intervals(*pair_deltas(np.stack(accuracy), check, metrics)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows, _, held = grouped(joint_rows("train"))
    fit = [r for r, h in zip(rows, held) if not h]
    check = [r for r, h in zip(rows, held) if h]
    metrics = Evaluation(fit, check)
    ref = json.loads(Path("examples/match-mass.json").read_bytes())
    print(json.dumps(dict(energy=ENERGY, **comparison(ref, fit, check, metrics),
                          repeat=comparison(ref["repeat"], fit, check, metrics)), indent=2))
