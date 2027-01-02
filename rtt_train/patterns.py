"""Inference only. See docs/fixed-weights.md for the fixed panel and decisions."""
import csv
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
from time import process_time

import numpy as np
import torch

from retrieval import LETTERS, path
from rtt import attention_scores, attention_weights, normalize, select_support
from rtt_train.two_hop import dense, panel

PASSING = (301, 303, 305, 307, 308, 309, 310)
RENAME = str.maketrans(LETTERS, LETTERS[1:] + LETTERS[0])


def donors(t):
    rotated = t[2:16] + t[:2] + t[16:]
    _, first, answer = path(t)
    slot = 2 * rotated[:16:2].index(first) + 1
    if rotated[slot] != answer or t[slot] == answer:
        raise ValueError("Invalid second target slot")
    return t.translate(RENAME), rotated, t[:17] + "1?", t[slot], first


def schedule():
    rng = Random(7304)
    masks = torch.zeros(4, 19, 19, dtype=torch.bool)
    for i in range(1, 19):
        keys = list(range(i))
        rng.shuffle(keys)
        for step in range(4):
            for j in range(min(5, i)):
                masks[step, i, keys[(5*step+j) % i]] = True
    return masks


def reference(model, text, logits, trace, *, attention=None, freeze=False, replay=None):
    """Recompute the first recipient independently from saved arrays."""
    p = {k: v.numpy() for k, v in model.state_dict().items()}
    x = p["embedding"][list(text.encode())] + .25*p["positions"][:len(text)]
    for i, layer in enumerate(trace):
        h = normalize(x)
        scores = attention_scores(h, p["q"], p["k"])
        if replay is not None:
            support = replay[i][0].numpy()
        elif not (freeze and i):
            support = select_support(scores, model.cfg.k)
        np.testing.assert_array_equal(layer["support"][0], support)
        weights = attention[i][0].numpy() if attention is not None else attention_weights(scores, support)
        np.testing.assert_allclose(layer["attention"][0], weights, atol=1e-9, rtol=0)
        x += .5 * ((weights @ (h @ p["v"])) @ p["o"])
        x += .5 * (np.tanh(normalize(x) @ p["up"]) @ p["down"])
        np.testing.assert_allclose(layer["states"][0], x, atol=1e-9, rtol=0)
    np.testing.assert_allclose(logits[0], x[-1] @ p["head"], atol=1e-9, rtol=0)


def evaluate(model, texts, **policy):
    if process_time() > 880:
        raise TimeoutError("Fixed-weight CPU budget")
    logits, trace = model(texts, **policy)
    if not logits.isfinite().all():
        raise ArithmeticError("Nonfinite logits")
    reference(model, texts[0], logits, trace, **policy)
    return logits, trace


def guesses(logits):
    return "".join(LETTERS[i] for i in logits[:, 65:73].argmax(1).tolist())


@torch.inference_mode()
def run(root):
    torch.set_num_threads(1)
    rows = [(t, a) for t, a in panel()[0] if t[17] == "2"]
    texts, answers = zip(*rows)
    renamed, reordered, one, moved, first = zip(*(donors(t) for t in texts))
    fixed = schedule()[:, None].expand(-1, len(rows), -1, -1)
    patterns = {}
    result = dict(answer="".join(answers), reordered="".join(moved), one="".join(first),
                  checkpoints={}, predictions={})
    for seed in (*PASSING, 302, 304, 306):
        folder = root / f"full-{seed}"
        file = folder / "64000.pt"
        result["checkpoints"][seed] = sha256(file.read_bytes()).hexdigest()
        state = torch.load(file, weights_only=True, map_location="cpu")
        if (state["seed"], state["step"]) != (seed, 64000):
            raise ValueError("Checkpoint identity")
        model = dense(seed).eval().requires_grad_(False)
        model.load_state_dict(state["model"])
        logits, trace = evaluate(model, texts)
        native = [layer["attention"] for layer in trace]
        copied, replay = evaluate(model, texts, attention=native)
        torch.testing.assert_close(copied, logits, atol=0, rtol=0)
        for x, y in zip(trace, replay):
            torch.testing.assert_close(x["states"], y["states"], atol=0, rtol=0)
        pred = result["predictions"][seed] = {"own": guesses(logits)}
        with (folder / "64000.csv").open() as f:
            archived = [(r["prompt"], r["answer"], r["prediction"])
                        for r in csv.DictReader(f) if r["prompt"][17] == "2"]
        if archived != list(zip(texts, answers, pred["own"])) or len(archived) != 1280:
            raise ValueError("Panel or original predictions changed")

        if seed in PASSING:
            patterns[seed] = native
            mean = [w.mean(0).expand_as(w) for w in native]
            pred["frozen"] = guesses(evaluate(model, texts, attention=native[:1]*4)[0])
            pred["average"] = guesses(evaluate(model, texts, attention=mean)[0])
            for name, donor in (("renamed", renamed), ("reordered", reordered), ("one", one)):
                _, source = evaluate(model, donor)
                weights = [layer["attention"] for layer in source]
                pred[name] = guesses(evaluate(model, texts, attention=weights)[0])
            for k in (1, 2, 3, 5):
                model.cfg = replace(model.cfg, k=k)
                pred[f"top{k}"] = guesses(evaluate(model, texts)[0])
            pred["frozen5"] = guesses(evaluate(model, texts, freeze=True)[0])
            pred["schedule5"] = guesses(evaluate(model, texts, replay=fixed)[0])
        else:
            for donor, weights in patterns.items():
                pred[str(donor)] = guesses(evaluate(model, texts, attention=weights)[0])
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, state["model"][name], atol=0, rtol=0)
        print(seed, round(process_time(), 3), flush=True)
    return result


if __name__ == "__main__":
    with Path("runs/patterns.json").open("x") as f:
        json.dump(run(Path(sys.argv[1])), f, indent=2)
        f.write("\n")
