"""Does the 64-prompt true-label fitting advantage repeat on disjoint pairs?"""
import json
from math import isfinite
from multiprocessing import get_context
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from power import joint_rows
from probe import check_inputs
from reporting import ENERGY
from rtt import Config, initial_parameters
from rtt_train import Decoder
from rtt_train.__main__ import verify
from rtt_train.paired import grouped, training_summary


LIMIT = 0.68


def fit(model, texts, y):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    first, measurements = None, {}
    # The forward pass for update i+1 measures the result of exactly i updates.
    for step in range(601):
        optimizer.zero_grad()
        logits = model(texts)[0][:, 48:50]
        loss = cross_entropy(logits, y)
        ce = loss.item()
        if not isfinite(ce):
            raise ArithmeticError("Nonfinite fitting loss")
        if first is None and ce < LIMIT:
            first = step
        if step in (150, 300, 600):
            measurements[step] = dict(fit_ce=ce, correct=int((logits.argmax(1) == y).sum()))
        if step < 600:
            loss.backward()
            optimizer.step()
    return dict(first_below=first, measurements=measurements)


def run(batch, seed, rows, targets):
    torch.set_num_threads(1)
    cfg = Config(k=0, seed=seed)
    texts = [row["text"] for row in rows]
    y = torch.tensor(targets)
    column = 1 + (seed - 37) % 10
    flips = (y[:, 0] != y[:, column]).reshape(8, 8)
    if (flips != flips[:, :1]).any():
        raise AssertionError("Permutation split a pair")
    switched = [r["pair"] for r, flip in zip(rows[::8], flips[:, 0], strict=True) if flip]
    record = dict(seed=seed, switched=switched)
    for arm, col in (("true", 0), ("shuffled", column)):
        model = Decoder(cfg, initial_parameters(cfg), meeting_bias=1, match_gain=1)
        if arm == "true":
            verify(model, texts[:16])
        record[arm] = fit(model, texts, y[:, col])
        if arm == "true":
            torch.save(model.state_dict(), f"runs/fit-loss/{batch}-{seed}.pt")
    return record


def summary(runs):
    counts = [{arm: r[arm]["measurements"][600]["correct"] for arm in ("true", "shuffled")}
              for r in runs]
    below = {arm: sum(r[arm]["measurements"][600]["fit_ce"] < LIMIT for r in runs)
             for arm in ("true", "shuffled")}
    return dict(runs=runs, final_below=below, true_minus_shuffled=training_summary(counts, 64))


if __name__ == "__main__":
    rows, targets, held = grouped(joint_rows("train"))
    fitting = [r for r, h in zip(rows, held) if not h]
    check_inputs(fitting[:64], fitting[64:128], range(37, 57))
    if len({r["family"] for r in fitting[:128]}) != 32:
        raise AssertionError("Expected 32 disjoint families")
    y = targets[~held].numpy() - 48
    Path("runs/fit-loss").mkdir(parents=True, exist_ok=True)
    jobs = [(batch, seed, fitting[i:i+64], y[i:i+64])
            for batch, i, seeds in (("first", 0, range(37, 47)), ("second", 64, range(47, 57)))
            for seed in seeds]
    jobs.append(("first", 47, fitting[:64], y[:64]))
    with get_context("spawn").Pool(4) as pool:
        runs = pool.starmap(run, jobs, chunksize=1)
    print(json.dumps(dict(energy=ENERGY, limit=LIMIT, first=summary(runs[:10]),
                          second=summary(runs[10:20]), first_seed47=runs[20]), indent=2))
