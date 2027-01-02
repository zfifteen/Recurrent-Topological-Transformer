"""Full-attention task gate. No sparse arms or scheduling inputs."""
import json
from itertools import islice
from multiprocessing import get_context
from time import process_time

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from retrieval import batches, DEVELOPMENT, GATE, LETTERS, path, TRAIN
from rtt import Config, initial_parameters
from rtt_train import Decoder
from rtt_train.__main__ import verify


def model_for(seed, width):
    cfg = Config(width=width, k=0, steps=4, gain=0, seed=seed)
    return Decoder(cfg, initial_parameters(cfg), meeting_bias=None)


def batch(rows):
    return [t for t, _ in rows], torch.tensor([LETTERS.index(a) for _, a in rows])


def update(model, optimizer, rows):
    texts, y = batch(rows)
    optimizer.zero_grad()
    loss = cross_entropy(model(texts)[0][:, 65:73], y)
    if not torch.isfinite(loss):
        raise ArithmeticError("Nonfinite training loss")
    loss.backward()
    optimizer.step()


def calibrate():
    torch.set_num_threads(1)
    for width in (32, 64):
        model = model_for(101, width)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        stream = batches(101, TRAIN)
        verify(model, [t for t, _ in next(batches(101, TRAIN))[:4]])
        start = process_time()
        for rows in islice(stream, 200):
            update(model, optimizer, rows)
        elapsed = process_time()-start
        print(width, elapsed, min(32000, int(225*200/elapsed/1000)*1000))


def evaluation(shapes):
    return list(islice(batches(7101 if shapes == DEVELOPMENT else 7201, shapes), 64))


def shortcuts(rows):
    counts = np.zeros((3, 3), dtype=int)
    for group in rows:
        for text, answer in group:
            walk = path(text)
            if walk[-1] != answer or len(set(walk)) != len(walk):
                raise ValueError("Invalid path")
            counts[len(walk)-2] += [1, walk[0] == answer, walk[1] == answer]
    return counts.tolist()


@torch.no_grad()
def score(model, rows):
    hits = np.zeros(3, dtype=int)
    for group in rows:
        texts, y = batch(group)
        logits = model(texts)[0][:, 65:73]
        if not torch.isfinite(logits).all():
            raise ArithmeticError("Nonfinite evaluation logits")
        correct = (logits.argmax(1) == y).numpy()
        for t, ok in zip(texts, correct):
            hits[int(t[17])-1] += int(ok)
    return hits.tolist()


def fit(seed, width, rate, steps, shapes):
    start = process_time()
    torch.set_num_threads(1)
    model = model_for(seed, width)
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)
    stream = batches(seed, TRAIN)
    verify(model, [t for t, _ in next(batches(seed, TRAIN))[:4]])
    rows = evaluation(shapes)
    measurements = {}
    record = dict(seed=seed, width=width, rate=rate, steps=steps, hits=measurements)
    for step in range(1, steps+1):
        if process_time()-start >= 365:
            record["failure"] = "CPU limit"
            break
        try:
            update(model, optimizer, next(stream))
            if step == steps or (shapes == DEVELOPMENT and step == steps//2):
                measurements[step] = score(model, rows)
        except ArithmeticError as error:
            record["failure"] = str(error)
            break
    record["completed"] = step - int("failure" in record)
    record["cpu_seconds"] = round(process_time()-start, 3)
    return record


def run(jobs):
    with get_context("spawn").Pool(4) as pool:
        results = pool.starmap(fit, jobs, chunksize=1)
    print(json.dumps(dict(baselines=shortcuts(evaluation(jobs[0][-1])), runs=results),
                     indent=2, allow_nan=False))


def develop():
    run([(seed, width, rate, steps, DEVELOPMENT)
         for width, steps in ((32, 32000), (64, 22000))
         for rate in (.001, .003) for seed in (101, 102)])


def choose(results):
    pairs = {}
    for r in results["runs"]:
        for step, hits in r["hits"].items():
            recipe = (int(step), r["width"], r["rate"])
            pairs.setdefault(recipe, {})[r["seed"]] = hits
    complete = {key: np.sum(list(values.values()), axis=0) for key, values in pairs.items()
                if set(values) == {101, 102}}
    return min(complete, key=lambda k: (-complete[k][2], -complete[k][1], *k))


FROZEN = (32000, 32, .001)


if __name__ == "__main__":
    steps, width, rate = FROZEN
    run([(s, width, rate, steps, GATE) for s in range(201, 211)])
