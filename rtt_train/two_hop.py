"""Two-hop study, prespecified in docs/two-hop.md."""
import csv
from hashlib import sha256
from pathlib import Path
from random import Random
from time import process_time

import torch
from torch.nn.functional import cross_entropy

from rtt import Config, initial_parameters
from rtt_train import Decoder
from rtt_train.retrieve import batch
from rtt_train.retrieval_diagnostic import check, hop_rows, written_panel

ROOT = Path("runs/two-hop")
SEEDS = range(301, 311)
STEPS = range(8000, 64001, 8000)


def panel():
    _, previous = written_panel()
    data, reserved = written_panel(7303, previous)
    return [(t, a) for t, a in data if t[17] != "3"], reserved


def stream(seed, reserved):
    one, two = (hop_rows(seed, h, reserved) for h in (1, 2))
    rng = Random(seed)
    while True:
        rows = [next(source) for source in (one, two) for _ in range(24)]
        rng.shuffle(rows)
        yield rows


def dense(seed):
    cfg = Config(width=32, steps=4, seed=seed, k=0, gain=0)
    return Decoder(cfg, initial_parameters(cfg), meeting_bias=None)


def update(model, optimizer, rows, writer, step, digest, policy):
    texts, y = batch(rows)
    digest.update("".join(t+a for t, a in rows).encode("ascii"))
    optimizer.zero_grad()
    logits = model(texts, **policy)[0][:, 65:73]
    loss = cross_entropy(logits, y)
    if not torch.isfinite(loss):
        raise ArithmeticError("Nonfinite loss")
    loss.backward()
    optimizer.step()
    losses = cross_entropy(logits.detach(), y, reduction="none").tolist()
    sums = [0., 0.]
    for t, value in zip(texts, losses):
        sums[int(t[17])-1] += value
    writer.writerow([step, sums[0]/24, sums[1]/24])


@torch.no_grad()
def score(model, data, file, policy):
    hits = [0, 0]
    with file.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["prompt", "answer", "prediction"])
        for i in range(0, len(data), 48):
            rows = data[i:i+48]
            texts, _ = batch(rows)
            logits = model(texts, **policy)[0][:, 65:73]
            if not torch.isfinite(logits).all():
                raise ArithmeticError("Nonfinite logits")
            for (t, a), p in zip(rows, logits.argmax(1).tolist()):
                guess = chr(65+p)
                hits[int(t[17])-1] += guess == a
                writer.writerow([t, a, guess])
    return hits


def train(seed, directory, model, policy, data, reserved, limit):
    directory.mkdir(parents=True, exist_ok=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    samples = stream(seed, reserved)
    check(model, data[:4])
    digest = sha256()
    with (directory/"loss.csv").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["update", "one", "two"])
        for step in range(1, 64001):
            if process_time() >= limit:
                raise TimeoutError("Fit CPU budget")
            update(model, optimizer, next(samples), writer, step, digest, policy)
            if step in STEPS:
                f.flush()
                torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                seed=seed, step=step, data_sha256=digest.hexdigest()),
                           directory / f"{step}.pt")
                hits = score(model, data, directory / f"{step}.csv", policy)
                print(directory.name, step, hits, round(process_time(), 3), flush=True)


def gate(seed):
    if seed not in SEEDS:
        raise ValueError(seed)
    torch.set_num_threads(1)
    train(seed, ROOT / f"full-{seed}", dense(seed), {}, *panel(), 590)
