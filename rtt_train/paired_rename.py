"""Two-hop paired-name gate. See docs/paired-rename.md."""
import csv
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

import torch
from torch.nn.functional import cross_entropy

from retrieval import LETTERS
from rtt_train.retrieval_diagnostic import check, hop_rows
from rtt_train.retrieve import batch
from rtt_train.two_hop import STEPS, dense, panel, score

ROOT = Path("runs/paired-rename")
SEEDS = range(401, 411)
SHIFTS = [str.maketrans(LETTERS, LETTERS[i:] + LETTERS[:i]) for i in range(8)]


def pairs(seed, reserved):
    streams = [hop_rows(seed, h, reserved) for h in (1, 2)]
    columns = torch.arange(8)
    while True:
        for shift in range(1, 8):
            offsets = ([shift]*8 + [4]*4)*2
            rows = [next(source) for source in streams for _ in range(12)]
            copies = [(t.translate(SHIFTS[i]), a.translate(SHIFTS[i]))
                      for (t, a), i in zip(rows, offsets)]
            yield rows + copies, (columns + torch.tensor(offsets)[:, None]) % 8


def consistency(logits, index):
    a, b = logits.chunk(2)
    b = b.gather(1, index)
    # Half the symmetric KL. Softmax normalizers cancel in the dot product.
    return .5 * ((a.softmax(1) - b.softmax(1)) * (a - b)).sum(1).mean()


def update(model, optimizer, sample, writer, step, digest, policy):
    rows, index = sample
    texts, y = batch(rows)
    digest.update("".join(t+a for t, a in rows).encode("ascii"))
    optimizer.zero_grad()
    logits = model(texts, **policy)[0][:, 65:73]
    ce = cross_entropy(logits, y, reduction="none")
    penalty = consistency(logits, index)
    loss = ce.mean() + penalty
    if not torch.isfinite(loss):
        raise ArithmeticError("Nonfinite loss")
    loss.backward()
    optimizer.step()
    one, two = ce.detach().view(2, 2, 12).mean((0, 2)).tolist()
    writer.writerow([step, one, two, penalty.item()])


def fit(seed, arm, model, policy, limit):
    torch.set_num_threads(1)
    start = perf_counter()
    directory = ROOT / f"{arm}-{seed}"
    directory.mkdir(parents=True, exist_ok=False)
    data, reserved = panel()
    samples = pairs(seed, reserved)
    check(model, data[:4])
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    digest = sha256()
    with (directory/"loss.csv").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["update", "one", "two", "symmetric_kl"])
        for step in range(1, 64001):
            if process_time() >= limit:
                raise TimeoutError("Fit CPU budget")
            update(model, optimizer, next(samples), writer, step, digest, policy)
            if step in STEPS:
                f.flush()
                hits = score(model, data, directory / f"{step}.csv", policy)
                state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                             arm=arm, seed=seed, step=step, data_sha256=digest.hexdigest(),
                             cpu=process_time(), wall=perf_counter()-start)
                torch.save(state, directory / f"{step}.pt")
                print(directory.name, step, hits, round(process_time(), 3),
                      round(perf_counter()-start, 3), flush=True)


def gate(seed):
    if seed not in SEEDS:
        raise ValueError(seed)
    fit(seed, "full", dense(seed), {}, 590)
