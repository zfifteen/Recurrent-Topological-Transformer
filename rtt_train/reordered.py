"""Train all 420 matched cells on reversed edge lists and score both orders."""
from multiprocessing import get_context
from pathlib import Path

import torch

from rtt import Config, initial_parameters
from rtt_train import Decoder
from rtt_train.__main__ import verify
from rtt_train.crossed import batches, COLUMNS
from rtt_train.fit_loss import fit
from rtt_train.shuffle_views import views
from scheduling import parse


def reverse(text):
    other = views(text)[2]
    n, edges = parse(text)
    if parse(other) != (n, edges[::-1]) or views(other)[2] != text:
        raise ValueError("Expected list reversal with unchanged oriented edges")
    return other


def one(batch, seed, column, texts, reversed_texts, targets):
    torch.set_num_threads(1)
    cfg = Config(k=0, seed=seed)
    model = Decoder(cfg, initial_parameters(cfg), meeting_bias=1, match_gain=1)
    verify(model, reversed_texts[:16])
    y = torch.tensor(targets)[:, column]
    result = fit(model, reversed_texts, y)
    with torch.no_grad():
        original = model(texts)[0][:, 48:50]
        hits = int((original.argmax(1) == y).sum())
    torch.save(model.state_dict(), f"runs/reordered/{batch}-{seed}-{column}.pt")
    values = [result["measurements"][k][a] for k in (150, 300, 600) for a in ("correct", "fit_ce")]
    return batch, seed, column, result["first_below"], *values, hits


if __name__ == "__main__":
    jobs = []
    for b, rows, y in batches():
        texts = [r["text"] for r in rows]
        changed = [reverse(t) for t in texts]
        jobs.extend((b, s, c, texts, changed, y) for s in range(37, 57) for c in COLUMNS[b])
    Path("runs/reordered").mkdir()
    print("batch\tseed\tcolumn\tfirst_below\thits150\tce150\thits300\tce300\thits600\tce600\toriginal")
    with get_context("spawn").Pool(8) as pool:
        for record in pool.starmap(one, jobs, chunksize=1):
            print(*record, sep="\t")
