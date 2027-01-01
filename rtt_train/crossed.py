"""Refit both original 64-prompt batches on the complete seed by partition grid."""
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from power import joint_rows
from probe import check_inputs
from rtt import Config, initial_parameters
from rtt_train import Decoder
from rtt_train.__main__ import verify
from rtt_train.fit_loss import fit
from rtt_train.paired import grouped


COLUMNS = {"first": (0, 1, 2, 3, 4, 5, 6, 8, 9, 10), "second": tuple(range(11))}


def batches():
    rows, targets, held = grouped(joint_rows("train"))
    fitting = [r for r, h in zip(rows, held) if not h]
    check_inputs(fitting[:64], fitting[64:128], range(37, 57))
    if len({r["family"] for r in fitting[:128]}) != 32:
        raise ValueError("Expected 32 disjoint families")
    y = targets[~held].numpy() - 48
    for batch, start in (("first", 0), ("second", 64)):
        labels = y[start:start+64]
        flips = (labels ^ labels[:, :1]).reshape(8, 8, 11)
        if not (flips == flips[:, :1]).all() or not (labels.sum(0) == 32).all():
            raise ValueError("Expected balanced whole-pair swaps")
        if batch == "first" and not np.array_equal(labels[:, 7], 1-labels[:, 2]):
            raise ValueError("Unexpected complement")
        cols = COLUMNS[batch]
        if len(set(map(tuple, (labels ^ labels[0]).T[list(cols)]))) != len(cols):
            raise ValueError("Repeated partition")
        yield batch, fitting[start:start+64], labels


def one(batch, seed, column, texts, targets):
    torch.set_num_threads(1)
    cfg = Config(k=0, seed=seed)
    model = Decoder(cfg, initial_parameters(cfg), meeting_bias=1, match_gain=1)
    verify(model, texts[:16])
    result = fit(model, texts, torch.tensor(targets)[:, column])
    torch.save(model.state_dict(), f"runs/crossed/{batch}-{seed}-{column}.pt")
    values = [result["measurements"][k][a] for k in (150, 300, 600) for a in ("correct", "fit_ce")]
    return batch, seed, column, result["first_below"], *values


if __name__ == "__main__":
    Path("runs/crossed").mkdir()
    jobs = [(b, s, c, [r["text"] for r in rows], y) for b, rows, y in batches()
            for s in range(37, 57) for c in COLUMNS[b]]
    print("batch\tseed\tcolumn\tfirst_below\thits150\tce150\thits300\tce300\thits600\tce600")
    with get_context("spawn").Pool(8) as pool:
        for record in pool.starmap(one, jobs, chunksize=1):
            print(*record, sep="\t")
