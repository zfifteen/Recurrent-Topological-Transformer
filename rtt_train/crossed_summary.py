"""Recompute the paired estimates from examples/crossed.tsv without retraining."""
import csv
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from rtt_train.crossed import COLUMNS


def grid():
    with Path("examples/crossed.tsv").open() as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    expected = [(b, s, c) for b, cols in COLUMNS.items() for s in range(37, 57) for c in cols]
    if [(r["batch"], int(r["seed"]), int(r["column"])) for r in rows] != expected:
        raise ValueError("Expected one ordered row per batch, seed and partition")
    return dict(zip(expected, rows, strict=True))


def interval(d):
    critical = {10: 2.262157162854099, 18: 2.109815577833181, 20: 2.093024054408263}[len(d)]
    half = critical * stdev(d) / sqrt(len(d))
    return tuple(round(x, 5) for x in (mean(d), mean(d)-half, mean(d)+half))


if __name__ == "__main__":
    data = grid()
    contrasts = []
    for b, cols in COLUMNS.items():
        scores = {c: [100*int(data[b, s, c]["hits600"])/64 for s in range(37, 57)] for c in cols}
        controls = [mean(row) for row in zip(*(scores[c] for c in cols[1:]))]
        d = [x-y for x, y in zip(scores[0], controls)]
        contrasts.append(d)
        print(b, "true, shuffled, paired gap and 95% limits", mean(scores[0]), mean(controls), interval(d))
        print("without 37 and 47", interval([x for s, x in enumerate(d, 37) if s not in (37, 47)]))
        print("column, accuracy, below 0.68, gap after omission")
        for c in cols:
            below = sum(float(data[b, s, c]["ce600"]) < .68 for s in range(37, 57))
            rest = [mean(scores[j]) for j in cols[1:] if j != c]
            print(c, mean(scores[c]), below, mean(scores[0])-mean(rest))
    print("equal batches within seed", interval(list(map(mean, zip(*contrasts)))))
