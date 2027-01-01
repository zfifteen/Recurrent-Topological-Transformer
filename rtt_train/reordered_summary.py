"""Compare both training orders and test shuffle rankings on the second ten seeds."""
import csv
from pathlib import Path

import numpy as np

from rtt_train.crossed import COLUMNS
from rtt_train.crossed_summary import grid, interval


def ranking(train, test):
    """Rank on the first ten seed rows. Evaluate on the other ten."""
    x = train[:10].mean(0)
    high = np.argsort(-x, kind="stable")[:3]
    low = np.argsort(x, kind="stable")[:3]
    return test[10:, high].mean(1) - test[10:, low].mean(1)


def main():
    data = grid()
    with Path("examples/shuffle-views.tsv").open() as f:
        old = list(csv.DictReader(f, delimiter="\t"))
    with Path("examples/reordered.tsv").open() as f:
        new = list(csv.DictReader(f, delimiter="\t"))
    for rows in (old, new):
        if [(r["batch"], int(r["seed"]), int(r["column"])) for r in rows] != list(data):
            raise ValueError("Unpaired seed or partition")
    if any(r["original"] != base["hits600"] for r, base in zip(old, data.values())):
        raise ValueError("Original hits do not match")

    for b, cols in COLUMNS.items():
        # Training/scoring orders: original/original, original/reversed,
        # reversed/original, reversed/reversed. Column zero is truth.
        hits = [[int(o["original"]), int(o["order"]), int(n["original"]), int(n["hits600"])]
                for o, n in zip(old, new) if o["batch"] == b]
        scores = np.array(hits).reshape(20, len(cols), 4) * 100 / 64
        if not np.all((0 <= scores) & (scores <= 100)):
            raise ValueError("Invalid hit count")
        print(b, "OO OR RO RR")
        true, shuffled = scores[:, 0, :], scores[:, 1:, :].mean(1)
        for label, x in (("true", true), ("shuffled", shuffled)):
            print(label, x.mean(0).round(4))
            for i, j in ((0, 1), (3, 2), (3, 0)):
                print(i, "minus", j, interval((x[:, i]-x[:, j]).tolist()))
        print("true minus shuffled after reversal", interval((true[:, 3]-shuffled[:, 3]).tolist()))
        for table in (data.values(), new):
            print("final below 0.68", [sum(float(r["ce600"]) < .68 for r in table
                                          if r["batch"] == b and (r["column"] == "0") == is_true)
                                      for is_true in (True, False)])
        a, z = scores[:, 1:, 0], scores[:, 1:, 3]
        aa, az = ranking(a, a), ranking(a, z)
        za, zz = ranking(z, a), ranking(z, z)
        same, cross = (aa + zz)/2, (az + za)/2
        for label, gaps in (("AA", aa), ("AZ", az), ("ZA", za), ("ZZ", zz),
                            ("same", same), ("cross", cross), ("excess", same-cross)):
            print(label, interval(gaps.tolist()))
        print("mean absolute change, truth and shuffled",
              np.abs(true[:, 3] - true[:, 0]).mean(), np.abs(z-a).mean())
        print("column correlation", np.corrcoef(a.mean(0), z.mean(0))[0, 1])
        for c, orig, rev in zip(cols[1:], a.mean(0), z.mean(0)):
            print("column", c, orig, rev)


if __name__ == "__main__":
    main()
