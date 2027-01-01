"""Do the same shuffled labels fit easily on other seeds or align with graph statistics?"""

import csv
from pathlib import Path

import numpy as np
import torch

from rtt import Config, initial_parameters
from rtt_train import Decoder
from rtt_train.crossed import COLUMNS, batches
from rtt_train.crossed_summary import grid, interval
from scheduling import adjacency, components, cycle4, features, parse, paths3


def counts(n, edges):
    """Counts of simple cycles by length and unordered pairs by finite distance."""
    adj = adjacency(n, edges)
    # Both batches contain 11- or 12-vertex graphs, padded through length 12.
    cycles = np.zeros(13, dtype=int)
    distance = np.zeros(13, dtype=int)
    for start in range(n):
        # Root at the smallest vertex. Count just one of the two directions.
        stack = [(start,)]
        while stack:
            path = stack.pop()
            for v in adj[path[-1]]:
                if v == start and len(path) >= 3 and path[1] < path[-1]:
                    cycles[len(path)] += 1
                if v > start and v not in path:
                    stack.append(path + (v,))
        seen = {start}
        frontier = {start}
        for d in range(1, n):
            frontier = {v for u in frontier for v in adj[u]} - seen
            if not frontier:
                break
            distance[d] += sum(v > start for v in frontier)
            seen = seen.union(frontier)
    return cycles, distance


def separation(x, y):
    """Squared distance between class centroids for each balanced column."""
    return (((2 * y.T - 1) @ np.asarray(x) / 32) ** 2).sum(1)


@torch.no_grad()
def scores(rows, y):
    cycles, distances, names = [], [], []
    matched = {}
    texts = [r["text"] for r in rows]
    for r in rows:
        t = r["text"]
        n, edges = parse(t)
        key = (n, features(n, edges), components(n, edges), paths3(n, edges), cycle4(n, edges))
        if matched.setdefault(r["pair"], key) != key:
            raise ValueError("Pair mismatch")
        a, d = counts(n, edges)
        if a[4] != key[-1] or bool(r["label"]) != (not a[1::2].any()):
            raise ValueError("Cycle check failed")
        cycles.append(a)
        distances.append(d)
        body = t[2:-1]
        names.append([int(j < len(body) and body[i] == body[j]) for j in range(24) for i in range(j)])
    for x in (cycles, distances):
        for family in {r["family"] for r in rows}:
            if len({tuple(v) for r, v in zip(rows, x) if r["family"] == family}) != 1:
                raise ValueError("Graph statistic changed across views")
    initial = []
    for seed in range(37, 57):
        cfg = Config(k=0, seed=seed)
        model = Decoder(cfg, initial_parameters(cfg), meeting_bias=1, match_gain=1)
        states = model(texts)[1][-1]["states"]
        query = states[torch.arange(64), [len(t) - 1 for t in texts]].numpy()
        initial.append(separation(query, y))
    return dict(
        cycles=separation(cycles, y),
        distances=separation(distances, y),
        positions=separation(names, y),
        initial=np.mean(initial, axis=0),
    ), np.stack(initial)


def estimate(d):
    return [round(x, 3) for x in interval(d.tolist())]


def compare(x, accuracy, cols):
    if np.ptp(x) == 0:
        return "constant"
    high = np.argsort(-x, kind="stable")[:3]
    low = np.argsort(x, kind="stable")[:3]
    gap = accuracy[:, high].mean(1) - accuracy[:, low].mean(1)
    return (
        round(float(np.corrcoef(x, accuracy.mean(0))[0, 1]), 3),
        cols[high].tolist(),
        cols[low].tolist(),
        estimate(gap),
    )


def main():
    torch.set_num_threads(1)
    data = grid()
    with Path("examples/shuffle-views.tsv").open() as f:
        records = list(csv.DictReader(f, delimiter="\t"))
    if [(r["batch"], int(r["seed"]), int(r["column"])) for r in records] != list(data):
        raise ValueError("Mismatched grid")
    for b, rows, y in batches():
        cols = np.array(COLUMNS[b][1:])
        arr = np.array(
            [
                [int(r[k]) for k in ("original", "rename", "order", "endpoints")]
                for r in records
                if r["batch"] == b
            ]
        ).reshape(20, -1, 4)
        hits = [int(r["hits600"]) for k, r in data.items() if k[0] == b]
        if not np.array_equal(arr[:, :, 0].ravel(), hits) or not (arr[:, :, 0] == arr[:, :, 1]).all():
            raise ValueError("Original or renaming check failed")
        accuracy = arr[:, 1:, 0] * 100 / 64
        seed = accuracy.mean(1).var() / accuracy.var()
        partition = accuracy.mean(0).var() / accuracy.var()
        print(
            b,
            "seed, partition, residual %",
            np.round(np.array([seed, partition, 1 - seed - partition]) * 100, 3),
        )
        print("split", compare(accuracy[:10].mean(0), accuracy[10:], cols))
        predictors, initial = scores(rows, y[:, cols])
        for name, x in predictors.items():
            print(name, compare(x, accuracy, cols), np.round(x, 9).tolist())
        high = (-initial).argsort(axis=1, kind="stable")[:, :3]
        low = initial.argsort(axis=1, kind="stable")[:, :3]
        for step in (150, 300, 600):
            z = (
                np.array([[int(data[b, s, c][f"hits{step}"]) for c in cols] for s in range(37, 57)])
                * 100
                / 64
            )
            # Rows are evaluation seeds, columns are seeds that supply the ranking.
            gaps = z[:, high].mean(2) - z[:, low].mean(2)
            own = gaps.diagonal()
            print("initial within seed", step, estimate(own))
        print("own less other seeds", round(float((own - (gaps.sum(1) - own) / 19).mean()), 3))
        groups = []
        for i in (accuracy.mean(0).argmax(), accuracy.mean(0).argmin()):
            runs = [data[b, s, cols[i]] for s in range(37, 57)]
            below = np.array([float(r["ce600"]) < 0.68 for r in runs])
            groups.append((below.mean(), accuracy[below, i].mean(), accuracy[~below, i].mean()))
            print(
                "extreme",
                cols[i],
                sum(r["first_below"] != "None" for r in runs),
                below.sum(),
                int((accuracy[:, i] == 100).sum()),
                arr[:, i + 1, :].mean(0) * 100 / 64,
            )
        (p, high, low), (q, high2, low2) = groups
        # Symmetric decomposition of the observed accuracy gap by final loss status.
        print("gap from final loss proportions", round(float((p - q) * (high + high2 - low - low2) / 2), 3))
        for label, a in (("truth", arr[:, 0, :]), ("shuffled", arr[:, 1:, :].mean(1))):
            print(
                label,
                "accuracy %",
                np.round(a.mean(0) * 100 / 64, 3),
                "losses",
                *[estimate((a[:, 0] - a[:, j]) * 100 / 64) for j in (2, 3)],
            )


if __name__ == "__main__":
    main()
