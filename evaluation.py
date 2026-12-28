"""Offline scheduling diagnostics. Only train and validation are needed."""
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from rtt import dependency_set
from scheduling import components, cycle4, family, feasible, parse


def donors(rows):
    """Rotate families within byte length. Return split-local zero-based row IDs."""
    groups = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(rows):
        groups[len(row["text"].encode())][row["family"]].append(i)
    ids = [None] * len(rows)
    rng = np.random.default_rng(1702)
    for group in groups.values():
        blocks = list(group.values())
        if len(blocks) < 2 or len(set(map(len, blocks))) != 1:
            raise ValueError("Replay needs equally represented distinct families per length")
        rng.shuffle(blocks)
        for source, target in zip(blocks, blocks[1:] + blocks[:1]):
            for i, j in zip(source, target):
                ids[i] = j
    return ids


def access(text, trace):
    """Inspect complete constraint pairs and residuals from a capture=True trace."""
    required = ("support", "ordinary_norm", "triangle_norm")
    for step in trace:
        if any(field not in step for field in required):
            raise ValueError("access() needs a capture=True trace (support and norms per step)")
    n, edges = parse(text)
    seen = dependency_set([t["support"] for t in trace])
    complete = seen[2:-1].reshape(-1, 2).all(axis=1)
    visible = [e for e, keep in zip(edges, complete) if keep]
    return dict(reachable_bytes=int(seen.sum()),
                coverage=len(visible) / len(edges) if edges else 1.0,
                odd=not feasible(n, visible),
                norms=[(t["ordinary_norm"], t["triangle_norm"]) for t in trace])


def access_summary(records, labels):
    ordinary, triangle = np.array([r["norms"] for r in records]).sum(axis=0).T
    return dict(constraint_coverage=round(float(np.mean([r["coverage"] for r in records])), 6),
                mean_reachable_bytes=round(float(np.mean([r["reachable_bytes"] for r in records])), 3),
                certifiable_infeasible=sum(r["odd"] for r in records),
                infeasible=int((labels == 0).sum()) * (len(records) // len(labels)),
                triangle_ratio=[round(float(t / m), 6) if m else None
                                for t, m in zip(triangle, ordinary)])


def common_witness(left, right, metrics):
    """Descriptive accuracy only on rows with an odd-cycle witness in both runs."""
    a, b = left["access"], right["access"]
    mask = np.array([x["odd"] and y["odd"] for x, y in zip(a, b)])
    return dict(rows=int(mask.sum()),
                by_cycle4={str(k): int((mask & (metrics.squares == k)).sum())
                           for k in np.unique(metrics.squares[mask])},
                left_correct=int(left["correct"][mask].sum()),
                right_correct=int(right["correct"][mask].sum()))


def deletion_bucket(n, edges, training):
    """Minimum deletions from this fixed-size graph to training, capped at two."""
    for d in range(1, min(2, len(edges)) + 1):
        for keep in combinations(edges, len(edges) - d):
            if family(n, keep) in training:
                return str(d)
    return "no_match_within_two"


def balanced_weights(counts, labels):
    """Equal weight per mixed square count, then equal weight per class."""
    weights = np.zeros(len(counts))
    for k in np.unique(counts):
        group = counts == k
        if len(np.unique(labels[group])) == 2:
            for y in (0, 1):
                mask = group & (labels == y)
                weights[mask] = 0.5 / mask.sum()
    return weights / weights.sum() if weights.sum() else weights


class Evaluation:
    def __init__(self, train, validation):
        training = {r["family"] for r in train}
        if training & {r["family"] for r in validation}:
            raise ValueError("Family overlap between training and validation")
        self.y = np.array([r["label"] for r in validation])
        self.train_counts = np.array([cycle4(*parse(r["text"])) for r in train])
        counts = Counter(zip(self.train_counts, (r["label"] for r in train)))
        graphs = {r["family"]: parse(r["text"]) for r in validation}
        distance = {fid: deletion_bucket(n, e, training) for fid, (n, e) in graphs.items()}
        self.groups = {}
        self.families = np.array([r["family"] for r in validation])
        for bucket in sorted(set(distance.values())):
            self.groups["deletions_" + bucket] = np.array([distance[f] == bucket for f in self.families])
        multi = np.array([len(components(*graphs[f])) > 1 for f in self.families])
        self.groups.update(connected=~multi, disconnected=multi)
        squares = np.array([cycle4(*graphs[f]) for f in self.families])
        self.squares = squares
        self.weights = balanced_weights(squares, self.y)
        predicted = np.array([counts[k, 1] > counts[k, 0] for k in squares])
        self.shortcut = self.score(predicted == self.y)

    def score(self, correct):
        correct = np.atleast_2d(correct)
        return dict(raw_pct=round(float(correct.mean()) * 100, 3),
                    cycle4_balanced_pct=round(float((correct @ self.weights).mean()) * 100, 3)
                    if self.weights.any() else None,
                    included_rows_per_seed=int((self.weights > 0).sum()),
                    strata={key: dict(families=len(np.unique(self.families[mask])),
                                      raw_pct=round(float(correct[:, mask].mean()) * 100, 3))
                            for key, mask in self.groups.items() if mask.any()})
