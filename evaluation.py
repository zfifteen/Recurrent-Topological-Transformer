"""Offline scheduling diagnostics. Only train and validation are needed."""
from collections import Counter, defaultdict
from fractions import Fraction

import numpy as np

from rtt import dependency_set
from scheduling import components, cycle4, family, feasible, parse, paths3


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


def visible_conflicts(text, supports):
    """Residual and selected paths, share of complete conflicts and odd-cycle flag."""
    n, edges = parse(text)
    seen = dependency_set(supports)
    if len(seen) != len(text):
        raise ValueError("Trace length differs from prompt")
    complete = seen[2:-1].reshape(-1, 2).all(axis=1)
    visible = [e for e, keep in zip(edges, complete, strict=True) if keep]
    return seen, len(visible) / len(edges) if edges else 1.0, not feasible(n, visible)


def access(text, trace):
    """Inspect selected paths from run(..., capture=True), including residuals."""
    if not trace or any(not {"support", "ordinary_norm", "triangle_norm"} <= t.keys()
                        for t in trace):
        raise ValueError("access requires a capture=True trace with supports and norms")
    seen, coverage, odd = visible_conflicts(text, [t["support"] for t in trace])
    return dict(reachable_bytes=int(seen.sum()), coverage=coverage, odd=odd,
                norms=[(t["ordinary_norm"], t["triangle_norm"]) for t in trace])


def access_summary(records, labels):
    """Aggregate complete seed blocks of records from access()."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or not len(labels) or not records or len(records) % len(labels):
        raise ValueError("Expected complete nonempty seed blocks")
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
    if len(a) != len(b) or len(a) != len(metrics.squares):
        raise ValueError("Witness rows must align across conditions")
    mask = np.array([x["odd"] and y["odd"] for x, y in zip(a, b)])
    return dict(rows=int(mask.sum()),
                by_cycle4={str(k): int((mask & (metrics.squares == k)).sum())
                           for k in np.unique(metrics.squares[mask])},
                left_correct=int(left["correct"][mask].sum()),
                right_correct=int(right["correct"][mask].sum()))


def balanced_cells(counts, labels):
    """One cell per class within each stratum containing both answers."""
    for k in np.unique(counts):
        group = counts == k
        if len(np.unique(labels[group])) == 2:
            for y in (0, 1):
                yield group & (labels == y)


def cell_accuracy(correct, cells):
    """Equal cell weights, retaining exact counts through any later interpolation."""
    rates = []
    for mask in cells:
        hits = correct[:, mask]
        rates.append(Fraction(hits.sum().item()) / hits.size)
    return sum(rates) / len(rates) if rates else None


def balanced_weights(counts, labels):
    """Equal weight per mixed square count, then equal weight per class."""
    weights = np.zeros(len(counts))
    for mask in balanced_cells(counts, labels):
        weights[mask] = 0.5 / mask.sum()
    return weights / weights.sum() if weights.sum() else weights


def one_edit_labels(train, validation):
    """Labels of all nearest training families at distance one, in either direction."""
    train_labels = {r["family"]: r["label"] for r in train}
    valid_ids = {r["family"] for r in validation}
    matches = {fid: set() for fid in sorted(valid_ids)}
    graphs = {r["family"]: r["text"] for r in train + validation}
    for fid, text in graphs.items():
        n, edges = parse(text)
        for i in range(len(edges)):
            neighbor = family(n, edges[:i] + edges[i+1:])
            if fid in train_labels and neighbor in valid_ids:
                matches[neighbor].add(train_labels[fid])
            elif fid in valid_ids and neighbor in train_labels:
                matches[fid].add(train_labels[neighbor])
    return matches


def local_features(rows):
    return np.array([(paths3(n, e), cycle4(n, e)) for n, e in
                     (parse(row["text"]) for row in rows)])


class Evaluation:
    def __init__(self, train, validation):
        training = {r["family"] for r in train}
        if training & {r["family"] for r in validation}:
            raise ValueError("Family overlap between training and validation")
        self.y = np.array([r["label"] for r in validation])
        self.train_local = local_features(train)
        self.validation_local = local_features(validation)
        self.train_counts = self.train_local[:, 1]
        counts = Counter(zip(self.train_counts, (r["label"] for r in train)))
        graphs = {r["family"]: parse(r["text"]) for r in validation}
        self.families = np.array([r["family"] for r in validation])
        self.neighbors = one_edit_labels(train, validation)
        near = np.array([bool(self.neighbors[f]) for f in self.families])
        multi = np.array([len(components(*graphs[f])) > 1 for f in self.families])
        self.groups = dict(one_edit=near, beyond_one_edit=~near,
                           connected=~multi, disconnected=multi)
        self.squares = self.validation_local[:, 1]
        self.weights = balanced_weights(self.squares, self.y)
        _, self.joint = np.unique(self.validation_local, axis=0, return_inverse=True)
        self.joint_weights = balanced_weights(self.joint, self.y)
        predicted = np.array([counts[k, 1] > counts[k, 0] for k in self.squares])
        self.shortcut = self.score(predicted == self.y)

    def stratum(self, correct, mask):
        sizes = [len(np.unique(self.families[mask & (self.y == y)])) for y in (0, 1)]
        result = dict(families=sum(sizes), infeasible_families=sizes[0], feasible_families=sizes[1])
        if min(sizes) and sum(sizes) >= 10:
            rates = [correct[:, mask & (self.y == y)].mean() for y in (0, 1)]
            result.update(raw_pct=round(float(correct[:, mask].mean()) * 100, 3),
                          class_balanced_pct=round(float(np.mean(rates)) * 100, 3))
        return result

    def score(self, correct):
        correct = np.atleast_2d(correct)

        def weighted(counts):
            # Preserve half-way cases such as 50.3125% across BLAS implementations.
            rate = cell_accuracy(correct, balanced_cells(counts, self.y))
            return float(round(100 * rate, 3)) if rate is not None else None

        return dict(raw_pct=round(float(correct.mean()) * 100, 3),
                    cycle4_balanced_pct=weighted(self.squares),
                    included_rows_per_seed=int((self.weights > 0).sum()),
                    joint_balanced_pct=weighted(self.joint),
                    joint_rows_per_seed=int((self.joint_weights > 0).sum()),
                    strata={key: self.stratum(correct, mask)
                            for key, mask in self.groups.items() if mask.any()})
