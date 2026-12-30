"""Check shared meeting names and agreement across four training views (#14)."""
from collections import Counter, defaultdict
from hashlib import sha256
import json

import numpy as np

from power import joint_rows, resamples
from scheduling import exhaustive, family, feasible, named_splits, parse


def audit(rows, texts):
    graphs = defaultdict(set)
    ascending = total = 0
    for row, text in zip(rows, texts, strict=True):
        old = row["text"]
        n, edges = parse(text)
        mapping = set(zip(old[2:-1], text[2:-1], strict=True))
        if (old[:2] != text[:2] or len(old.encode()) != len(text.encode())
                or len(mapping) != n or len(set(text[2:-1])) != n or len(set(old[2:-1])) != n):
            raise ValueError("Expected a position-preserving bijection of all meeting names")
        if (family(n, edges) != row["family"] or feasible(n, edges) != row["label"]
                or exhaustive(n, edges) != row["label"]):
            raise ValueError("Family or label changed")
        graphs[row["family"]].add(frozenset(frozenset(e) for e in edges))
        ascending += sum(a < b for a, b in edges)
        total += len(edges)
    return dict(graphs_per_family=dict(Counter(map(len, graphs.values()))),
                duplicates=len(texts) - len(set(texts)), first_AB=sum(t[2:4] == "AB" for t in texts),
                ascending=ascending, conflicts=total,
                sha256=sha256("".join(t + "\n" for t in texts).encode()).hexdigest())


def shared_training(rows):
    split, views = next(named_splits(17, 4, joint=True))
    if split != "train" or [r for r, _ in views] != rows:
        raise ValueError("Generator replay differs from pinned training rows")
    anchors = {}
    shared, first = [], []
    for row, names in views:
        text = row["text"]
        anchor = anchors.setdefault(row["family"], names)
        shared.append(text.translate(str.maketrans(names, anchor)))
        order = "".join(dict.fromkeys(text[2:-1]))
        first.append(text.translate(str.maketrans(order, "".join(sorted(order)))))
    stats = dict(original=audit(rows, [r["text"] for r in rows]),
                 first=audit(rows, first), shared=audit(rows, shared))
    if stats["shared"]["graphs_per_family"] != {1: 334} or stats["shared"]["duplicates"]:
        raise ValueError("Expected one labeled graph and four distinct texts per family")
    return [dict(r, text=t) for r, t in zip(rows, shared, strict=True)], stats


def agreement(rows, correct):
    """Return descriptive counts, chance-corrected pair agreement and paired draws."""
    correct = np.asarray(correct)
    if correct.ndim != 2 or correct.shape[1] != len(rows) or not np.isin(correct, [0, 1]).all():
        raise ValueError("Expected a correctness bit per seed and prompt")
    pairs = [r["pair"] for r in rows]
    families = np.array([r["family"] for r in rows])
    if set(Counter(pairs).values()) != {8} or set(Counter(families).values()) != {4}:
        raise ValueError("Expected two quartets per pair")
    indices = np.lexsort((families, pairs)).reshape(-1, 2, 4)
    labels = np.array([r["label"] for r in rows])
    if (np.any(np.ptp(labels[indices], axis=2)) or
            np.any(families[indices] != families[indices[:, :, :1]])):
        raise ValueError("Expected each family to have one label in one pair")
    # A yes is either a correct 1 or an incorrect 0.
    yes = (correct == labels)[:, indices].sum(-1)
    minority = np.minimum(yes, 4 - yes)
    rates = yes.mean(axis=(1, 2)) / 4
    disagreement = (yes * (4 - yes)).sum(-1)  # of 12 view pairs per matched pair
    totals = yes.sum(-1)                       # of 8 answers per matched pair

    def kappa(s, p):
        index = s[:, :, None], p[:, None, :]
        rate = totals[index].mean(-1) / 8
        expected = (2 * rate * (1 - rate)).mean(1)
        if (expected == 0).any():
            raise ValueError("Chance-corrected agreement undefined for constant answers")
        return 1 - disagreement[index].mean((1, 2)) / (12 * expected)

    n, m = totals.shape
    value = kappa(np.arange(n)[None], np.arange(m)[None]).item()
    draws = kappa(*resamples(n, m))
    stats = dict(yes_pct=round(100 * rates.mean(), 3), mixed=int(np.count_nonzero(minority)),
                 minimum_changes=int(minority.sum()),
                 expected_mixed=round(2*m * (1 - rates**4 - (1-rates)**4).sum(), 3),
                 kappa=round(value, 4), crossed_ci95=np.quantile(draws, [.025, .975]).round(4).tolist())
    return stats, value, draws


if __name__ == "__main__":
    print(json.dumps(shared_training(joint_rows("train"))[1], indent=2))
