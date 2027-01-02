"""Count the saved development predictions without running any model."""
import csv
import json
from collections import Counter
from statistics import mean

from retrieval import LETTERS, TRAIN, path
from rtt_train.retrieval_diagnostic import ROOT, matched


def read(file):
    with file.open() as f:
        rows = list(csv.DictReader(f))
    data = {r["prompt"]: r["prediction"] for r in rows}
    if len(data) != len(rows) or any(path(r["prompt"])[-1] != r["answer"]
                                     or r["prediction"] not in LETTERS for r in rows):
        raise ValueError(file)
    return data


def shape(t):
    links = dict(zip(t[:16:2], t[1:16:2]))
    sizes = []
    while links:
        x = next(iter(links))
        n = 0
        while x in links:
            n += 1
            x = links.pop(x)
        sizes.append(n)
    return "+".join(map(str, sorted(sizes, reverse=True)))


def hits(data):
    return [sum(path(t)[-1] == p for t, p in data.items() if t[17] == h) for h in "123"]


def baselines(t):
    walk = path(t)
    inv = dict(zip(t[1:16:2], t[:16:2]))
    fixed = {x for x in inv if inv[x] == x}
    start = walk[0]
    prev = inv[start]
    back = inv[prev]
    # On these five shapes a two-step reverse walk wins only for 5+2+1.
    guesses = [start, walk[1], prev, back, back if fixed else prev,
               back if len(fixed) == 1 else prev]
    before = set(walk[:-1])
    return [int(x == walk[-1]) for x in guesses] + [
        1/8, 1/7, 1/(8-len(before)), 1/(8-len(before | fixed))]


def panel_checks(data, per):
    counts = Counter((shape(t), t[17], path(t)[-1]) for t in data)
    if counts != Counter({("+".join(map(str, s)), h, a): per
                          for s in TRAIN for h in "123" for a in LETTERS}):
        raise ValueError("Unbalanced panel")
    return [[round(mean(column)*100, 6) for column in
             zip(*(baselines(t) for t in data if t[17] == h))] for h in "123"]


def stage_a():
    report = {}
    for seed in (101, 102):
        d = ROOT / f"A-{seed}"
        data = read(d / "fresh.csv")
        pairs = read(d / "matched.csv")
        if seed == 101:
            panel = data.keys()
            report["baselines_pct"] = panel_checks(data, 128)
        if data.keys() != panel or len(pairs) != 3072:
            raise ValueError("Panel mismatch")
        groups = {}
        changes = []
        for t, p in data.items():
            key = shape(t)
            groups.setdefault(key, {})[t] = p
            if key == "5+2+1":
                q = pairs[matched(t)]
                a = path(t)[-1]
                changes.append((t[17], p != q, p != a == q, p == a != q))
        report[str(seed)] = dict(
            development={i: hits(read(d / f"{i}.csv")) for i in range(8000, 32001, 8000)},
            fresh=hits(data), by_shape={s: hits(g) for s, g in groups.items()},
            edited=hits(pairs), flips_fixed_lost=[
                list(map(sum, zip(*(row[1:] for row in changes if row[0] == h)))) for h in "123"])
    return report
