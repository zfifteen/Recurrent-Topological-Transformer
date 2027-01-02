"""Count the saved development predictions without running any model."""
import csv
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


def stage_b():
    from statistics import stdev
    from rtt_train.retrieval_diagnostic import written_panel
    panel, _ = written_panel()
    targets = dict(panel)
    cells = {}
    for seed in (103, 104, 105):
        for passes in (4, 8):
            for order in ("mixed", "ordered"):
                name = f"B-{seed}-{passes}-{order}"
                scores = {}
                for step in range(8000, 64001, 8000):
                    data = read(ROOT / name / f"{step}.csv")
                    if data.keys() != targets.keys():
                        raise ValueError("Wrong evaluation panel")
                    scores[step] = hits(data)
                cells[name] = scores

    effects = []
    for seed in (103, 104, 105):
        a, b, c, d = [100*cells[f"B-{seed}-{p}-{o}"][64000][2]/1280
                      for p in (4, 8) for o in ("mixed", "ordered")]
        effects.append(((c-a+d-b)/2, (b-a+d-c)/2, d-c-b+a))
    intervals = {}
    for label, values in zip(("depth", "order", "interaction"), zip(*effects)):
        mid = mean(values)
        half = 4.302652729696142 * stdev(values) / 3**.5
        intervals[label] = dict(paired_pp=values, mean_pp=mid, ci95_pp=[mid-half, mid+half])
    return dict(baselines_pct=panel_checks(targets, 32), checkpoints=cells, effects=intervals)
