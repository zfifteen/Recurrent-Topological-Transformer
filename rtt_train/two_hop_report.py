"""Recount the fixed two-hop panel from individual answers."""
from statistics import mean

from rtt_train.retrieval_report import baselines, read
from rtt_train.two_hop import ROOT, SEEDS, STEPS, panel


def records(arm, prompts):
    results = {}
    for seed in SEEDS:
        scores = {}
        for step in STEPS:
            data = read(ROOT / f"{arm}-{seed}" / f"{step}.csv")
            if data.keys() != prompts.keys():
                raise ValueError("Prediction panel changed")
            hits = [0, 0]
            for t, a in prompts.items():
                hits[int(t[17])-1] += data[t] == a
            scores[step] = hits
        results[seed] = scores
    return results


def meets(hits):
    return len(hits) == 2 and all(1152 <= h <= 1280 for h in hits)


def gate_report():
    rows, _ = panel()
    counts = records("full", dict(rows))
    successes = [s for s in SEEDS if all(meets(counts[s][i]) for i in (56000, 64000))]
    controls = [[round(mean(x)*100, 6) for x in
                 zip(*(baselines(t) for t, _ in rows if t[17] == hop))] for hop in "12"]
    return dict(baselines_pct=controls, hits=counts, successes=successes, passed=len(successes)>=8)
