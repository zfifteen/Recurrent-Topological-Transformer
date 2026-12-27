"""Measure triangle availability at the final query on the first pass."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from reporting import ENERGY
from rtt import POLICIES, Config, attention_scores, initialize, normalize, select_support


def query_triangles(mask, query=-1):
    """The selected keys induce one edge per triangle ending at the query."""
    keys = np.flatnonzero(mask[query])
    return int(mask[np.ix_(keys, keys)].sum())


def measure(texts, seed):
    cfg = Config(seed=seed, steps=1, k=3)
    histograms = {name: Counter() for name in POLICIES}
    totals = Counter()
    for text in texts:
        x, (q, k, *_) = initialize(text, cfg)
        scores = attention_scores(normalize(x), q, k)
        for name in POLICIES:
            mask = select_support(scores, cfg.k, name)
            histograms[name][query_triangles(mask)] += 1
            totals[name] += int(mask.sum())
    return {name: dict(histogram=dict(sorted(hist.items())),
                       zero_queries=hist[0],
                       mean_triangles=round(sum(k * v for k, v in hist.items()) / len(texts), 6),
                       edges_all_positions=totals[name])
            for name, hist in histograms.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("runs/scheduling"))
    args = parser.parse_args()
    texts = [json.loads(line)["text"] for line in
             (args.data / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    if not texts:
        parser.error("No training prompts")
    runs = {seed: measure(texts, seed) for seed in range(17, 22)}
    pooled = {name: sum(result[name]["zero_queries"] for result in runs.values())
              for name in POLICIES}
    print(json.dumps(dict(split="train", prompts=len(texts), width=24, k=3, step=1,
                          query="last byte", observations=len(texts) * len(runs),
                          zero_queries=pooled, energy=ENERGY, runs=runs), indent=2))


if __name__ == "__main__":
    main()
