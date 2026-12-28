"""Offline validation sensitivity to next-name substitutions. No classifier fitting."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from evaluation import donors
from reporting import ENERGY
from rtt import Config, dependency_set, run


def measure(text, cfg, donor, *, policies=True):
    """Hold donor masks fixed. Recompute the recipient's own mass on every edit."""
    def states(prompt, capture):
        def execute(**options):
            x, trace = run(prompt, cfg, diagnostics="edges", **options)
            return x[-1], trace

        adaptive = execute(capture=True)
        targets = [t["self_mass"] for t in adaptive[1]]
        results = dict(adaptive=adaptive,
                       frozen=execute(freeze_routes=True, capture=capture),
                       replay=execute(replay_routes=donor, capture=capture),
                       mass_replay=execute(replay_routes=donor, self_mass=targets, capture=capture))
        if policies:
            for policy in ("swap", "expand"):
                results[policy] = execute(policy=policy, capture=capture)
        return results

    base = states(text, True)
    changed = {key: [] for key in base}
    for i in range(2, len(text) - 1):
        new = chr(65 + (ord(text[i]) - 65 + 1) % int(text[:2]))
        edited = states(text[:i] + new + text[i+1:], False)
        for key, (state, _) in edited.items():
            changed[key].append(not np.array_equal(base[key][0], state))

    counts = {}
    for key, flags in changed.items():
        path = dependency_set([t["support"] for t in base[key][1]])[2:-1]
        affected = np.array(flags)
        if key == "replay" and (affected & ~path).any():
            raise AssertionError("Fixed masks transmitted an off-path edit")
        counts[key] = [path.reshape(-1, 2).all(1).mean(),
                       affected.reshape(-1, 2).all(1).mean(),
                       (~path).sum(), (affected & ~path).sum()]
    return counts


def audit(args):
    rows, gain, seed, policies = args
    cfg = Config(seed=seed, gain=gain)
    texts = [row["text"] for row in rows]
    routes = [[t["support"] for t in run(text, cfg, capture=True, diagnostics="edges")[1]]
              for text in texts]
    obs = [measure(text, cfg, routes[j], policies=policies) for text, j in zip(texts, donors(rows))]
    return {key: np.array([o[key] for o in obs]) for key in obs[0]}


def summary(values):
    path, effective, outside, changed = values.T
    return dict(constraint_coverage=round(float(path.mean()), 6),
                effective_constraint_coverage=round(float(effective.mean()), 6),
                off_path_letters=int(outside.sum()), off_path_changes=int(changed.sum()),
                off_path_rate=round(float(changed.sum()/outside.sum()), 6) if outside.sum() else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("runs/scheduling"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot-only", action="store_true", help="Skip swap and expand")
    args = parser.parse_args()
    rows = list(map(json.loads, (args.data / "validation.jsonl").read_text().splitlines()))
    seeds = list(range(17, 22))
    report = dict(seeds=seeds, validation=len(rows), energy=ENERGY, by_gain={})
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [(rows, gain, seed, not args.pilot_only) for gain in (0, 1) for seed in seeds]
        runs = list(pool.map(audit, jobs))
    for gain in (0, 1):
        group = runs[gain*len(seeds):(gain+1)*len(seeds)]
        report["by_gain"][gain] = {
            key: dict(**summary(np.concatenate([r[key] for r in group])),
                      by_seed=[summary(r[key]) for r in group])
            for key in group[0]}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
