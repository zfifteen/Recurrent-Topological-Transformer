"""Plan the trained routing comparison from the joint validation pilot (#1)."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from evaluation import Evaluation
from probe import evaluate
from reporting import ENERGY
from rtt import Config


DRAWS = 20_000


def balanced_draws(delta, groups, seeds, pairs):
    """One row per draw. Reweight the sampled pairs within each represented group."""
    group = groups[pairs]
    row = np.arange(len(pairs))[:, None]
    counts = np.zeros((len(pairs), groups.max() + 1), dtype=int)
    np.add.at(counts, (row, group), 1)
    present = (counts > 0).sum(1)
    values = delta[seeds[:, :, None], pairs[:, None, :]].mean(1)
    scores = (values / counts[row, group]).sum(1) / present
    return scores, counts.shape[1] - present


def joint_rows(split):
    manifest = json.loads(Path("examples/joint-manifest.json").read_text())
    raw = Path(f"runs/joint/{split}.jsonl").read_bytes()
    if sha256(raw).hexdigest() != manifest["jsonl_sha256"][split]:
        raise ValueError(f"Expected pinned joint {split} file")
    return list(map(json.loads, raw.splitlines()))


def joint_data():
    return joint_rows("train"), joint_rows("validation")


def pilot():
    saved = json.loads(Path("examples/joint-pilot.json").read_text())
    train, validation = joint_data()
    metrics = Evaluation(train, validation)
    expected = [r for r in saved["correct"] if r["gain"] == 1]
    outcomes = {}
    for mode in ("adaptive", "frozen"):
        correct = np.stack([evaluate(train, validation, Config(seed=seed), metrics,
                                     mode=mode)["correct"] for seed in range(17, 22)])
        np.testing.assert_array_equal(correct.sum(1), [r[mode + "_state"] for r in expected])
        if metrics.score(correct)["joint_balanced_pct"] != saved["by_gain"]["1"][mode]["joint_balanced_pct"]:
            raise AssertionError("Joint pilot score changed")
        outcomes[mode] = correct
    return outcomes["adaptive"] - outcomes["frozen"], validation, metrics


def pair_deltas(difference, validation, metrics):
    delta = 100 * difference
    # The pinned joint pairs contain four views of each class in one joint stratum.
    pairs = [r["pair"] for r in validation]
    if not (np.unique(pairs, return_counts=True)[1] == 8).all():
        raise AssertionError("Expected eight views per matched pair")
    ids = np.argsort(pairs).reshape(-1, 8)
    features = metrics.validation_local[ids]
    if (features != features[:, :1]).any() or (metrics.y[ids].sum(1) != 4).any():
        raise AssertionError("Expected complete, jointly matched pairs")
    _, groups = np.unique(features[:, 0], axis=0, return_inverse=True)
    return delta[:, ids].mean(2), groups


def resamples(n, m):
    """Paired draws of seed indices and sorted whole-pair indices."""
    rng = np.random.default_rng(1701)
    return rng.integers(n, size=(DRAWS, n)), rng.integers(m, size=(DRAWS, m))


def intervals(delta, groups):
    n, m = delta.shape
    seeds, pairs = np.arange(n)[None, :], np.arange(m)[None, :]
    estimate = balanced_draws(delta, groups, seeds, pairs)[0].item()
    s, p = resamples(n, m)

    def bounds(scores):
        return np.quantile(scores, [0.025, 0.975]).round(3).tolist()

    crossed, missing = balanced_draws(delta, groups, s, p)
    return dict(by_seed_pp=balanced_draws(delta, groups, seeds.T, pairs)[0].round(3).tolist(),
                mean_pp=round(estimate, 3), seed_ci95_pp=bounds(balanced_draws(delta, groups, s, pairs)[0]),
                pair_ci95_pp=bounds(balanced_draws(delta, groups, seeds, p)[0]),
                crossed_ci95_pp=bounds(crossed), missing_draws=int((missing > 0).sum()),
                mean_missing=round(missing.mean(), 3))


def shift_rates(noise, cutoff):
    """Use a strict detection cutoff and an inclusive five-point estimate threshold."""
    target = 5

    def rates(shift):
        estimates = noise + shift
        detected = estimates > cutoff
        return float(detected.mean()), float((detected & (estimates >= target)).mean())

    power, passed = rates(target)
    grid = [rates(i / 10) for i in range(1, 1001)]
    mde, rule_mde = (next(i / 10 for i, p in enumerate(column, 1) if p >= 0.8)
                     for column in zip(*grid))

    def se(p):
        return round(np.sqrt(p * (1 - p) / len(noise)), 5)

    return dict(cutoff_pp=round(cutoff, 3), null_rejection=float((abs(noise) > cutoff).mean()),
                target_pp=target, power=power, power_mc_se=se(power), mde80_pp=mde,
                rule_pass_at_target=passed, rule_mc_se=se(passed), rule_mde80_pp=rule_mde)


def planning_rates(delta, groups):
    n, m = delta.shape
    estimate = balanced_draws(delta, groups, np.arange(n)[None, :], np.arange(m)[None, :])[0].item()

    def simulate(seed):
        rng = np.random.default_rng(seed)
        scores, missing = balanced_draws(delta, groups, rng.integers(n, size=(DRAWS, 10)),
                                        rng.integers(m, size=(DRAWS, m)))
        return scores - estimate, missing

    calibration, _ = simulate(1704)
    cutoff = np.quantile(abs(calibration), 0.95)
    noise, missing = simulate(1705)
    return dict(missing_strata_mean=round(missing.mean(), 3),
                draws_missing_any=int((missing > 0).sum()), **shift_rates(noise, cutoff))


def main():
    delta, groups = pair_deltas(*pilot())
    n, m = delta.shape
    stats = intervals(delta, groups)
    center = delta.mean(axis=0)
    scaled = center + (delta - center) * np.sqrt(n / (n - 1))
    print(json.dumps(dict(
        energy=ENERGY, draws=DRAWS, pairs=m, pairs_per_stratum=np.bincount(groups).tolist(),
        pilot_by_seed_pp=stats.pop("by_seed_pp"), pilot_pp=stats.pop("mean_pp"), **stats,
        planned_seeds=10, **planning_rates(delta, groups),
        seed_variance_sensitivity=planning_rates(scaled, groups)), indent=2))


if __name__ == "__main__":
    main()
