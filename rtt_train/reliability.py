"""Run one prescribed development fit from the repository root."""
from pathlib import Path
from random import Random

from rtt_train.retrieval_diagnostic import fit, hop_rows, ordered_batches, written_panel

ROOT = Path("runs/reliability")


def cumulative(seed, reserved):
    streams = [hop_rows(seed, h, reserved) for h in (1, 2, 3)]
    rng = Random(seed)
    for duration, active in ((8000, 1), (16000, 2), (40000, 3)):
        for _ in range(duration):
            rows = [next(stream) for stream in streams[:active] for _ in range(48//active)]
            rng.shuffle(rows)
            yield rows


def develop(seed, recipe):
    if seed not in (103, 104, 105) or recipe not in ("C1", "C2"):
        raise ValueError("Stage C development only")
    panel, reserved = written_panel()
    directory = ROOT / f"{recipe}-{seed}"
    if recipe == "C1":
        stream = ordered_batches(seed, False, reserved, steps=128000)
        parent = Path("runs/parents") / f"B-{seed}-8-mixed"
        return fit(directory, seed, 8, stream, 128000, panel, 1090, parent=parent)
    return fit(directory, seed, 8, cumulative(seed, reserved), 64000, panel, 1060)


def checkpoint_counts(directory, panel, start, end):
    from rtt_train.retrieval_report import hits, read
    prompts = dict(panel).keys()
    counts = {}
    for step in range(start, end+1, 8000):
        predictions = read(directory / f"{step}.csv")
        if predictions.keys() != prompts or len(predictions) != 3840:
            raise ValueError("Evaluation panel changed")
        counts[step] = hits(predictions)
    return counts


def passes(hits):
    return len(hits) == 3 and all(1152 <= n <= 1280 for n in hits)


def choose(counts):
    qualified = {}
    for recipe, end in (("C1", 128000), ("C2", 64000)):
        qualified[recipe] = [seed for seed in (103, 104, 105)
                             if all(passes(counts[f"{recipe}-{seed}"][step])
                                    for step in (end-8000, end))]
    winner = next((key for key in ("C2", "C1") if len(qualified[key]) == 3), None)
    return dict(checkpoints=counts, qualified=qualified, recipe=winner)


def report():
    panel, _ = written_panel()
    counts = {}
    for recipe, end in (("C1", 128000), ("C2", 64000)):
        for seed in (103, 104, 105):
            name = f"{recipe}-{seed}"
            counts[name] = checkpoint_counts(ROOT / name, panel, end-56000, end)
    return choose(counts)
