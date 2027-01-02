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
