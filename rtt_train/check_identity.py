"""Allow only size-constant zero-bonus predictions to differ across hosts (#16)."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from power import joint_rows
from rtt_train.identity import size_only
from rtt_train.paired import grouped


def compare(expected, actual, check):
    # Rebuild only the two raw fields determined by one answer per meeting count.
    ref = deepcopy(expected)
    data = json.loads(actual)
    texts = [row["text"] for row in check]
    labels = np.array([row["label"] for row in check])
    changes = []
    for group, observed in ((ref, data), (ref["repeat"], data["repeat"])):
        for arm in ("true", "shuffled"):
            bits = group["tied"]["scores"][arm]["correct_bits"]
            measured = observed["tied"]["scores"][arm]["correct_bits"]
            for i, (run, row) in enumerate(zip(group["runs"], measured, strict=True)):
                if not isinstance(row, str) or len(row) != len(texts) or set(row) - {"0", "1"}:
                    raise AssertionError("Expected a complete binary correctness row")
                pred = np.where(np.array(list(row)) == "1", labels, 1 - labels)
                if not size_only(texts, pred):
                    raise AssertionError("Zero bonus distinguished prompts of the same size")
                if bits[i] != row:
                    changes.append((run["seed"], arm, run["tied"][arm]["yes"], int(pred.sum())))
                bits[i] = row
                run["tied"][arm]["yes"] = int(pred.sum())
    if json.dumps(ref, indent=2) + "\n" != actual:
        raise AssertionError("Unexpected identity report difference")
    return changes


if __name__ == "__main__":
    rows, _, held = grouped(joint_rows("train"))
    check = [r for r, h in zip(rows, held) if h]
    expected = json.loads(Path("examples/identity.json").read_bytes())
    raw = Path("runs/identity.json").read_bytes()
    print("SHA-256", sha256(raw).hexdigest())
    for seed, arm, before, after in compare(expected, raw.decode(), check):
        print("Zero bonus", seed, arm, "yes count", before, "->", after)
