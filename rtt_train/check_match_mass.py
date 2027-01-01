"""Compare both dense-message reports across CPU hosts (#17)."""
from itertools import product
import json
from math import isclose
from pathlib import Path


def compare(expected, actual):
    """Substitute measured diagnostics within tolerance, then require exact JSON."""
    expected = json.loads(expected)
    observed = json.loads(actual)
    differences = []

    def diagnostic(ref, got, key):
        a, b = ref[key], got[key]
        if type(b) is not float or not isclose(a, b, rel_tol=0, abs_tol=1e-12):
            raise AssertionError(f"Diagnostic {key} changed from {a} to {b}")
        if a != b:
            differences.append(abs(a - b))
        ref[key] = b

    for ref, got in ((expected, observed), (expected["repeat"], observed["repeat"])):
        for a, b in zip(ref["runs"], got["runs"], strict=True):
            if "ablation" in a:
                for name, label in product(("zero", "direct"), ("true", "shuffled")):
                    diagnostic(a[name][label], b[name][label], "fit_ce")
                    diagnostic(a[name][label], b[name][label], "median_abs_margin")
                for field in ("mean_match_mass", "mean_query_change"):
                    for i in range(4):
                        diagnostic(a["ablation"][field], b["ablation"][field], i)
            else:
                diagnostic(a, b, "median_abs_disabled")
                diagnostic(a["common"], b["common"], "offset")
                for size in ("11", "12"):
                    diagnostic(a["offsets"], b["offsets"], size)
    if json.dumps(expected, indent=2) + "\n" != actual:
        raise AssertionError("Unexpected change outside the fitting and margin diagnostics")
    return len(differences), max(differences, default=0)


if __name__ == "__main__":
    for name in ("match_mass", "size_shift"):
        reference = Path("examples", name.replace("_", "-") + ".json")
        measured = Path("runs", name + ".json")
        count, largest = compare(reference.read_bytes(), measured.read_text())
        print(name, count, "numeric differences, maximum absolute change", largest)
