"""Check the two tiny-training batches against the E1a cross-platform criteria."""
from decimal import Decimal
import json
from pathlib import Path


def compare(expected, actual, path=()):
    if type(actual) is not type(expected):
        raise AssertionError(f"Type changed at {path}")
    if isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise AssertionError(f"Fields changed at {path}")
        for key in expected:
            compare(expected[key], actual[key], path + (key,))
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            raise AssertionError(f"Length changed at {path}")
        for i, value in enumerate(expected):
            compare(value, actual[i], path + (i,))
    elif expected != actual:
        if isinstance(expected, Decimal):
            limit = Decimal("0.000001" if "before" in path else "0.001")
            if abs(actual - expected) <= limit:
                print(f"{path} {expected} -> {actual}")
                return
        raise AssertionError(f"Mismatch at {path} ({expected} vs {actual})")


if __name__ == "__main__":
    compare(json.loads(Path("examples/tiny-training.json").read_text(), parse_float=Decimal),
            json.loads(Path("runs/tiny.json").read_text(), parse_float=Decimal))
