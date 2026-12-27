"""Seven-position counterexample to inferring beta1 from degrees and triangles."""
import json

import numpy as np

from rtt import topology


def supports():
    shared = [(), (0,), (0, 1), (0, 1, 2), (0, 1, 2)]
    for tail in [[(0, 1, 2), (3, 4, 5)], [(0, 3, 4), (1, 2, 5)]]:
        mask = np.zeros((7, 7), dtype=bool)
        for query, keys in enumerate(shared + tail):
            mask[query, list(keys)] = True
        yield mask


if __name__ == "__main__":
    for name, mask in zip("AB", supports()):
        print(json.dumps(dict(name=name, row_counts=mask.sum(1).tolist(),
                              column_counts=mask.sum(0).tolist(), **topology(mask))))
