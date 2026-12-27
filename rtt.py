"""Recurrent Topological Transformer. A small NumPy instrument for causal routing."""
import argparse
from dataclasses import asdict, dataclass
from itertools import combinations
import json
import platform

import numpy as np


def rank_mod2(columns):
    """Eliminate binary columns encoded as Python integers, one bit per row."""
    pivots = {}
    for column in columns:
        while column:
            pivot = column.bit_length() - 1
            if pivot not in pivots:
                pivots[pivot] = column
                break
            column ^= pivots[pivot]
    return len(pivots)


def topology(mask):
    """Exact H0 and H1 of the causal flag complex, including isolated vertices."""
    mask = np.asarray(mask, dtype=bool)
    n = len(mask)
    if mask.shape != (n, n) or np.triu(mask).any():
        raise ValueError("Expected square, strictly lower triangular support")
    edges = [(int(i), int(j)) for i, j in zip(*np.nonzero(mask))]
    index = {pair: k for k, pair in enumerate(edges)}
    r1 = rank_mod2((1 << i) | (1 << j) for i, j in edges)
    boundaries = []
    for i, j in edges:
        # k < j < i counts each filled triangle exactly once.
        for k in np.flatnonzero(mask[i] & mask[j]):
            boundaries.append((1 << index[i, j]) | (1 << index[i, k]) |
                              (1 << index[j, k]))
    r2 = rank_mod2(boundaries)
    return dict(vertices=n, edges=len(edges), triangles=len(boundaries),
                beta0=n - r1, beta1=len(edges) - r1 - r2)


POLICIES = ("score", "swap", "expand")


def select_support(scores, k, policy="score"):
    """Start with k earlier keys (0 means dense). Expand may add one key."""
    if policy not in POLICIES:
        raise ValueError(f"Unknown routing policy {policy!r}")
    if k < 0:
        raise ValueError("k must be nonnegative")
    n = len(scores)
    support = np.zeros((n, n), dtype=bool)
    for i in range(1, n):
        selected = np.argsort(-scores[i, :i], kind="stable")[:k or i]
        support[i, selected] = True
        if policy == "score" or not 2 <= k < i:
            continue
        # Earlier rows are final. A link in either direction between two
        # selected keys closes a triangle at this query.
        if any(support[max(a, b), min(a, b)] for a, b in combinations(selected, 2)):
            continue
        retained = selected[:-1] if policy == "swap" else selected
        prefix = support[:i, :i]
        neighbors = prefix[retained].any(axis=0) | prefix[:, retained].any(axis=1)
        candidates = np.flatnonzero(neighbors & ~support[i, :i])
        # Every earlier vertex has a neighbor when i >= 2. With no existing
        # triangle all those neighbors are outside the original selection.
        replacement = candidates[np.argmax(scores[i, candidates])]
        if policy == "swap":
            support[i, selected[-1]] = False
        support[i, replacement] = True
    return support


def route(scores, k):
    """Return the selected support and its attention weights."""
    support = select_support(scores, k)
    return support, attention_weights(scores, support)


def attention_weights(scores, support):
    """Normalize the current scores over the specified routes and diagonal."""
    n = len(scores)
    # Self-attention keeps the first row defined. Omit loops from topology.
    allowed = support | np.eye(n, dtype=bool)
    logits = np.where(allowed, scores, -np.inf)
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def triangle_messages(support, weights, values):
    """Aggregate elementwise products only along closed causal triangles."""
    out = np.zeros_like(values)
    for i, row in enumerate(support):
        for a, b in combinations(np.flatnonzero(row), 2):
            if support[b, a]:
                out[i] += weights[i, a] * weights[i, b] * values[a] * values[b]
    return out


@dataclass(frozen=True)
class Config:
    width: int = 24
    steps: int = 4
    k: int = 3
    gain: float = 1.0
    seed: int = 17

    def __post_init__(self):
        if min(self.steps, self.width) < 1 or min(self.k, self.seed) < 0:
            raise ValueError("Invalid width, steps, k or seed")
        if not np.isfinite(self.gain):
            raise ValueError("gain must be finite")


def normalize(x):
    return (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)


def initialize(text, cfg):
    """Return the starting states and shared weights in reference draw order."""
    data = text.encode("utf-8")
    if not 1 <= len(data) <= 64:
        raise ValueError("Supply 1 to 64 UTF-8 bytes")
    d = cfg.width
    rng = np.random.default_rng(cfg.seed)
    embedding = rng.standard_normal((256, d))
    positions = rng.standard_normal((64, d))
    q, k, v, o, up, down = rng.standard_normal((6, d, d)) / np.sqrt(d)
    x = embedding[list(data)] + 0.25 * positions[:len(data)]
    return x, (q, k, v, o, up, down)


def attention_scores(h, q, k):
    return ((h @ q) @ (h @ k).T) / np.sqrt(h.shape[1])


def run(text, cfg=Config(), *, freeze_routes=False, policy="score"):
    """Return final byte states and per-step diagnostics. All weights are frozen."""
    x, (q, k, v, o, up, down) = initialize(text, cfg)
    previous = None
    trace = []
    for step in range(1, cfg.steps + 1):
        h = normalize(x)
        scores = attention_scores(h, q, k)
        support = select_support(scores, cfg.k, policy)
        if freeze_routes and previous is not None:
            # Keep selection work in the control, but discard its proposed routes.
            support = previous
        weights = attention_weights(scores, support)
        values = h @ v
        message = weights @ values
        if cfg.gain:
            message += cfg.gain * triangle_messages(support, weights, values)
        x = x + 0.5 * (message @ o)
        x = x + 0.5 * (np.tanh(normalize(x) @ up) @ down)
        changed = None if previous is None else int(np.count_nonzero(support ^ previous))
        trace.append(dict(step=step, changed_edges=changed, **topology(support)))
        previous = support
    return x, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", default="A implies B. B implies C. A?")
    parser.add_argument("--k", type=int, default=3, help="previous keys per query, 0 for dense")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--gain", type=float, default=1.0, help="triangle gain, 0 disables")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--policy", choices=POLICIES, default="score",
                        help="score (default), swap at fixed k or expand by one")
    args = vars(parser.parse_args())
    policy = args.pop("policy")
    text = args.pop("text")
    try:
        cfg = Config(**args)
        _, trace = run(text, cfg, policy=policy)
    except ValueError as error:
        parser.error(str(error))
    config = asdict(cfg)
    if policy != "score":
        config["policy"] = policy
    print(json.dumps(dict(config=config, input_bytes=len(text.encode()),
                          python=platform.python_version(), numpy=np.__version__,
                          trace=trace), indent=2))


if __name__ == "__main__":
    main()
