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
    if mask.ndim != 2 or mask.shape[0] != mask.shape[1] or np.triu(mask).any():
        raise ValueError("Expected square, strictly lower triangular support")
    n = len(mask)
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


def prefix_topology(mask):
    """Compute exact diagnostics independently on each nonempty prefix."""
    mask = np.asarray(mask)
    if mask.ndim != 2 or not len(mask) or mask.shape[0] != mask.shape[1]:
        raise ValueError("Expected nonempty square support")
    return [topology(mask[:i, :i]) for i in range(1, len(mask) + 1)]


def _check_scores(scores):
    scores = np.asarray(scores)
    if (scores.ndim != 2 or scores.shape[0] != scores.shape[1] or not len(scores)
            or scores.dtype.kind not in "fiu" or not np.isfinite(scores).all()):
        raise ValueError("Expected a nonempty square matrix of finite real scores")
    return scores if scores.dtype.kind == "f" else scores.astype(float)


def _check_mask(mask, n):
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.shape != (n, n) or np.triu(mask).any():
        raise ValueError("Expected matching strictly causal boolean support")
    return mask


def dependency_set(supports, query=-1):
    """Input positions with selected message paths, conditional on these masks."""
    if not len(supports):
        raise ValueError("Need at least one pass")
    n = len(supports[0])
    if type(query) is not int or not -n <= query < n:
        raise ValueError("Query outside the support")
    reachable = np.zeros(n, dtype=bool)
    reachable[query] = True
    for mask in reversed(supports):
        reachable |= _check_mask(mask, n)[reachable].any(axis=0)
    return reachable


POLICIES = ("score", "swap", "expand")


def select_support(scores, k, policy="score"):
    """Start with k earlier keys (0 means dense). Expand may add one key."""
    if policy not in POLICIES:
        raise ValueError(f"Unknown routing policy {policy!r}")
    scores = _check_scores(scores)
    if type(k) is not int or k < 0:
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
    scores = _check_scores(scores)
    n = len(scores)
    support = _check_mask(support, n)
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
        if any(type(i) is not int for i in (self.width, self.steps, self.k, self.seed)):
            raise ValueError("Expected integer width, steps, k and seed")
        if min(self.steps, self.width) < 1 or min(self.k, self.seed) < 0:
            raise ValueError("Invalid width, steps, k or seed")
        if not np.isfinite(self.gain):
            raise ValueError("gain must be finite")


def normalize(x):
    return (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)


def initial_parameters(cfg):
    """The same tables and matrices initialize both backends."""
    d = cfg.width
    rng = np.random.default_rng(cfg.seed)
    embedding = rng.standard_normal((256, d))
    positions = rng.standard_normal((64, d))
    q, k, v, o, up, down = rng.standard_normal((6, d, d)) / np.sqrt(d)
    return embedding, positions, q, k, v, o, up, down


def initialize(text, cfg):
    """Return the starting states and shared weights in reference draw order."""
    data = text.encode("utf-8")
    if not 1 <= len(data) <= 64:
        raise ValueError("Supply 1 to 64 UTF-8 bytes")
    embedding, positions, q, k, v, o, up, down = initial_parameters(cfg)
    x = embedding[list(data)] + 0.25 * positions[:len(data)]
    return x, (q, k, v, o, up, down)


def attention_scores(h, q, k):
    return ((h @ q) @ (h @ k).T) / np.sqrt(h.shape[1])


def match_self_mass(scores, support, target):
    """Spend exactly 1 - target on the replayed keys in recipient score order."""
    target = np.asarray(target)
    if (target.shape != (len(scores),) or not np.isfinite(target).all()
            or target[0] != 1 or (target < 0).any() or (target > 1).any()
            or not support[1:].any(axis=1).all()):
        raise ValueError("Invalid per-row self mass or empty replay support")
    logits = np.where(support[1:], scores[1:], -np.inf)
    prior = np.exp(logits - logits.max(axis=1, keepdims=True))
    weights = np.diag(target.astype(float))
    weights[1:] += prior / prior.sum(axis=1, keepdims=True) * (1 - target[1:, None])
    return weights


def check_match_gain(cfg, meeting_bias, conflict_offset, match_gain):
    if match_gain is not None and (cfg.k or meeting_bias != 1 or conflict_offset is not None
                                   or type(match_gain) is not int or match_gain not in (0, 1)):
        raise ValueError("Match gain 0 or 1 requires dense attention with only the +1 name bias")


def run(text, cfg=Config(), *, freeze_routes=False, policy="score",
        replay_routes=None, self_mass=None, capture=False, diagnostics="full",
        meeting_bias=None, conflict_offset=None, match_gain=None):
    """Return final byte states and per-step diagnostics. All weights are frozen."""
    check_match_gain(cfg, meeting_bias, conflict_offset, match_gain)
    if conflict_offset is not None and (meeting_bias != 1 or type(conflict_offset) is not int
                                            or conflict_offset not in (1, 3)):
        raise ValueError("Conflict links require repeated-name bias one and offset 1 or 3")
    if meeting_bias is not None:
        # Tie A through M, retaining only strictly earlier matches of the original name.
        ids = np.frombuffer(text.encode(), dtype=np.uint8)
        text = text.translate(str.maketrans("ABCDEFGHIJKLM", "A" * 13))
    x, (q, k, v, o, up, down) = initialize(text, cfg)
    if meeting_bias is not None:
        letters = (ids >= ord("A")) & (ids <= ord("M"))
        bias = meeting_bias * np.tril(np.equal.outer(ids, ids) & letters, -1)
        if conflict_offset is not None:
            for i in range(5, len(ids), 2):
                j = i - conflict_offset
                if letters[i] and letters[j]:
                    bias[i, j] += 1
    if diagnostics not in ("full", "edges"):
        raise ValueError("Expected full or edges diagnostics")
    if replay_routes is not None and (freeze_routes or len(replay_routes) != cfg.steps):
        raise ValueError("Replay requires one mask per step and no freeze")
    if self_mass is not None and (replay_routes is None or len(self_mass) != cfg.steps):
        raise ValueError("Self-mass matching requires replay and targets for every pass")
    previous_stats = None
    previous = None
    trace = []
    for step in range(1, cfg.steps + 1):
        h = normalize(x)
        scores = attention_scores(h, q, k)
        if meeting_bias is not None:
            scores += bias
        support = select_support(scores, cfg.k, policy)
        if freeze_routes and previous is not None:
            # Keep selection work in the control, but discard its proposed routes.
            support = previous
        if replay_routes is not None:
            donor = _check_mask(replay_routes[step - 1], len(x))
            if not np.array_equal(donor.sum(1), support.sum(1)):
                raise ValueError("Replay must match each query's key budget")
            support = donor
        weights = attention_weights(scores, support)
        if self_mass is not None:
            weights = match_self_mass(scores, support, self_mass[step - 1])
        values = h @ v
        message = weights @ values
        extra = {}
        if cfg.gain or capture:
            triangle = triangle_messages(support, weights, values)
            if capture:
                ordinary = float(np.linalg.norm(message[-1]))
                magnitude = float(np.linalg.norm(triangle[-1]))
                extra = dict(support=support.copy(), self_mass=weights.diagonal().copy(),
                             ordinary_norm=ordinary,
                             triangle_norm=magnitude,
                             triangle_ratio=magnitude / ordinary if ordinary else None)
            if cfg.gain:
                message += cfg.gain * triangle
        if match_gain is not None:
            # Here the score bias is exactly the strictly earlier name indicator.
            mass = (weights * bias).sum(axis=1)
            message[:, 0] += match_gain * mass
            if capture:
                extra["match_mass"] = mass
        x = x + 0.5 * (message @ o)
        x = x + 0.5 * (np.tanh(normalize(x) @ up) @ down)
        changed = None if previous is None else int(np.count_nonzero(support ^ previous))
        # Only cache the diagnostic. Selection and weighting still run every pass.
        if previous_stats is None or changed != 0:
            previous_stats = topology(support) if diagnostics == "full" else dict(edges=int(support.sum()))
        trace.append(dict(step=step, changed_edges=changed, **previous_stats, **extra))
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
