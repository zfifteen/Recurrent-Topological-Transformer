"""Small, family-disjoint two-slot scheduling benchmark. Standard library only."""
import argparse
from collections import Counter, defaultdict, deque
from itertools import combinations, product
import json
from pathlib import Path
import random

from reporting import ENERGY

SIZES = (8, 9, 10)
DRAWS = 12_000
SPLITS = ("train", "validation", "test", "larger")


def adjacency(n, edges):
    neighbors = [set() for _ in range(n)]
    for a, b in edges:
        if not 0 <= a < n or not 0 <= b < n or a == b or b in neighbors[a]:
            raise ValueError("Expected a simple graph on positions 0 through n-1")
        neighbors[a].add(b)
        neighbors[b].add(a)
    return neighbors


def feasible(n, edges):
    """A conflict forces the next meeting into the opposite slot."""
    neighbors = adjacency(n, edges)
    colors = [None] * n
    for start in range(n):
        if colors[start] is not None:
            continue
        colors[start] = 0
        queue = deque([start])
        while queue:
            u = queue.popleft()
            for v in neighbors[u]:
                if colors[v] is None:
                    colors[v] = 1 - colors[u]
                    queue.append(v)
                elif colors[v] == colors[u]:
                    return False
    return True


def exhaustive(n, edges):
    """Independent oracle on small simple graphs. No traversal or coloring code."""
    edges = tuple(edges)
    return any(all(slots[a] != slots[b] for a, b in edges)
               for slots in product((0, 1), repeat=n))


def cross_check():
    counts = {}
    for n in range(6):
        pairs = list(combinations(range(n), 2))
        yes = 0
        for bits in range(1 << len(pairs)):
            edges = [e for i, e in enumerate(pairs) if bits & (1 << i)]
            answer = feasible(n, edges)
            if answer != exhaustive(n, edges):
                raise AssertionError((n, edges))
            yes += answer
        counts[n] = dict(graphs=1 << len(pairs), feasible=yes)
    return counts


def family(n, edges):
    """Canonical adjacency string under all vertex renamings for small graphs."""
    adj = adjacency(n, edges)

    def encode(cells):
        # Refine by neighbor counts until stable. Order cells by signature.
        while True:
            refined = []
            for cell in cells:
                groups = defaultdict(set)
                for v in cell:
                    groups[tuple(len(adj[v] & c) for c in cells)].add(v)
                refined.extend(groups[key] for key in sorted(groups))
            if len(refined) == len(cells):
                break
            cells = refined

        # Give each possible next vertex its own cell and take the least encoding.
        # Twins have identical outside neighbors, so swapping them changes nothing.
        for i, cell in enumerate(cells):
            if len(cell) > 1:
                reps = []
                for v in sorted(cell):
                    if not any(adj[v] - {u} == adj[u] - {v} for u in reps):
                        reps.append(v)
                return min(encode(cells[:i] + [{v}, cell - {v}] + cells[i+1:])
                           for v in reps)
        order = [next(iter(cell)) for cell in cells]
        return "".join("1" if b in adj[a] else "0"
                       for a, b in combinations(order, 2))

    return f"{n}:" + encode([set(range(n))] if n else [])


def features(n, edges):
    """All prompts have two header bytes, two per edge, and one query byte."""
    adj = adjacency(n, edges)
    triangles = sum(len(adj[u] & adj[v]) for u, v in edges) // 3
    return 3 + 2 * len(edges), len(edges), tuple(sorted(map(len, adj))), triangles


def cycle4(n, edges):
    """Each square has two opposite vertex pairs, even when it has chords."""
    adj = adjacency(n, edges)
    common = (len(a & b) for a, b in combinations(adj, 2))
    return sum(k * (k - 1) // 2 for k in common) // 2


def components(n, edges):
    """Sorted component sizes, used as an extra control for connectivity."""
    adj = adjacency(n, edges)
    unseen = set(range(n))
    sizes = []
    while unseen:
        stack = [unseen.pop()]
        size = 0
        while stack:
            size += 1
            new = adj[stack.pop()] & unseen
            unseen -= new
            stack.extend(new)
        sizes.append(size)
    return tuple(sorted(sizes))


def sample_pairs(n, rng):
    """Select discordant pairs within identical observable feature strata."""
    possible = list(combinations(range(n), 2))
    groups = defaultdict(lambda: ([], []))
    seen = set()
    for _ in range(DRAWS):
        edges = rng.sample(possible, rng.randint(n - 1, n + 2))
        key = features(n, edges)
        if key[3] or 0 in key[2]:
            continue
        fid = family(n, edges)
        if fid in seen:
            continue
        seen.add(fid)
        answer = feasible(n, edges)
        groups[key, components(n, edges)][answer].append((fid, answer, edges))

    pairs = []
    for no, yes in groups.values():
        rng.shuffle(no)
        rng.shuffle(yes)
        pairs.extend(zip(no, yes))
    rng.shuffle(pairs)
    return pairs


def render(n, edges, rng):
    names = list("ABCDEFGHIJ"[:n])
    rng.shuffle(names)
    constraints = [names[a] + names[b] for a, b in edges]
    constraints = [pair if rng.getrandbits(1) else pair[::-1] for pair in constraints]
    rng.shuffle(constraints)
    return f"{n:02d}" + "".join(constraints) + "?"


def parse(text):
    """Recover a graph without reading any label or family metadata."""
    if not text.endswith("?") or not text[:2].isdigit() or len(text) % 2 != 1:
        raise ValueError("Expected two digits, meeting pairs and a question mark")
    n = int(text[:2])
    edges = [(ord(a) - 65, ord(b) - 65) for a, b in zip(text[2:-1:2], text[3:-1:2])]
    adjacency(n, edges)
    return n, edges


def generate(seed=17, views=4):
    if views < 1:
        raise ValueError("Need at least one view")
    rng = random.Random(seed)
    planned = {split: [] for split in SPLITS}
    for n in SIZES:
        pairs = sample_pairs(n, rng)
        if n == max(SIZES):
            planned["larger"].extend((n, pair) for pair in pairs)
            continue
        # Split connected and disconnected pairs separately so both are represented.
        buckets = defaultdict(list)
        for pair in pairs:
            buckets[len(components(n, pair[0][2])) > 1].append((n, pair))
        for bucket in buckets.values():
            hold = len(bucket) // 5
            planned["validation"].extend(bucket[:hold])
            planned["test"].extend(bucket[hold:2 * hold])
            planned["train"].extend(bucket[2 * hold:])

    # All splitting is complete before any presentation is generated.
    data = {}
    for split, pairs in planned.items():
        rows = []
        for index, (n, pair) in enumerate(pairs):
            for fid, answer, edges in pair:
                for _ in range(views):
                    rows.append(dict(text=render(n, edges, rng), label=int(answer),
                                     family=fid, pair=f"{split}-{index:04d}"))
        rng.shuffle(rows)
        data[split] = rows
    return data


def audit(data, views):
    """Rebuild labels, identities and shortcut features from the exported text."""
    owners = {}
    summary = {}
    lookup = defaultdict(Counter)
    cycle_lookup = defaultdict(Counter)
    pair_of = {}
    pairs = defaultdict(dict)
    for split in SPLITS:
        rows = data[split]
        strata = defaultdict(Counter)
        counts = Counter()
        disconnected = 0
        shortcuts = []
        graphs = {}
        for row in rows:
            n, edges = parse(row["text"])
            if (n not in SIZES or (n == max(SIZES)) != (split == "larger")
                    or len(row["text"].encode()) > 64):
                raise ValueError("Unexpected size or split")
            fid = family(n, edges)
            if row["family"] != fid:
                raise ValueError("Family metadata disagrees with input")
            if owners.setdefault(fid, split) != split:
                raise ValueError("Family leaked across splits")
            counts[fid] += 1
            label = row["label"]
            if feasible(n, edges) != label or exhaustive(n, edges) != label:
                raise ValueError("Incorrect label")
            graphs[fid] = n, edges, label
            sizes = components(n, edges)
            disconnected += len(sizes) > 1
            key = features(n, edges)
            strata[key, sizes][label] += 1
            pair = row.get("pair")
            if not isinstance(pair, str) or not pair or pair_of.setdefault(fid, pair) != pair:
                raise ValueError("Missing or inconsistent pair identity")
            pairs[pair][fid] = (split, key, sizes, label)
            squares = cycle4(n, edges)
            shortcuts.append((key, squares, label))
            if split == "train":
                lookup[key][label] += 1
                cycle_lookup[squares][label] += 1
        if not counts or set(counts.values()) != {views}:
            raise ValueError("Unexpected family multiplicities")
        if any(c[0] != c[1] for c in strata.values()):
            raise ValueError("Class imbalance within a matched stratum")
        if len({row["text"] for row in rows}) != len(rows):
            raise ValueError("Duplicate presentation")

        # Predict training majority by the four specified features, ties/unseen -> 0.
        correct = sum(int(lookup[key][1] > lookup[key][0]) == y for key, _, y in shortcuts)
        cycle_correct = sum(int(cycle_lookup[k][1] > cycle_lookup[k][0]) == y
                            for _, k, y in shortcuts)
        # Count distinct infeasible families one deletion from an in-split yes family.
        near = 0
        for n, edges, label in graphs.values():
            if label == 0:
                for i in range(len(edges)):
                    rest = edges[:i] + edges[i+1:]
                    if feasible(n, rest) and family(n, rest) in graphs:
                        near += 1
                        break
        yes = sum(row["label"] for row in rows)
        summary[split] = dict(rows=len(rows), families=len(counts), pairs=len(counts) // 2,
                              cycle4_lookup_correct=cycle_correct, feasible=yes,
                              infeasible=len(rows) - yes, disconnected=disconnected,
                              matched_strata=len(strata), one_edit_no_families=near,
                              feature_lookup_correct=correct, always_no_correct=len(rows) - yes)
    for members in pairs.values():
        if (len(members) != 2 or len({v[:3] for v in members.values()}) != 1
                or {v[3] for v in members.values()} != {0, 1}):
            raise ValueError("Expected two matched families of opposite labels per pair")
    return summary


def export(output, seed=17, views=4):
    data = generate(seed, views)
    report = dict(seed=seed, views_per_family=views, sizes=SIZES, draws_per_size=DRAWS,
                  edges="n-1 through n+2", triangles=0, isolates=False,
                  cross_check=cross_check(), splits=audit(data, views),
                  energy=ENERGY)
    output.mkdir(parents=True, exist_ok=True)
    for split, rows in data.items():
        with (output / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                print(json.dumps(row, sort_keys=True), file=stream)
    manifest = json.dumps(report, sort_keys=True, indent=2)
    (output / "manifest.json").write_text(manifest + "\n", encoding="utf-8")
    print(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--views", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("runs/scheduling"))
    args = parser.parse_args()
    export(args.output, args.seed, args.views)
