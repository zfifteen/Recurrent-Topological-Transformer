"""Seeded streams of balanced 19-byte pointer-following prompts."""
from random import Random

LETTERS = "ABCDEFGH"
TRAIN = ((8,), (7, 1), (6, 1, 1), (5, 2, 1), (4, 2, 2))
DEVELOPMENT = ((4, 4), (5, 1, 1, 1))
GATE = ((6, 2), (5, 3))


def prompt(rng, lengths, hops, answer):
    # Randomize the names conditional on the answer at offset hops.
    names = list(LETTERS)
    rng.shuffle(names)
    i = names.index(answer)
    names[i], names[hops] = names[hops], names[i]
    edges = []
    start = 0
    for size in lengths:
        cycle = names[start:start + size]
        edges.extend(a + b for a, b in zip(cycle, cycle[1:] + cycle[:1]))
        start += size
    rng.shuffle(edges)
    return "".join(edges) + names[0] + str(hops) + "?"


def batches(seed, shapes):
    """Training samples a shape per row. Each evaluation batch covers both shapes."""
    rng = Random(seed)
    seen = set()
    while True:
        rows = []
        for j in range(2):
            for hops in (1, 2, 3):
                for answer in LETTERS:
                    lengths = rng.choice(TRAIN) if shapes == TRAIN else shapes[j]
                    text = prompt(rng, lengths, hops, answer)
                    while text in seen:
                        text = prompt(rng, lengths, hops, answer)
                    seen.add(text)
                    rows.append((text, answer))
        rng.shuffle(rows)
        yield rows


def path(text):
    edges = dict(zip(text[:16:2], text[1:16:2]))
    letters = [text[16]]
    for _ in range(int(text[17])):
        letters.append(edges[letters[-1]])
    return letters


if __name__ == "__main__":
    rows = next(batches(17, TRAIN))
    for text, answer in rows[:5]:
        print(text, " -> ".join(path(text)), "=", answer)
