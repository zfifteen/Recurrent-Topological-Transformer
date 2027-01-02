"""Dense retrieval. See docs/retrieval-diagnostic.md and docs/retrieval-reliability.md."""
import csv
from pathlib import Path
from random import Random
from time import process_time

import torch
from torch.nn.functional import cross_entropy

from retrieval import DEVELOPMENT, LETTERS, TRAIN, batches, path, prompt
from rtt import Config, initial_parameters
from rtt_train import Decoder
from rtt_train.retrieve import batch, evaluation, verify

ROOT = Path("runs/retrieval-diagnostic")


def decoder(seed, passes):
    cfg = Config(width=32, steps=passes, seed=seed, gain=0, k=0)
    return Decoder(cfg, initial_parameters(cfg), meeting_bias=None)


def check(model, rows):
    t = rows[0][0]
    verify(model, [x for x, _ in rows[:4]])
    with torch.no_grad():
        _, trace = model([t, t[:12] + "AAAAA1?"])
        for layer in trace:
            torch.testing.assert_close(layer["states"][0, :12], layer["states"][1, :12],
                                       rtol=0, atol=0)


@torch.no_grad()
def predict(model, rows, file):
    hits = [0, 0, 0]
    with file.open("x", newline="") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(["prompt", "answer", "prediction"])
        for i in range(0, len(rows), 48):
            group = rows[i:i+48]
            texts, _ = batch(group)
            logits = model(texts)[0][:, 65:73]
            if not torch.isfinite(logits).all():
                raise ArithmeticError("Nonfinite logits")
            for (t, a), p in zip(group, logits.argmax(1).tolist()):
                w.writerow([t, a, LETTERS[p]])
                hits[int(t[17])-1] += LETTERS[p] == a
    return hits


def fit(directory, seed, passes, stream, steps, panel, limit, *, parent=None):
    torch.set_num_threads(1)
    directory.mkdir(parents=True, exist_ok=False)
    model = decoder(seed, passes)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    start = 0
    if parent is not None:
        check(model, panel[:4])
        saved = torch.load(parent / "64000.pt", weights_only=True)
        start = saved["step"]
        if (saved["seed"], saved["passes"], start) != (seed, passes, 64000):
            raise ValueError("Wrong Stage B checkpoint")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if (len(optimizer.state) != len(list(model.parameters()))
                or any(s["step"].item() != start for s in optimizer.state.values())
                or optimizer.param_groups[0]["lr"] != .001):
            raise ValueError("Incomplete Adam continuation")
        restored = directory / "64000.csv"
        predict(model, panel, restored)
        if restored.read_bytes() != (parent / "64000.csv").read_bytes():
            raise ValueError("Stage B predictions changed")
        for _ in range(start):
            next(stream)
    with (directory / "loss.csv").open("x", newline="") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(["update", "one", "two", "three"])
        for step in range(start+1, steps+1):
            if process_time() >= limit:
                raise TimeoutError("CPU budget")
            rows = next(stream)
            if step == 1:
                check(model, rows)
            texts, y = batch(rows)
            optimizer.zero_grad()
            logits = model(texts)[0][:, 65:73]
            loss = cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite loss")
            loss.backward()
            optimizer.step()
            losses = cross_entropy(logits.detach(), y, reduction="none").tolist()
            sums, counts = [0.]*3, [0]*3
            for t, value in zip(texts, losses):
                h = int(t[17])-1
                sums[h] += value
                counts[h] += 1
            w.writerow([step, *(s/n if n else "" for s, n in zip(sums, counts))])
            if step % 8000 == 0:
                out.flush()
                torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                step=step, seed=seed, passes=passes), directory / f"{step}.pt")
                hits = predict(model, panel, directory / f"{step}.csv")
                print(directory.name, step, hits, round(process_time(), 2), flush=True)
    return hits


def candidates():
    rng = Random(7301)
    seen = set()
    for shape in TRAIN:
        for h in (1, 2, 3):
            for a in LETTERS:
                group = []
                while len(group) < 132:
                    t = prompt(rng, shape, h, a)
                    if t not in seen:
                        group.append((t, a))
                        seen.add(t)
                yield shape, group


def tracked(seed, overlap):
    pool = {t for _, group in candidates() for t, _ in group}
    for rows in batches(seed, TRAIN):
        overlap.update(t for t, _ in rows if t in pool)
        yield rows


def reproduce(seed):
    overlap = set()
    directory = ROOT / f"A-{seed}"
    panel = [r for group in evaluation(DEVELOPMENT) for r in group]
    hits = fit(directory, seed, 4, tracked(seed, overlap), 32000, panel, 396)
    if hits[2] != {101: 252, 102: 311}[seed]:
        raise ValueError(f"Development mismatch: {hits}")
    (directory / "overlap.txt").write_text("".join(t+"\n" for t in sorted(overlap)))


def matched(t):
    mapping = dict(zip(t[:16:2], t[1:16:2]))
    edges = "".join(x + (x if mapping[mapping[x]] == x else mapping[x]) for x in t[:16:2])
    other = edges + t[16:]
    if sum(a != b for a, b in zip(t, other)) != 2 or path(t) != path(other):
        raise ValueError("Invalid off-path edit")
    return other


def transfer():
    torch.set_num_threads(1)
    directories = [ROOT / f"A-{s}" for s in (101, 102)]
    exclude = set()
    for d in directories:
        exclude.update((d / "overlap.txt").read_text().splitlines())
    panel, pairs = [], []
    for shape, group in candidates():
        selected = [(t, a) for t, a in group if t not in exclude][:128]
        if len(selected) != 128:
            raise ValueError("Insufficient fresh rows")
        panel.extend(selected)
        if shape == (5, 2, 1):
            pairs.extend((matched(t), a) for t, a in selected)
    total = 0
    for d in directories:
        saved = torch.load(d / "32000.pt", weights_only=True)
        model = decoder(saved["seed"], 4)
        model.load_state_dict(saved["model"])
        hits = predict(model, panel, d / "fresh.csv")
        total += hits[2]
        print(d, hits, predict(model, pairs, d / "matched.csv"), process_time())
    print("Three-hop", total, "/", 10240, "stop" if total >= 9216 else "continue")


def mapping(t):
    return "".join(y for _, y in sorted(zip(t[:16:2], t[1:16:2])))


def written_panel(seed=7302, excluded=frozenset()):
    rng = Random(seed)
    panel, reserved = [], set()
    shifts = [str.maketrans(LETTERS, LETTERS[i:] + LETTERS[:i]) for i in range(8)]
    for shape in TRAIN:
        groups = 0
        while groups < 32:
            t = prompt(rng, shape, 1, "A")
            orbit = [t.translate(shift) for shift in shifts]
            keys = set(map(mapping, orbit))
            if len(keys) != 8 or keys & reserved or keys & excluded:
                continue
            groups += 1
            reserved.update(keys)
            for text in orbit:
                edges = [text[i:i+2] for i in range(0, 16, 2)]
                for h in "123":
                    rng.shuffle(edges)
                    query = "".join(edges) + text[16] + h + "?"
                    panel.append((query, path(query)[-1]))
    return panel, reserved


def hop_rows(seed, hop, reserved):
    # Independent streams make the prompt set identical under both orders.
    rng = Random(10*seed + hop)
    shapes = list(TRAIN)
    seen = set()
    while True:
        rng.shuffle(shapes)
        for shape in shapes:
            for a in LETTERS:
                t = prompt(rng, shape, hop, a)
                while t in seen or mapping(t) in reserved:
                    t = prompt(rng, shape, hop, a)
                seen.add(t)
                yield t, a


def ordered_batches(seed, ordered, reserved, steps=64000):
    streams = [hop_rows(seed, h, reserved) for h in (1, 2, 3)]
    rng = Random(seed)
    for step in range(steps):
        rows = []
        for j in range(3):
            index = (3*step + j)//steps if ordered else j
            rows.extend(next(streams[index]) for _ in range(16))
        rng.shuffle(rows)
        yield rows


def factorial(seed, passes, order):
    panel, reserved = written_panel()
    stream = ordered_batches(seed, order == "ordered", reserved)
    directory = ROOT / f"B-{seed}-{passes}-{order}"
    fit(directory, seed, passes, stream, 64000, panel, 525 if passes == 4 else 955)
