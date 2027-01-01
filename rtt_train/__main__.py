"""Fixed CPU memorization check on two batches of joint training pairs."""
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from evaluation import donors, visible_conflicts
from influence import summary
from reporting import ENERGY
from rtt import Config, initial_parameters, run
from rtt_train import Decoder


def tiny_batch(index=0):
    raw = Path("runs/joint/train.jsonl").read_bytes()
    manifest = json.loads(Path("examples/joint-manifest.json").read_text())
    if sha256(raw).hexdigest() != manifest["jsonl_sha256"]["train"]:
        raise ValueError("Expected the seed-17 four-view joint training file")
    rows = [json.loads(line) for line in raw.splitlines()]
    pairs = {sorted({r["pair"] for r in rows if len(r["text"]) == n})[index] for n in (25, 27)}
    return [r for r in rows if r["pair"] in pairs]


@torch.no_grad()
def verify(model, texts):
    """Check every valid query on every pass before the first update."""
    _, trace = model(texts)
    for depth, step in enumerate(trace, 1):
        cfg = replace(model.cfg, steps=depth)
        for i, text in enumerate(texts):
            x, ref = run(text, cfg, capture=True, diagnostics="edges",
                         meeting_bias=model.meeting_bias, conflict_offset=model.conflict_offset,
                         match_gain=model.match_gain)
            n = len(x)
            np.testing.assert_array_equal(step["support"][i, :n, :n], ref[-1]["support"])
            np.testing.assert_allclose(step["states"][i, :n], x, atol=1e-10, rtol=0)
            if model.match_gain is not None:
                np.testing.assert_allclose(step["match_mass"][i, :n], ref[-1]["match_mass"],
                                           atol=1e-10, rtol=0)


@torch.no_grad()
def crossed_losses(update, lost, targets, old_state, new_state, old_head, new_head):
    """Swap just the state or projection for losses that persist with old masks."""
    block_wrong = (new_state @ old_head).argmax(1) != targets
    head_wrong = (old_state @ new_head).argmax(1) != targets
    return [dict(update=update, row=i, block_alone_wrong=bool(block_wrong[i]),
                 head_alone_wrong=bool(head_wrong[i]))
            for i in lost.nonzero().flatten().tolist()]


def fit(model, texts, targets, *, taper=False):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    query = torch.arange(len(texts)), torch.tensor([len(t.encode()) - 1 for t in texts])
    counts = []
    late = dict(regressions=0, prevented=0, keep_wins=0, keep_losses=0, persistent=[])
    for update in range(1, 121):
        if taper and update > 60:
            optimizer.param_groups[0]["lr"] = 0.005 * ((121 - update) / 60)
        optimizer.zero_grad()
        logits, steps = model(texts)
        before = logits.argmax(1) == targets
        counts.append(int(before.sum()))
        loss = cross_entropy(logits, targets)
        loss.backward()
        if update > 100:
            old_head = model.head.detach().clone()
        optimizer.step()
        if update > 100:
            # Same new parameters, different selection time. Neither affects training.
            with torch.no_grad():
                masks = [s["support"] for s in steps]
                kept, fixed_steps = model(texts, replay=masks)
                fresh, _ = model(texts)
                if not model.q.requires_grad and not torch.equal(kept, fresh):
                    raise AssertionError("Projection-only training changed routes")
                keep = kept.argmax(1) == targets
                change = fresh.argmax(1) == targets
                late["regressions"] += int((before & ~change).sum())
                late["prevented"] += int((before & ~change & keep).sum())
                late["keep_wins"] += int((keep & ~change).sum())
                late["keep_losses"] += int((~keep & change).sum())
                late["persistent"].extend(crossed_losses(
                    update, before & ~change & ~keep, targets, steps[-1]["states"][query],
                    fixed_steps[-1]["states"][query], old_head, model.head))
    counts.append(int(change.sum()))
    late["first_perfect"] = counts.index(len(texts)) if len(texts) in counts else None
    return fresh, late


def edits(texts, pos):
    for text in texts:
        if pos >= len(text) - 1:
            yield text
            continue
        new = chr(65 + (ord(text[pos]) - 65 + 1) % int(text[:2]))
        yield text[:pos] + new + text[pos+1:]


@torch.no_grad()
def diagnostics(model, texts, targets, logits, steps, **options):
    batch = torch.arange(len(texts))
    end = torch.tensor([len(t)-1 for t in texts])
    routes = torch.stack([s["support"] for s in steps])
    mass = torch.stack([s["self_mass"] for s in steps])
    base = steps[-1]["states"][batch, end]
    changed = []
    for pos in range(2, max(map(len, texts))-1):
        prompts = list(edits(texts, pos))
        if "self_mass" in options:
            # Donor keys stay fixed. The adaptive recipient sees the edit.
            options["self_mass"] = [t["self_mass"] for t in model(prompts)[1]]
        _, edited = model(prompts, **options)
        state = edited[-1]["states"][batch, end]
        changed.append((state != base).any(-1))
    changed = torch.stack(changed, dim=1).numpy()
    observations, odd = [], []
    for i, text in enumerate(texts):
        size = len(text)
        seen, coverage, witness = visible_conflicts(text, routes[:, i, :size, :size].numpy())
        path = seen[2:-1]
        affected = changed[i, :len(path)]
        if witness:
            odd.append(i)
        observations.append([coverage, affected.reshape(-1, 2).all(1).mean(),
                             (~path).sum(), (~path & affected).sum()])
    replaced = (routes[:-1] & ~routes[1:]).sum().item()
    correct = (logits.argmax(1) == targets).nonzero().flatten().tolist()
    return dict(
        **summary(np.array(observations)), correct=len(correct), correct_ids=correct,
        odd_ids=odd, turnover=round(replaced / routes[:-1].sum().item(), 6),
        self_final=mass[:, batch, end].mean(1).numpy().round(6).tolist(),
        self_except_first=(mass[:, :, 1:].sum((1, 2)) / end.sum()).numpy().round(6).tolist())


@torch.no_grad()
def audit(model, texts, targets, ids):
    report = {}
    adaptive, trace = model(texts)
    masks = torch.stack([t["support"] for t in trace])
    for mode, options in (("adaptive", {}), ("frozen", dict(freeze=True)),
                          ("replay", dict(replay=masks[:, ids]))):
        logits, steps = (adaptive, trace) if mode == "adaptive" else model(texts, **options)
        report[mode] = diagnostics(model, texts, targets, logits, steps, **options)
    if (report["replay"]["off_path_changes"] or
            report["replay"]["constraint_coverage"] != report["adaptive"]["constraint_coverage"]):
        raise AssertionError("Replay violated path or edit invariants")
    return report, masks


def fit_and_reload(model, texts, targets, checkpoint, *, taper):
    logits, late = fit(model, texts, targets, taper=taper)
    torch.save(dict(config=asdict(model.cfg), state=model.state_dict()), checkpoint)
    saved = torch.load(checkpoint, weights_only=True)
    config = Config(**saved["config"])
    restored = Decoder(config, initial_parameters(config))
    restored.load_state_dict(saved["state"])
    with torch.no_grad():
        if not torch.equal(restored(texts)[0], logits):
            raise AssertionError("Reloaded logits changed")
    return restored, logits, late


def experiment(cfg, texts, targets, ids, checkpoint):
    model = Decoder(cfg, initial_parameters(cfg))
    verify(model, texts)
    before, initial = audit(model, texts, targets, ids)
    restored, logits, late = fit_and_reload(model, texts, targets, checkpoint, taper=False)
    after, final = audit(restored, texts, targets, ids)
    control = Decoder(cfg, initial_parameters(cfg)).requires_grad_(False)
    control.head.requires_grad_(True)
    head, head_late = fit(control, texts, targets)
    _, tapered, taper_late = fit_and_reload(
        Decoder(cfg, initial_parameters(cfg)), texts, targets,
        checkpoint.with_suffix(".taper.pt"), taper=True)
    taper = dict(correct_ids=(tapered.argmax(1) == targets).nonzero().flatten().tolist(),
                 loss=round(cross_entropy(tapered, targets).item(), 6), late=taper_late)
    return dict(seed=cfg.seed, before=before, after=after, late=late, head_late=head_late,
                taper=taper,
                replaced_since_init=round((initial & ~final).sum().item()/initial.sum().item(), 6),
                head_correct=int((head.argmax(1) == targets).sum()),
                head_loss=round(cross_entropy(head, targets).item(), 6),
                full_loss=round(cross_entropy(logits, targets).item(), 6))


def batch_report(rows, seeds):
    texts = [r["text"] for r in rows]
    targets = torch.tensor([ord(str(r["label"])) for r in rows])
    ids = donors(rows)
    output = Path("runs/tiny")
    output.mkdir(parents=True, exist_ok=True)
    results = [experiment(Config(seed=seed), texts, targets, ids, output / f"{seed}.pt")
               for seed in seeds]
    passed = all(r["after"]["adaptive"]["correct"] == len(rows) for r in results)
    taper_passed = all(len(r["taper"]["correct_ids"]) == len(rows) for r in results)
    return dict(pairs=sorted({r["pair"] for r in rows}), donors=ids, rows=len(rows),
                energy=ENERGY, passed=passed, taper_passed=taper_passed, results=results)


def main():
    torch.set_num_threads(1)
    first, second = tiny_batch(), tiny_batch(1)
    if {r["family"] for r in first} & {r["family"] for r in second}:
        raise AssertionError("Repeated training batch contains an original family")
    report = batch_report(first, range(17, 27))
    report["repeat"] = batch_report(second, range(27, 37))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
