"""Run the unchanged E1c training-only command and compare its recorded outputs.

Usage (from the repository root):
  python docs/reproductions/e1c/check.py inputs
  python docs/reproductions/e1c/check.py run runs/e1c/run.txt runs/e1c/run.json
  python docs/reproductions/e1c/check.py compare RUN RUN_OBS REPEAT REPEAT_OBS [--markdown]
"""
import base64
import json
import math
import os
import platform
import re
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
HERE = Path(__file__).resolve().parent
TRAIN_SHA = "132a1439c691e97942b974a90da12847c646ea27825d9cf0f1d1b9f8743e6da0"
MANIFEST_SHA = "6c51ebf3ff27dfdb300126122a011d0c23eb0f0762e83f0914baad65a713644d"
GROUPED_SHA = "1684ef6e53422c306e5c6944f636d83e47f093224ebd4ee09c658cfd66c249cc"
COMMAND_SHA = "b704915ad11fe847bd9834c4545e746f1a38514b4400134ef9f02e6bae5faa66"
REFERENCE_SHA = "48ac485de5d557eafcb4e3879f1d5e546bf0b4fa91a54b3a8186e44b744fd2ef"
SEEDS = list(range(37, 47))
N = 1336


def digest(data):
    return sha256(data).hexdigest()


def encoded(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True).encode()


def dump(value):
    return json.dumps(value, indent=2, allow_nan=False) + "\n"


def command():
    doc = (ROOT / "docs/trained-routing.md").read_text()
    part = doc.split("Run the [training-only follow-up]", 1)[1]
    code = part.split("python - <<'PY'\n", 1)[1].split("\nPY\n", 1)[0] + "\n"
    if digest(code.encode()) != COMMAND_SHA:
        raise ValueError("The training-only follow-up command differs from 168ea3b")
    return code


def load():
    manifest_raw = (ROOT / "examples/joint-manifest.json").read_bytes()
    raw = (ROOT / "runs/joint/train.jsonl").read_bytes()
    manifest = json.loads(manifest_raw)
    if digest(manifest_raw) != MANIFEST_SHA:
        raise ValueError("Joint manifest digest differs")
    if digest(raw) != TRAIN_SHA or manifest["jsonl_sha256"]["train"] != TRAIN_SHA:
        raise ValueError("Training input digest differs")
    lines = raw.splitlines(keepends=True)
    original = [json.loads(line) for line in raw.splitlines()]
    pairs = {}
    for i, row in enumerate(original):
        pairs.setdefault(row["pair"], []).append(i)
    order = [i for indices in pairs.values() for i in indices]
    grouped = [original[i] for i in order]
    grouped_raw = b"".join(lines[i] for i in order)
    return original, pairs, order, grouped, grouped_raw


def describe(rows):
    real = padding = 0
    batches = []
    for start in range(0, len(rows), 16):
        batch = rows[start:start + 16]
        lengths = [len(r["text"].encode()) for r in batch]
        pad = max(lengths) * len(lengths) - sum(lengths)
        real += sum(lengths)
        padding += pad
        labels = Counter(r["label"] for r in batch)
        batches.append(dict(rows=len(batch), no=labels[0], yes=labels[1],
                            other=sum(v for k, v in labels.items() if k not in (0, 1)),
                            input_bytes=sum(lengths), padding=pad))
    return dict(input_bytes_two_epochs=2 * real, padding_two_epochs=2 * padding,
                dense_positions_two_epochs=2 * (real + padding), batches=batches)


def inspect_inputs():
    command()
    original, pairs, order, grouped, grouped_raw = load()
    expected_order = []
    seen = set()
    for row in original:
        if row["pair"] not in seen:
            seen.add(row["pair"])
            expected_order.extend(i for i, r in enumerate(original) if r["pair"] == row["pair"])
    groups = [grouped[i:i + 8] for i in range(0, len(grouped), 8)]
    pair_ids = [g[0]["pair"] for g in groups]
    checks = dict(
        row_count=len(original) == len(grouped) == N,
        permutation=sorted(order) == list(range(N)),
        first_appearance_order=order == expected_order,
        pairs=len(pairs) == 167 and len(set(pair_ids)) == 167 and all(
            len(g) == 8 and len({r["pair"] for r in g}) == 1 and
            Counter(r["label"] for r in g) == Counter({0: 4, 1: 4}) for g in groups),
        grouped_digest=digest(grouped_raw) == GROUPED_SHA,
    )
    g, f = describe(grouped), describe(original)
    gb = g["batches"]
    checks["batch_balance"] = (
        len(gb) == 84
        and all((b["rows"], b["no"], b["yes"], b["other"]) == (16, 8, 8, 0) for b in gb[:83])
        and (gb[83]["rows"], gb[83]["no"], gb[83]["yes"], gb[83]["other"]) == (8, 4, 4, 0))
    checks["byte_totals"] = (
        (g["input_bytes_two_epochs"], g["padding_two_epochs"]) == (70192, 1312)
        and (f["input_bytes_two_epochs"], f["padding_two_epochs"]) == (70192, 1952))
    def summary(d):
        return {k: v for k, v in d.items() if k != "batches"} | dict(batches_per_epoch=len(d["batches"]))
    return dict(
        train_sha256=TRAIN_SHA, manifest_sha256=MANIFEST_SHA,
        grouped_sha256=digest(grouped_raw), command_sha256=COMMAND_SHA,
        rows=len(grouped), pairs=len(pairs), pair_order=pair_ids,
        checks=checks, grouped=summary(g), file_order=summary(f),
        grouped_batches_per_epoch=gb, file_order_final_batch=f["batches"][-1])


def run(stdout_path, observation_path):
    inputs = inspect_inputs()
    if not all(inputs["checks"].values()):
        raise ValueError(f"Input checks failed: {inputs['checks']}")
    import numpy as np
    import torch
    import rtt_train
    from dataclasses import asdict
    from rtt_train import validation

    _, _, _, grouped, grouped_raw = load()
    allowed = {r["text"] for r in grouped}
    records = []
    current = None
    opened = set()

    def audit(event, args):
        if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            p = os.fsdecode(args[0])
            resolved = Path(p).resolve()
            try:
                rel = resolved.relative_to(ROOT)
            except ValueError:
                return
            if rel.parts and (rel.parts[0] in ("runs", "examples")):
                opened.add(str(rel))

    sys.addaudithook(audit)
    original_train = validation.train
    original_forward = rtt_train.Decoder.forward
    original_loss = validation.cross_entropy
    original_step = torch.optim.Adam.step

    def forward(self, texts, *args, **kwargs):
        if any(t not in allowed for t in texts):
            raise ValueError("Non-training input refused")
        out = original_forward(self, texts, *args, **kwargs)
        if current is None:
            raise ValueError("Unexpected forward pass outside a fit")
        logits, traces = out
        phase = "training" if torch.is_grad_enabled() else "evaluation"
        lengths = [len(t.encode()) for t in texts]
        c = current
        c[phase].append(list(texts))
        c[phase + "_totals"]["input_bytes"] += sum(lengths)
        c[phase + "_totals"]["padding"] += max(lengths) * len(lengths) - sum(lengths)
        c["logits_layouts"].add((str(logits.device), str(logits.dtype), int(logits.shape[-1]),
                                 len(traces), tuple(sorted(kwargs)), len(args)))
        if phase == "evaluation":
            c["evaluation_predictions"].extend(logits.argmax(1).tolist())
        return out

    def loss(logits, targets, *args, **kwargs):
        current["loss_targets"].extend(targets.tolist())
        current["loss_widths"].add(int(logits.shape[-1]))
        return original_loss(logits, targets, *args, **kwargs)

    def step(self, *args, **kwargs):
        if current is None:
            raise ValueError("Unexpected optimizer step")
        current["learning_rates"].append(float(self.param_groups[0]["lr"]))
        current["optimizer_types"].add(type(self).__name__)
        return original_step(self, *args, **kwargs)

    def train(model, texts, targets, *args, **kwargs):
        nonlocal current
        params = list(model.parameters())
        current = dict(
            config=asdict(model.cfg), texts_sha256=digest(encoded(list(texts))),
            targets=targets.tolist(), training=[], evaluation=[],
            training_totals=dict(input_bytes=0, padding=0),
            evaluation_totals=dict(input_bytes=0, padding=0),
            logits_layouts=set(), evaluation_predictions=[], loss_targets=[],
            loss_widths=set(), learning_rates=[], optimizer_types=set(),
            parameters=sum(p.numel() for p in params),
            parameter_layouts=sorted({(str(p.device), str(p.dtype)) for p in params}),
            threads=torch.get_num_threads(), train_args=list(args), train_kwargs=dict(kwargs),
            head_initially_zero=bool((model.head == 0).all()),
            options=[model.meeting_bias, model.conflict_offset, model.match_gain])
        c = current
        correct = original_train(model, texts, targets, *args, **kwargs)
        # The command performs its own final counting pass after train() returns.
        c["train_correct"] = correct
        records.append(c)
        return correct

    validation.train = train
    validation.cross_entropy = loss
    rtt_train.Decoder.forward = forward
    torch.optim.Adam.step = step
    import contextlib
    with open(stdout_path, "w") as stream, contextlib.redirect_stdout(stream):
        exec(compile(command(), "docs/trained-routing.md:training-only-follow-up", "exec"),
             {"__name__": "__main__"})
    validation.train = original_train
    validation.cross_entropy = original_loss
    rtt_train.Decoder.forward = original_forward
    torch.optim.Adam.step = original_step

    fits = []
    for c in records:
        training = c.pop("training")
        evaluation = c.pop("evaluation")
        predictions = c.pop("evaluation_predictions")
        batches = [len(b) for b in training]
        c["targets_sha256"] = digest(encoded(c.pop("targets")))
        c["loss_targets_sha256"] = digest(encoded(c.pop("loss_targets")))
        fits.append(c | dict(
            training_batch_sizes=batches,
            training_texts_sha256=digest(encoded([t for b in training for t in b])),
            evaluation_batch_sizes=[len(b) for b in evaluation],
            evaluation_texts_sha256=digest(encoded([t for b in evaluation for t in b])),
            evaluation_predictions=[base64.b64encode(bytes(predictions[i:i + N])).decode()
                                    for i in range(0, len(predictions), N)],
            logits_layouts=sorted([list(x[:4]) + [list(x[4]), x[5]] for x in c["logits_layouts"]]),
            loss_widths=sorted(c["loss_widths"]),
            optimizer_types=sorted(c["optimizer_types"]),
            parameter_layouts=[list(x) for x in c["parameter_layouts"]]))
    environment = dict(
        platform=platform.platform(), machine=platform.machine(), python=platform.python_version(),
        numpy=np.__version__, torch=torch.__version__, torch_threads=torch.get_num_threads(),
        thread_env={k: os.environ.get(k) for k in
                    ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    # Python audit hooks see the output redirection file, which may differ by output path.
    data_files = sorted(p for p in opened if p.startswith("examples/") or
                        p.startswith("runs/joint/") or p in
                        ("runs/test.jsonl", "runs/validation.jsonl", "runs/larger.jsonl"))
    Path(observation_path).write_text(dump(dict(
        inputs=inputs, environment=environment, data_files=data_files, fits=fits)))


def expected_protocol():
    _, _, _, grouped, _ = load()
    inputs = inspect_inputs()
    texts = [r["text"] for r in grouped]
    labels = [ord(str(r["label"])) for r in grouped]
    sizes = [16] * 83 + [8]
    rates = [0.005] * 84 + [0.005 * ((84 - i) / 84) for i in range(84)]
    fits = []
    for seed in SEEDS:
        fits.append(dict(
            config=dict(width=24, steps=4, k=3, gain=1.0, seed=seed),
            texts_sha256=digest(encoded(texts)), targets_sha256=digest(encoded(labels)),
            training_totals=dict(input_bytes=70192, padding=1312),
            evaluation_totals=dict(input_bytes=70192, padding=1312),
            loss_targets_sha256=digest(encoded(labels * 2)), loss_widths=[256], learning_rates=rates,
            optimizer_types=["Adam"], parameters=17280,
            parameter_layouts=[["cpu", "torch.float64"]], threads=1,
            train_args=[], train_kwargs={}, head_initially_zero=True,
            options=[None, None, None], training_batch_sizes=sizes * 2,
            training_texts_sha256=digest(encoded(texts * 2)),
            evaluation_batch_sizes=sizes * 2,
            evaluation_texts_sha256=digest(encoded(texts * 2)),
            logits_layouts=[["cpu", "torch.float64", 256, 4, [], 0]]))
    return inputs, fits


def differences(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in a:
            p = f"{path}.{k}" if path else str(k)
            if k not in b:
                out.append(dict(path=p, reference=a[k], problem="missing in Linux/actual"))
            else:
                out.extend(differences(a[k], b[k], p))
        for k in b:
            if k not in a:
                p = f"{path}.{k}" if path else str(k)
                out.append(dict(path=p, actual=b[k], problem="missing in reference"))
        return out
    if isinstance(a, list) and isinstance(b, list):
        out = []
        for i in range(max(len(a), len(b))):
            p = f"{path}[{i}]"
            if i >= len(a):
                out.append(dict(path=p, actual=b[i], problem="missing in reference"))
            elif i >= len(b):
                out.append(dict(path=p, reference=a[i], problem="missing in Linux/actual"))
            else:
                out.extend(differences(a[i], b[i], p))
        return out
    if a == b and (isinstance(a, bool) == isinstance(b, bool)):
        return []
    return [dict(path=path, reference=a, actual=b)]


def summarize(rows, labels=None):
    result = []
    for row in rows:
        seed, correct, no, yes = (row[k] for k in ("seed", "correct", "no", "yes"))
        item = dict(seed=seed, correct=correct, no=no, yes=yes,
                    other=N - no - yes, gain_pp=100 * (correct - 668) / N,
                    both_answers=no > 0 and yes > 0)
        if labels is not None:
            pred = row["predictions"]
            item["other_bytes"] = {str(k): v for k, v in sorted(Counter(pred).items())
                                   if k not in (48, 49)}
        result.append(item)
    gains = [r["gain_pp"] for r in result]
    m, sd = mean(gains), stdev(gains)
    five = m >= 5
    both = len(result) == 10 and all(r["both_answers"] for r in result)
    return dict(seeds=result, mean_accuracy_pct=100 * mean([r["correct"] for r in rows]) / N,
                mean_paired_gain_pp=m, sample_sd_pp=sd,
                decision=dict(mean_at_least_5pp=five, both_answers_all_seeds=both,
                              promote_to_validation=five and both))


def reference():
    raw = (HERE / "reference.md").read_bytes()
    if digest(raw) != REFERENCE_SHA:
        raise ValueError("Pinned reference differs")
    text = raw.decode()
    rows = []
    for line in text.splitlines():
        if re.match(r"^\| \d+ \|", line):
            cells = [c.strip().replace(",", "") for c in line.strip().strip("|").split("|")]
            if len(cells) != 5:
                raise ValueError(f"Unexpected reference row: {line}")
            seed, correct, no, yes = map(int, cells[:4])
            rows.append(dict(seed=seed, correct=correct, no=no, yes=yes, published_gain=cells[4]))
    if [r["seed"] for r in rows] != SEEDS:
        raise ValueError("Reference seeds differ")
    match = re.search(r"mean training accuracy was ([\d.]+)%, a paired gain of ([\d.]+) "
                      r"percentage points \(sample SD ([\d.]+)\)", text)
    if not match:
        raise ValueError("Reference summary missing")
    out = summarize(rows)
    for item, row in zip(out["seeds"], rows):
        item["published_gain"] = row["published_gain"]
    out["published"] = dict(mean_accuracy_pct=match[1], mean_paired_gain_pp=match[2],
                            sample_sd_pp=match[3])
    return out


def parse_stdout(data):
    lines = data.decode().splitlines()
    if len(lines) != 12:
        raise ValueError(f"Expected 12 output lines, found {len(lines)}")
    p = re.fullmatch(r"padding (\d+)", lines[0])
    end = re.fullmatch(r"paired points (\S+) (\S+)", lines[-1])
    if not p or not end:
        raise ValueError("Malformed padding or paired summary")
    rows = []
    for line in lines[1:-1]:
        parts = line.split()
        if len(parts) != 4 or not all(re.fullmatch(r"\d+", x) for x in parts):
            raise ValueError(f"Malformed seed row: {line}")
        seed, correct, no, yes = map(int, parts)
        rows.append(dict(seed=seed, correct=correct, no=no, yes=yes))
    if [r["seed"] for r in rows] != SEEDS:
        raise ValueError("Output seeds are not 37 through 46 in order")
    stats = [float(end[1]), float(end[2])]
    if not all(math.isfinite(x) for x in stats):
        raise ValueError("Nonfinite paired summary")
    return int(p[1]), rows, stats


def check_run(stdout_path, obs_path, inputs, expected):
    padding, rows, stats = parse_stdout(Path(stdout_path).read_bytes())
    obs = json.loads(Path(obs_path).read_text())
    problems = []
    def check(a, b, path):
        for d in differences(a, b, path):
            problems.append(d)
    if set(obs) != {"inputs", "environment", "data_files", "fits"}:
        raise ValueError("Unexpected observation fields")
    check(inputs, obs["inputs"], "inputs")
    if not all(v is True for v in inputs["checks"].values()):
        problems.append(dict(path="inputs.checks", actual=inputs["checks"]))
    check(1312, padding, "stdout.padding")
    check(["examples/joint-manifest.json", "runs/joint/train.jsonl"], obs["data_files"], "data_files")
    env = obs["environment"]
    check(dict(torch_threads=1, thread_env={k: "1" for k in
          ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}),
          {k: env.get(k) for k in ("torch_threads", "thread_env")}, "environment")
    fits = obs["fits"]
    if len(fits) != 10:
        raise ValueError(f"Expected 10 fits, found {len(fits)}")
    _, _, _, grouped, _ = load()
    labels = [ord(str(r["label"])) for r in grouped]
    for i, (fit, exp, row) in enumerate(zip(fits, expected, rows)):
        protocol = {k: v for k, v in fit.items()
                    if k not in ("train_correct", "evaluation_predictions")}
        check(exp, protocol, f"fits[{i}]")
        encoded_passes = fit["evaluation_predictions"]
        if len(encoded_passes) != 2:
            raise ValueError(f"Fit {i}: expected two evaluation passes")
        passes = [list(base64.b64decode(p, validate=True)) for p in encoded_passes]
        if any(len(p) != N for p in passes):
            raise ValueError(f"Fit {i}: each evaluation pass must contain {N} predictions")
        check(passes[0], passes[1], f"fits[{i}].evaluation_passes")
        pred = passes[1]
        measured = dict(seed=fit["config"]["seed"],
                        correct=sum(int(p == y) for p, y in zip(pred, labels)),
                        no=pred.count(48), yes=pred.count(49))
        check(row, measured, f"fits[{i}].stdout_counts")
        check(measured["correct"], fit["train_correct"], f"fits[{i}].train_correct")
        row["predictions"] = pred
    summary = summarize(rows, labels)
    check([summary["mean_paired_gain_pp"], summary["sample_sd_pp"]], stats, "stdout.paired_points")
    return summary, obs, problems


def comparable(summary):
    return dict(
        seeds=[{k: r[k] for k in ("seed", "correct", "no", "yes", "other", "gain_pp", "both_answers")}
               for r in summary["seeds"]],
        mean_accuracy_pct=summary["mean_accuracy_pct"],
        mean_paired_gain_pp=summary["mean_paired_gain_pp"],
        sample_sd_pp=summary["sample_sd_pp"],
        decision=summary["decision"])


def compare(args):
    result = dict(protocol_problems=[], verdict="protocol mismatch: interpretation stopped")
    try:
        inputs, expected = expected_protocol()
        ref = reference()
        first, obs1, p1 = check_run(args[0], args[1], inputs, expected)
        second, obs2, p2 = check_run(args[2], args[3], inputs, expected)
        result["protocol_problems"] = (
            [dict(run="primary", **p) for p in p1] + [dict(run="repeat", **p) for p in p2])
        for r in ref["seeds"]:
            if r["published_gain"] != f'{r["gain_pp"]:+.2f}':
                result["protocol_problems"].append(dict(path=f'reference.seed{r["seed"]}.published_gain',
                                                        reference=r["published_gain"]))
        pub = {k: f"{ref[k]:.2f}" for k in ref["published"]}
        result["protocol_problems"].extend(differences(ref["published"], pub, "reference.published"))
    except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
        result["protocol_problems"].append(dict(problem=f"{type(e).__name__}: {e}"))
        return result
    if result["protocol_problems"]:
        return result

    discrepancies = differences(comparable(ref), comparable(first))
    repeat = []
    for name, a, b in (("stdout", args[0], args[2]), ("observations", args[1], args[3])):
        ba, bb = Path(a).read_bytes(), Path(b).read_bytes()
        if ba != bb:
            detail = dict(artifact=name, primary_sha256=digest(ba), repeat_sha256=digest(bb))
            if name == "observations":
                detail["differences"] = differences(obs1, obs2)
            else:
                detail["primary"] = ba.decode()
                detail["repeat"] = bb.decode()
            repeat.append(detail)
    same_decision = ref["decision"] == first["decision"]
    if not same_decision:
        verdict = "decision not reproduced"
    elif discrepancies or repeat:
        verdict = "decision reproduced with discrepancies"
    else:
        verdict = "reproduced exactly"
    result.update(
        verdict=verdict,
        inputs={k: v for k, v in inputs.items() if k != "grouped_batches_per_epoch"},
        execution_per_fit=dict(fits=10, training_updates=168, epochs=2, training_batches=[16, 8],
                               optimizer="Adam", initial_lr=0.005, readout="unrestricted 256-byte argmax",
                               precision="CPU float64", threads=1),
        reference=ref, linux=first, discrepancies=discrepancies,
        same_host_identical=not repeat, repeat_discrepancies=repeat,
        sha256={name: dict(primary=digest(Path(a).read_bytes()), repeat=digest(Path(b).read_bytes()))
                for name, a, b in (("stdout", args[0], args[2]), ("observations", args[1], args[3]))})
    return result


def markdown(c):
    if c["protocol_problems"]:
        return "Verdict: **protocol mismatch: interpretation stopped**.\n\n" + "".join(
            f"- {json.dumps(p)}\n" for p in c["protocol_problems"])
    ref, linux = c["reference"], c["linux"]
    inp = c["inputs"]
    out = [
        f'Verdict: **{c["verdict"]}** (retraining reproduction, not identical-checkpoint comparison).',
        "",
        f'Input SHA-256: `{inp["train_sha256"]}`; grouped rows SHA-256: `{inp["grouped_sha256"]}`. '
        f'{inp["rows"]} rows, {inp["pairs"]} pairs. Input checks: '
        + ", ".join(f"{k}={v}" for k, v in inp["checks"].items()) + ".",
        "",
        "| Order | Batches per epoch | Input bytes, two epochs | Padding, two epochs | Dense positions, two epochs |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in ("file_order", "grouped"):
        d = inp[name]
        out.append(f'| {name} | {d["batches_per_epoch"]} | {d["input_bytes_two_epochs"]:,} | '
                   f'{d["padding_two_epochs"]:,} | {d["dense_positions_two_epochs"]:,} |')
    out += [
        "",
        "Each of the 83 full grouped batches contains 8 no and 8 yes labels; the final batch contains 4 and 4.",
        "",
        "| Seed | Correct, Mac / Linux | No, Mac / Linux | Yes, Mac / Linux | Other, Mac / Linux | Linux other bytes | Gain pp, Mac / Linux |",
        "| ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for a, b in zip(ref["seeds"], linux["seeds"]):
        other = ", ".join(f"{k}: {v}" for k, v in b["other_bytes"].items()) or "none"
        out.append(f'| {a["seed"]} | {a["correct"]} / {b["correct"]} | {a["no"]} / {b["no"]} | '
                   f'{a["yes"]} / {b["yes"]} | {a["other"]} / {b["other"]} | {other} | '
                   f'{a["gain_pp"]:+.4f} / {b["gain_pp"]:+.4f} |')
    out += ["", "| Paired against 668 hits per seed | Mac reference | Linux |", "| --- | ---: | ---: |"]
    for name, key in (("Mean training accuracy (%)", "mean_accuracy_pct"),
                      ("Mean paired gain (pp)", "mean_paired_gain_pp"),
                      ("Sample SD (pp)", "sample_sd_pp")):
        out.append(f"| {name} | {ref[key]:.12f} | {linux[key]:.12f} |")
    out += ["", "| Decision | Mac reference | Linux |", "| --- | --- | --- |"]
    for key in ref["decision"]:
        out.append(f'| {key} | {ref["decision"][key]} | {linux["decision"][key]} |')
    out += ["", f'Discrepancies against the Mac reference: {len(c["discrepancies"])}. '
            f'Same-host repeat byte-identical: {c["same_host_identical"]}.']
    for d in c["discrepancies"]:
        out.append(f"- {json.dumps(d)}")
    if not c["same_host_identical"]:
        out.append("- Repeat differences are recorded in comparison.json.")
    return "\n".join(out) + "\n"


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "inputs" and not args:
        result = inspect_inputs()
        print(dump(result), end="")
        raise SystemExit(0 if all(result["checks"].values()) else 1)
    elif mode == "run" and len(args) == 2:
        run(*args)
    elif mode == "compare" and (len(args) == 4 or (len(args) == 5 and args[4] == "--markdown")):
        result = compare(args[:4])
        print(markdown(result) if len(args) == 5 else dump(result), end="")
        raise SystemExit(1 if result["protocol_problems"] else 0)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
