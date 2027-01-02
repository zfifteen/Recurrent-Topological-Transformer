"""Recount the paired-name gate and time final two-hop predictions."""
import csv
from hashlib import sha256
import json
from math import isfinite, sqrt
from statistics import mean, stdev
from time import perf_counter, process_time

import torch

from retrieval import LETTERS
from rtt_train.paired_rename import ROOT, SEEDS, STEPS, dense, panel
from rtt_train.patterns import guesses, reference
from rtt_train.retrieval_report import read
from rtt_train.two_hop_report import meets


def by_start(data, predictions):
    if predictions.keys() != dict(data).keys():
        raise ValueError("Wrong evaluation panel")
    counts = [[0]*8 for _ in "12"]
    for t, a in data:
        counts[int(t[17])-1][ord(t[16])-65] += predictions[t] == a
    return counts


def interval(values):
    m = mean(values)
    radius = 2.2621571628540993 * stdev(values) / sqrt(10)
    return [m, m-radius, m+radius]


def decision(records):
    if set(records) != set(SEEDS):
        raise ValueError("Expected ten seeds")
    passed = [s for s in SEEDS if all(meets(records[s]["hits"][i]) for i in (56000, 64000))]
    rates = [100*records[s]["hits"][64000][1]/1280 for s in SEEDS]
    return dict(successes=passed, passed=len(passed) >= 8, two_pct=interval(rates))


def matrix_flops(passes):
    # Q, K, V, O, up, down, scores, weighted values, full output head.
    n, d = 19, 32
    return 2*(passes*(6*n*d*d + 2*n*n*d) + d*256)


@torch.inference_mode()
def measure(model, data, predictions, policy):
    texts = [t for t, a in data if t[17] == "2"]
    model.eval()
    logits, trace = model(texts[:48], **policy)
    reference(model, texts[0], logits, trace, **policy)
    cpu, wall = process_time(), perf_counter()
    output = "".join(guesses(model(texts[i:i+48], **policy)[0])
                     for i in range(0, len(texts), 48))
    cpu, wall = process_time()-cpu, perf_counter()-wall
    if output != "".join(predictions[t] for t in texts):
        raise ValueError("Timed predictions changed")
    return dict(cpu_s=cpu, wall_s=wall, matrix_flops_each=matrix_flops(model.cfg.steps))


def audit(directory, arm, seed, data, model, policy):
    with (directory / "loss.csv").open() as f:
        rows = csv.reader(f)
        if next(rows) != ["update", "one", "two", "symmetric_kl"]:
            raise ValueError("Loss schema")
        for i, (step, *values) in enumerate(rows, 1):
            if int(step) != i or len(values) != 3 or not all(isfinite(float(v)) for v in values):
                raise ValueError("Invalid training log")
        if i != 64000:
            raise ValueError("Incomplete training log")
    counts, hits, files, digests = {}, {}, {}, {}
    for step in STEPS:
        file = directory / f"{step}.pt"
        files[step] = sha256(file.read_bytes()).hexdigest()
        state = torch.load(file, weights_only=True, map_location="cpu")
        opt = state["optimizer"]
        if ((state["arm"], state["seed"], state["step"]) != (arm, seed, step)
                or len(opt["state"]) != len(list(model.parameters()))
                or any(s["step"].item() != step for s in opt["state"].values())
                or opt["param_groups"][0]["lr"] != .001):
            raise ValueError("Wrong checkpoint or Adam state")
        model.load_state_dict(state["model"])
        digests[step] = state["data_sha256"]
        pred = read(directory / f"{step}.csv")
        counts[step] = by_start(data, pred)
        hits[step] = list(map(sum, counts[step]))
    return dict(hits=hits, by_start=counts, checkpoint_sha256=files,
                data_sha256=digests, fit_cpu_s=state["cpu"], fit_wall_s=state["wall"],
                inference=measure(model, data, pred, policy))


def gate_report():
    torch.set_num_threads(1)
    data, _ = panel()
    records = {s: audit(ROOT / f"full-{s}", "full", s, data, dense(s), {}) for s in SEEDS}
    return dict(**decision(records), seeds=records, report_cpu_s=process_time())


if __name__ == "__main__":
    result = gate_report()
    with (ROOT / "gate.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(result["successes"], result["passed"], result["two_pct"], process_time())
