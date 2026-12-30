"""E1b: compare a Linux retraining report with examples/trained-routing.json.

Usage: python docs/reproductions/e1b/compare.py REFERENCE LINUX [--markdown]
Prints a JSON comparison (default) or Markdown tables generated from the same data.
Every number is computed from the two reports; nothing is typed by hand.
"""
import json
import sys

CONDITIONS = ("adaptive", "frozen", "replay", "shuffled")
DISCRETE = {"correct", "correct_ids", "odd_ids", "off_path_letters", "off_path_changes"}
TOL = {"before": 1e-6, "after": 1e-3}


def flatten(x, prefix=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flatten(v, f"{prefix}.{k}" if prefix else k)
    elif isinstance(x, list) and x and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in x) \
            and not prefix.endswith(("odd_ids", "correct_ids")) and prefix.split(".")[-1] != "donors":
        for i, v in enumerate(x):
            yield f"{prefix}[{i}]", v
    else:
        yield prefix, x


def decision(report):
    fz = report["adaptive_minus"]["frozen"]
    s = report["scores"]
    return {
        "mean_at_least_5pp": fz["mean_pp"] >= 5,
        "crossed_lower_bound_positive": fz["crossed_ci95_pp"][0] > 0,
        "adaptive_joint_above_50pct": s["adaptive"]["joint_balanced_pct"] > 50,
        "adaptive_joint_above_shuffled": s["adaptive"]["joint_balanced_pct"] > s["shuffled"]["joint_balanced_pct"],
    }


def compare(ref, lin):
    out = {"kind": "retraining reproduction (not identical-checkpoint comparison)"}
    out["protocol"] = {
        "seeds_reference": [r["seed"] for r in ref["runs"]],
        "seeds_linux": [r["seed"] for r in lin["runs"]],
        "donors_identical": ref["donors"] == lin["donors"],
        "donor_count": len(lin["donors"]),
        "energy_identical": ref["energy"] == lin["energy"],
        "top_level_keys_identical": sorted(ref) == sorted(lin),
    }
    counts = []
    for a, b in zip(ref["runs"], lin["runs"]):
        counts.append({"seed": a["seed"],
                       "train_correct": [a["train_correct"], b["train_correct"]],
                       "shuffled_train_correct": [a["shuffled_train_correct"], b["shuffled_train_correct"]]})
    out["training_counts"] = counts
    out["training_count_mismatches"] = sum((c["train_correct"][0] != c["train_correct"][1])
                                           + (c["shuffled_train_correct"][0] != c["shuffled_train_correct"][1])
                                           for c in counts)
    bits = {}
    for mode in CONDITIONS:
        per_seed = []
        for seed, x, y in zip(out["protocol"]["seeds_linux"], ref["scores"][mode]["correct_bits"],
                              lin["scores"][mode]["correct_bits"]):
            diff = [i for i, (p, q) in enumerate(zip(x, y)) if p != q]
            per_seed.append({"seed": seed, "rows": len(y), "reference_correct": x.count("1"),
                             "linux_correct": y.count("1"), "differing_bits": len(diff), "differing_rows": diff})
        bits[mode] = per_seed
    out["correctness_bits"] = bits
    out["total_bits_compared"] = sum(s["rows"] for m in bits.values() for s in m)
    out["total_bits_differing"] = sum(s["differing_bits"] for m in bits.values() for s in m)

    fr, fl = dict(flatten(ref)), dict(flatten(lin))
    out["paths_only_in_reference"] = sorted(set(fr) - set(fl))
    out["paths_only_in_linux"] = sorted(set(fl) - set(fr))
    discrepancies, float_max = [], {"before": 0.0, "after": 0.0}
    for path in sorted(set(fr) & set(fl)):
        a, b = fr[path], fl[path]
        if path.startswith("scores.") and path.endswith("correct_bits"):
            continue  # reported per row above
        if a == b:
            if path.startswith("runs[") or path.startswith("runs."):
                pass
            continue
        entry = {"path": path, "reference": a, "linux": b}
        stage = next((s for s in ("before", "after") if f".{s}." in path), None)
        key = path.split(".")[-1].split("[")[0]
        if stage and key not in DISCRETE and isinstance(a, (int, float)) and isinstance(b, (int, float)):
            d = abs(a - b)
            float_max[stage] = max(float_max[stage], d)
            entry.update(kind=f"float_{stage}", abs_diff=d, within_tolerance=d <= TOL[stage])
        else:
            entry["kind"] = "discrete" if stage else "score_or_contrast"
        discrepancies.append(entry)
    out["float_max_abs_diff"] = float_max
    out["float_tolerance"] = TOL
    out["discrepancies"] = discrepancies
    out["discrepancy_counts"] = {k: sum(e["kind"] == k for e in discrepancies)
                                 for k in ("discrete", "float_before", "float_after", "score_or_contrast")}
    out["decision_reference"], out["decision_linux"] = decision(ref), decision(lin)
    out["decision_prongs_changed"] = [k for k in out["decision_reference"]
                                      if out["decision_reference"][k] != out["decision_linux"][k]]
    exact = (out["training_count_mismatches"] == 0 and out["total_bits_differing"] == 0
             and out["discrepancy_counts"]["discrete"] == 0 and out["discrepancy_counts"]["score_or_contrast"] == 0
             and not out["paths_only_in_reference"] and not out["paths_only_in_linux"]
             and all(e.get("within_tolerance", True) for e in discrepancies))
    if exact:
        verdict = "reproduced exactly"
    elif not out["decision_prongs_changed"]:
        verdict = "decision reproduced with discrepancies"
    else:
        verdict = "decision not reproduced"
    out["verdict"] = verdict
    return out


def fmt(v):
    return json.dumps(v) if isinstance(v, (list, dict)) else str(v)


def markdown(c, ref, lin):
    lines = [f"Verdict: **{c['verdict']}** ({c['kind']}).", ""]
    p = c["protocol"]
    lines += [f"Seeds reference {p['seeds_reference'][0]}-{p['seeds_reference'][-1]}, Linux "
              f"{p['seeds_linux'][0]}-{p['seeds_linux'][-1]}; donors identical: {p['donors_identical']} "
              f"({p['donor_count']} IDs); energy identical: {p['energy_identical']}.", ""]
    lines += ["| Seed | Train correct (Mac / Linux) | Shuffled train correct (Mac / Linux) |", "| ---: | ---: | ---: |"]
    for r in c["training_counts"]:
        lines.append(f"| {r['seed']} | {r['train_correct'][0]} / {r['train_correct'][1]} | "
                     f"{r['shuffled_train_correct'][0]} / {r['shuffled_train_correct'][1]} |")
    lines += ["", "| Condition | Bits compared | Bits differing | Mac correct | Linux correct |", "| --- | ---: | ---: | ---: | ---: |"]
    for mode, seeds in c["correctness_bits"].items():
        lines.append(f"| {mode} | {sum(s['rows'] for s in seeds)} | {sum(s['differing_bits'] for s in seeds)} | "
                     f"{sum(s['reference_correct'] for s in seeds)} | {sum(s['linux_correct'] for s in seeds)} |")
    lines += ["", "| Condition | Raw % (Mac / Linux) | Square balanced % | Joint balanced % |", "| --- | ---: | ---: | ---: |"]
    for mode in CONDITIONS:
        a, b = ref["scores"][mode], lin["scores"][mode]
        lines.append(f"| {mode} | {a['raw_pct']} / {b['raw_pct']} | {a['cycle4_balanced_pct']} / {b['cycle4_balanced_pct']} | "
                     f"{a['joint_balanced_pct']} / {b['joint_balanced_pct']} |")
    lines += ["", "| Adaptive minus | Mean pp (Mac / Linux) | By seed | By pair | Crossed | Missing draws |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for mode in ("frozen", "replay"):
        a, b = ref["adaptive_minus"][mode], lin["adaptive_minus"][mode]
        lines.append(f"| {mode} | {a['mean_pp']} / {b['mean_pp']} | {a['seed_ci95_pp']} / {b['seed_ci95_pp']} | "
                     f"{a['pair_ci95_pp']} / {b['pair_ci95_pp']} | {a['crossed_ci95_pp']} / {b['crossed_ci95_pp']} | "
                     f"{a['missing_draws']} / {b['missing_draws']} |")
    lines += ["", "| Decision prong | Mac | Linux |", "| --- | --- | --- |"]
    for k in c["decision_reference"]:
        lines.append(f"| {k} | {c['decision_reference'][k]} | {c['decision_linux'][k]} |")
    dc = c["discrepancy_counts"]
    lines += ["", f"Total bits compared {c['total_bits_compared']}, differing {c['total_bits_differing']}. "
              f"Training count mismatches {c['training_count_mismatches']}. Field discrepancies: discrete {dc['discrete']}, "
              f"before-floats {dc['float_before']} (max {c['float_max_abs_diff']['before']:.3g}, tolerance {TOL['before']}), "
              f"after-floats {dc['float_after']} (max {c['float_max_abs_diff']['after']:.3g}, tolerance {TOL['after']}), "
              f"scores/contrasts {dc['score_or_contrast']}. Paths only in reference {len(c['paths_only_in_reference'])}, "
              f"only in Linux {len(c['paths_only_in_linux'])}."]
    if c["discrepancies"]:
        lines += ["", "| Path | Mac | Linux | Kind |", "| --- | --- | --- | --- |"]
        for e in c["discrepancies"]:
            lines.append(f"| `{e['path']}` | {fmt(e['reference'])} | {fmt(e['linux'])} | {e['kind']} |")
    return "\n".join(lines)


def main():
    ref = json.load(open(sys.argv[1]))
    lin = json.load(open(sys.argv[2]))
    c = compare(ref, lin)
    print(markdown(c, ref, lin) if "--markdown" in sys.argv else json.dumps(c, indent=1))


if __name__ == "__main__":
    main()
