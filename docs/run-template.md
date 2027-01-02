# Experiment record

Begin with one sentence saying how this result could change belief in the central claim. Without that sentence, stop. Lead the report with the answer in plain language. Allow one diagnostic follow-up per result and ask before a second. Follow the [active roadmap](roadmap.md).

Copy this file to a new run directory. Fill in the planned comparison before examining held-out results. Mark irrelevant fields as such for structural examples.

## Question and prediction

- State one claim and the observation that would count against it.
- Name the primary outcome, comparison, meaningful effect size and stopping rule.
- Distinguish confirmatory work from exploratory follow-up.

## Reproduction

- Record the commit, local changes, operating system, processor, Python and package versions.
- Paste the command, configuration, seeds and input or dataset manifest.
- Record the split unit, number of examples per class and leakage checks.
- State the time and memory budget and which operations the timing includes.
- Record the energy meter, measurement boundary, sampling interval, warm-up, repetitions, batch size and precision. List any costs measured separately.

## Results

| Condition | Seed | Accuracy or invariant | Runtime | Peak memory | Trace path |
| --- | --- | --- | --- | --- | --- |
| Baseline | | | | | |
| Intervention | | | | | |

### Inference energy

| Condition | Attempts | Correct | Total joules | Joules per correct answer |
| --- | ---: | ---: | ---: | ---: |
| Baseline | | | | |
| Intervention | | | | |

Use the [energy protocol](experiments.md#energy-and-configurational-efficiency). Include failed attempts in total energy and mark missing readings as unmeasured.

## Interpretation

- Check the README, code map and reproduction commands against the saved run.
- Report uncertainty and any failed or excluded runs.
- Explain which competing explanations survive.
- Describe one change that would make the next experiment more informative.
