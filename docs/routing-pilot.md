# Does revising the routes help a frozen model?

[Benchmark](scheduling.md) · [Probe](../probe.py) · [Per-seed counts and intervals](../examples/routing-pilot.json) · [Protocol](experiments.md)

**The pilot found no clear advantage.** With triangle messages on, revising the connections gained an average 1.71 percentage points on validation. The direction changed across seeds, and both uncertainty intervals included zero. A classifier on four loop counts alone also stayed close to chance.

## What was compared

The base was GitHub revision 0565d67 with the benchmark and probe changes in this run. The RTT weights remained random and fixed. Each condition used the same 24-dimensional block four times, allowed three earlier keys per query and processed identical prompts. The final question mark provides the state used for classification.

- **Adaptive** selects the highest-scoring prior keys on every pass.
- **Frozen routes** computes the same selection but discards proposed changes after pass one. It normalizes the new attention scores on the original support. This preserves evolving values and attention weights.
- **Triangle gain** is zero to skip the extra product or one to include it. A triangle in this calculation joins byte positions. The scheduling constraint graphs themselves have no triangles.

For each condition, fit a separate linear ridge readout to the last byte's state using the 1,016 training rows. Use training means and standard deviations, unit penalty, unpenalized intercept and threshold 0.5. Separately fit the same kind of readout to the four successive first Betti numbers. The loop counts never enter the state update. Frozen routes give the same graph on all passes, so this second readout gets four copies of one count.

The five paired initializations used seeds 17 through 21. The pilot read only training and validation rows. The validation set has 304 views of 76 graph families. Neither test split supplied data for the model comparison.

## Validation results

| Triangle gain | Adaptive state | Frozen state | Adaptive loops | Frozen loops |
| --- | ---: | ---: | ---: | ---: |
| 0 | 51.64% | 50.72% | 52.17% | 49.67% |
| 1 | 52.04% | 50.33% | 51.38% | 49.67% |

All differences below are adaptive minus frozen state accuracy in percentage points. The columns for seeds show paired differences.

| Gain | 17 | 18 | 19 | 20 | 21 | Mean | 95% by seed | 95% by family |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 0 | +0.99 | +0.66 | -2.30 | +5.92 | -0.66 | +0.92 | -1.12 to 3.62 | -2.04 to 3.88 |
| 1 | +0.99 | -2.63 | +1.97 | +4.61 | +3.62 | +1.71 | -0.66 to 3.68 | -1.52 to 5.07 |

The exploratory percentile bootstrap uses 10,000 draws and seed 1701. Average correctness differences over views within a family first. Resample seeds after averaging over families, or resample families after averaging over seeds. These separate intervals describe different sources of variation. They do not capture joint uncertainty, new training splits or dependencies induced by matching. Five initialization seeds provide limited precision.

## Reproduce on a CPU

Use the [setup guide](lab-guide.md) and run from the repository root.

```sh
python scheduling.py --seed 17 --views 4
OPENBLAS_NUM_THREADS=1 python probe.py > runs/pilot.json
diff examples/routing-pilot.json runs/pilot.json
```

The reference run used Linux x86_64, Python 3.12.16 and NumPy 2.3.5. A full probe invocation took 51.1 seconds and peaked at 46,700 KiB resident memory. The generator ran separately in 2.9 seconds. These are single process observations including startup, with no warm-up. They are useful for planning a rerun. Floating-point differences may affect close score rankings across platforms.

Energy and joules per correct answer were **unmeasured**. No power meter was available. The paired runs match weights, width, passes and edge budget. Triangle counts and reduction costs can vary. These data cannot establish equal wall time, a power saving or an optimal compute budget.

## What remains unresolved

These results test how easily a linear readout can recover feasibility from random features. They cannot establish that a trained model learns to select useful routes. Recurrent depth and sparsity were held constant here. Comparing them independently still requires the eight trained conditions in the protocol. Revising routes also changes token identity and reachability. The loop readout alone cannot isolate a causal effect of topology.

Next, import reference weights into a trainable CPU model, check equivalence with padding and test whether it can fit a tiny training fixture. Reserve conclusions about generalization until the model and primary comparison are fixed.
