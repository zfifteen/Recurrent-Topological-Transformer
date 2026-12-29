# Does revising the routes help a frozen model?

[Benchmark](scheduling.md) · [Probe](../probe.py) · [Per-seed counts and intervals](../examples/routing-pilot.json) · [Protocol](experiments.md)

**The pilot found no clear advantage.** With triangle messages on, revising the connections gained an average 1.71 percentage points on validation. The direction changed across seeds, and the uncertainty intervals included zero. A classifier on four loop counts alone also stayed close to chance.

## What was compared

The original pilot appeared in 54f258a. The expanded audit starts from c4847c7. The RTT weights remained random and fixed. Each condition used the same 24-dimensional block four times, allowed three earlier keys per query and processed identical prompts. The final question mark provides the state used for classification.

- **Adaptive** selects the highest-scoring prior keys on every pass.
- **Frozen routes** computes the same selection but discards proposed changes after pass one. It normalizes the new attention scores on the original support. This preserves evolving values and attention weights.
- **Replay** selects keys but replaces them with another family's adaptive masks from the same split, gain, seed and byte length. Recompute all weights and values on the recipient. Shuffle family blocks per length with NumPy seed 1702, rotate one block and match views in file order. The JSON records zero-based donor rows within each split. No label is used to choose donors.
- **Triangle gain** is zero to skip the extra product or one to include it. A triangle in this calculation joins byte positions. The scheduling constraint graphs themselves have no triangles.

For each condition, fit a separate linear ridge readout to the last byte's state using the 1,016 training rows. Use training means and standard deviations, unit penalty, unpenalized intercept and threshold 0.5. Separately fit the same kind of readout to the four successive first Betti numbers. The loop counts never enter the state update. Frozen routes give the same graph on all passes, so this second readout gets four copies of one count.

The five paired initializations used seeds 17 through 21. The pilot read only training and validation rows. The validation set has 304 views of 76 graph families. Neither test split supplied data for the model comparison.

## Validation results

The [control audit](control-audit.md) explains the two balancing rules. Path counts constraints reached through selected messages. Edit counts constraints where each endpoint substitution separately changed the final state. Self is the final query's mean diagonal attention on pass four. The JSON gives every pass. Odd witnesses count infeasible prompts with a visible odd cycle across seeds. The local two-count classifier scored 84.21% raw, 68.54% square balanced and 50% jointly balanced on the original validation split.

| Gain | Mode | Raw | Square balanced | Joint balanced | Path | Edit | Self | Odd witnesses |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Adaptive | 51.65% | 50.48% | 49.08% | 48.02% | 67.76% | 15.65% | 46/760 |
| 0 | Frozen | 50.72% | 50.52% | 50.33% | 31.20% | 47.10% | 22.55% | 3/760 |
| 0 | Replay | 49.67% | 49.70% | 49.50% | 48.02% | 48.02% | 29.19% | 32/760 |
| 0 | Mass Replay | 50.72% | 50.13% | 53.50% | 48.02% | 84.21% | 15.65% | 32/760 |
| 1 | Adaptive | 52.04% | 53.09% | 52.08% | 48.15% | 68.54% | 15.14% | 45/760 |
| 1 | Frozen | 50.33% | 52.18% | 52.00% | 31.20% | 47.19% | 22.69% | 3/760 |
| 1 | Replay | 51.05% | 51.59% | 50.67% | 48.15% | 48.15% | 29.48% | 34/760 |
| 1 | Mass Replay | 50.07% | 50.33% | 50.25% | 48.15% | 84.43% | 15.14% | 34/760 |

Raw state accuracy includes all 304 prompts per seed. [Balancing](scheduling.md#four-cycle-shortcut) equalizes both answers within each mixed four-cycle count. Only 60 rows contribute to the joint score. Per-seed loop readouts remain in the JSON. Replay loop counts describe the donor. Treat them as a diagnostic only.

### What equal selected-path coverage misses

Start at the final question mark. Walk through masks in reverse order, adding earlier keys of every reachable position once per pass. Residuals preserve positions. Count a conflict when both endpoint bytes are reached. Average that fraction per prompt over rows and seeds. Test the visible constraints for an odd cycle, which is sufficient evidence of infeasibility. This measures available message paths. The block may lose information on these paths, and even unselected bytes can affect which keys win selection. Coverage does not bound classification accuracy.

Replaying a permutation at fixed length preserves the whole distribution of coverage because endpoint positions are fixed by length. It changes which conflicts are visible. At gain one, adaptive and replay each saw an odd cycle on the same eight row and seed combinations. The cycles can differ. They correctly rejected six and three respectively. Adaptive and frozen had only two such shared cases, with one and zero correct. These tiny all-negative subsets cannot support general accuracy claims.

The gain-one adaptive advantage over replay was 0.99 percentage points raw. It reversed on three of five seeds. Resampling seeds and pairs together gave a 95% interval from -4.21 to +6.32 points. Matching selected paths in aggregate left a difference in visible evidence, triangle magnitudes and token identity. No causal topology effect follows.

### Controls

A full-input parser propagates Boolean walks up to the vertex count. An odd return to the starting vertex reveals an odd cycle. A ridge readout trained on that indicator reached 100% raw and balanced. This hand-designed feature checks the text and classification pipeline. It supplies the key reasoning step itself. The four-cycle lookup reached 71.05% raw and 50% balanced.

For a null comparison, flip training labels within each sampled pair with probability one half, keeping all views together. Refit the state readout for 256 draws with seed 1703. Use the same flips across model seeds, average over seeds per draw and take the central 95%. At gain one the adaptive bands were 47.59% to 52.52% raw and 46.43% to 54.01% balanced. Both observations fell inside. These bands describe random training labels, separate from uncertainty in the accuracy differences.

The gain-zero replay band exposed a rounding discrepancy (#1, #11). At 256 draws, the lower endpoint interpolates three eighths of the way from the seventh to the eighth sorted score. For jointly balanced replay these are 177/4 and 533/12 percent. The exact endpoint is 709/16, or 44.3125%. At e6557ea the Mac printed 44.312% and the stored Linux report gave 44.313%. [Exact interpolation](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/96b71187782391a12d48b1468e8c4f7fddd706c5) rounds once to nearest even, giving 44.312%. The same 256 label assignments and predictions enter the calculation.

A separate ridge regression from adaptive states predicted the four-cycle count at gain one with mean squared error 0.809 versus 1.270 for the training mean. This could reflect correlated features such as length. It cannot tell us whether the classifier used this shortcut.

### Original comparison

All differences below are adaptive minus frozen state accuracy in percentage points. The columns for seeds show paired differences.

| Gain | 17 | 18 | 19 | 20 | 21 | Mean | 95% by seed | 95% by family |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 0 | +0.99 | +0.66 | -2.30 | +5.92 | -0.66 | +0.92 | -1.12 to 3.62 | -2.04 to 3.88 |
| 1 | +0.99 | -2.63 | +1.97 | +4.61 | +3.62 | +1.71 | -0.66 to 3.68 | -1.52 to 5.07 |

The exploratory percentile bootstrap uses 10,000 draws and seed 1701. Average correctness differences over views within a family first. Resample seeds after averaging over families, or resample families after averaging over seeds. These separate intervals describe different sources of variation. They do not capture joint uncertainty, new training splits or dependencies induced by matching. The updated report also resamples the 38 original pairs and independently resamples seeds and pair columns together. For gain one, the raw adaptive minus frozen intervals are -1.38 to +4.74 points by pair and -2.83 to +6.51 jointly. These exploratory intervals condition on a fixed dataset and donor assignment. They do not account for dependencies between replay recipients and donors. Five initialization seeds provide limited precision.

## Reproduce on a CPU

Use the [setup guide](lab-guide.md) and run from the repository root.

```sh
python scheduling.py --seed 17 --views 4
OPENBLAS_NUM_THREADS=1 python probe.py > runs/pilot.json
diff examples/routing-pilot.json runs/pilot.json
```

The reference run used Linux x86_64, Python 3.12.16 and NumPy 2.3.5. Before adding self-mass replay, the probe ran in about 82 seconds with 68,360 KiB peak resident memory. This includes diagnostic capture, donor production, evaluation and bootstrap work. Replay is an experimental control only. These are single process observations including startup, with no warm-up. They are useful for planning a rerun. Floating-point differences may affect close score rankings across platforms.

Energy and joules per correct answer were **unmeasured**. No power meter was available. The paired runs match weights, width, passes and edge budget. Triangle counts and reduction costs can vary. These data cannot establish equal wall time, a power saving or an optimal compute budget.

## What remains unresolved

These results test how easily a linear readout can recover feasibility from random features. They cannot establish that a trained model learns to select useful routes. Recurrent depth and sparsity were held constant here. Comparing them independently still requires the eight trained conditions in the protocol. Revising routes also changes token identity and reachability. The loop readout alone cannot isolate a causal effect of topology.

The [trainable CPU follow-up](tiny-training.md) checks equivalence with padding and tests a fixed training batch. Generalization remains open.
