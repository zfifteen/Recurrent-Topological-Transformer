# ![Recurrent Topological Transformer. Fixed parameters. Dynamic computation.](docs/assets/rtt-banner.webp)

[![CPU reference tests](https://github.com/zfifteen/Recurrent-Topological-Transformer/actions/workflows/reference.yml/badge.svg?branch=main)](https://github.com/zfifteen/Recurrent-Topological-Transformer/actions/workflows/reference.yml)
[![Python 3.12 and 3.13](https://img.shields.io/badge/Python-3.12%20%7C%203.13-147d96)](docs/lab-guide.md)
[![License MIT](https://img.shields.io/badge/License-MIT-45536b)](LICENSE)
[![Research prototype](https://img.shields.io/badge/Research-prototype-7854bc)](docs/roadmap.md)

**Hypothesis.** A model can become more capable by learning to rearrange how its parts communicate, while its weights stay the same.

The Recurrent Topological Transformer (RTT) processes an input several times with the same weights. After each pass, the model uses its updated state to decide which parts of the input should exchange information next.

The [motivation](docs/background.md#the-founding-hypothesis) comes from the range of tasks the brain performs within tight limits on space and energy. RTT tests whether choosing the right connections at each step helps a model solve more unseen problems within a fixed parameter count and energy budget.

**[Paired renaming](docs/paired-rename.md) left the two-hop shortcut in place.**
Six of ten fresh seeds passed both checkpoints. Eight were required.
Three models still solved nearly every question for one starting letter
and at most 45 of 160 for each other letter. Dense inference took 72.04
CPU microseconds per correct two-hop answer across all attempts.
Energy is unmeasured. The sparse training comparison stopped at the gate.

**Changing only attention predictably changed the answer at fixed weights.**
In [seven models that learned two hops](docs/fixed-weights.md), swapping
in attention from a one-hop question produced the first stop 99.90% of
the time. Reordering the donor pairs produced the predicted letter at
the new position 94.24% of the time. Renaming letters preserved 98.125%
accuracy. Restricting these dense models to five earlier keys scored
54.62%. The separately trained sparse comparison remains open.

In the [two-hop gate](docs/two-hop.md),
seven of ten full-attention runs scored at least 90% on both one- and
two-hop questions at 56,000 and 64,000 updates. Eight were required.
The gate stopped before sparse training.

In the earlier three-hop gate with full attention, the shared decoder averaged 99.77% on one hop, 65.19% on two and 15.70% on three. No seed reached 90% on three hops. The [multi-step retrieval gate](docs/retrieval.md) stopped the experiment before sparse routing. Scheduling fits are paused.

In a [development comparison](docs/retrieval-diagnostic.md#stage-b-result)
using familiar cycle structures and unseen written mappings, two of three
seeds got every answer right with eight passes and mixed training.
Three-hop accuracy averaged 76.69% across the three seeds. In the [reliability check](docs/retrieval-reliability.md),
two of three seeds passed after longer training and one passed under
a cumulative curriculum. Neither qualified for confirmation.

**Earlier results.** The [shared block](docs/tiny-training.md) memorized two small training batches on ten seeds each. On the [first full training run](docs/trained-routing.md), nine of ten seeds always answered “no”. Adaptive routing scored 49.96% on jointly balanced validation against 50.00% frozen. Grouping matched pairs restored both answers.

[Keeping meeting names fixed](docs/naming.md) made answers more consistent across four descriptions of a graph. On 66 families omitted from fitting, conflicting answers fell from 480 to 361 of 660 graph and seed combinations, then from 495 to 356 with different initial weights. Agreement rose even after accounting for how frequently each model said yes. Neither group showed a clear accuracy gain. Energy is unmeasured.

[Quick start](#quick-start) · [Earlier results](#earlier-scheduling-results-and-structural-checks) · [Roadmap](docs/roadmap.md) · [Research log](CHANGELOG.md)

## What makes RTT distinctive

RTT combines recurrent attention, sparse routing and graph topology in one experiment. The central question is which changes in the graph actually help the model solve a problem.

![Bytes and positions enter a shared block. Each pass selects routes, combines attention and triangle messages, and updates the hidden states. A classifier reads the final state. A separate trace records the graph.](docs/assets/architecture.svg)

In the [scheduling experiment](docs/scheduling.md), the model decides whether a set of meetings can fit into two time slots without conflicts. The classifier reads the state of the final question mark. The graph of meeting conflicts defines the problem. The graph of attention links records which positions exchanged messages.

| Mechanism | What it lets us test |
| --- | --- |
| [Recurrent weight sharing](docs/architecture.md) | Run the same block more times to vary depth while keeping the parameter count fixed. Each extra pass costs compute. |
| [Adaptive sparse routing](rtt.py) | On each pass, each position selects up to three earlier positions by default and attends to itself. The selected links can change as the states evolve. |
| [Triangle messages](docs/architecture.md#3-combine-two-sources-of-information) | When two selected positions also link to each other, multiply their values component by component. A gain control isolates this extra interaction. |
| [Topology-aware selection](docs/triangle-routing.md) | If no selected pair is linked, swap one key at the same link budget or add a key. Comparing the two rules exposes the cost of creating more triangles. |
| [Topology measurements](docs/topology.md) | Count connected components (β₀) and independent unfilled loops (β₁) after each routing decision. These measurements stay outside the model, so later positions cannot leak into earlier ones through the trace. |
| [Routing interventions](docs/control-audit.md) | Freeze the first routes, replay another input’s routes or match the attention each position gives itself. These controls test how much information the routing decisions carry. |

## Earlier scheduling results and structural checks

**Does the model fit real answers more easily?** In [420 matched training fits](docs/crossed.md), true labels beat the average shuffle on ten of twenty seeds in each batch. The mean gaps were +0.03 and -3.32 percentage points.

**Edge order changed the answers.** On the [same training graphs](docs/shuffle-structure.md), reversing the edge list brought accuracy back to about 50%. Renaming the meetings left both answer logits unchanged. [Retraining on the reversed lists](docs/reordered.md) restored accuracy there and brought the original lists back to chance.

**The same local counts can hide different global structures.** Two [seven-position networks](docs/matched-example.md) have identical incoming and outgoing link counts at every position. Both have 15 links and 10 triangles. One has two independent unfilled loops. The other has one.

**A position can matter even when no selected path reaches it.** In the [original input audit](docs/control-audit.md#selected-paths-and-input-edits-measure-different-things), 4,834 of 10,652 off-path letter edits changed the final hidden state under adaptive routing. Holding replayed routes fixed reduced that count to zero. A letter can influence which links win selection even when its value never travels along them. Matching attention to self introduced [another way for information to travel](docs/control-audit.md#matching-attention-to-self-creates-a-second-information-channel).

**Changing one link to form a triangle left accuracy unchanged.** A [swap at the same link count](docs/triangle-routing.md) gave the final position a linked pair whenever it lacked one. With triangle messages enabled, both the original and replacement rules scored 52.04% on the original validation split.

**The benchmark exposed shortcuts.** A classifier that counted squares and three-edge paths scored 84.21% on the original validation split. It scored 50% on a [new benchmark that balances both counts](docs/control-audit.md). In a [separate test](docs/control-audit.md#meaning-preserving-endpoint-changes), reversing the order of names within conflicts preserved the scheduling problem but flipped 32.46% of adaptive predictions on the original benchmark.

**Adaptive routing has yet to show a reliable gain.** On the [new benchmark](docs/control-audit.md#joint-benchmark-pilot), five random initializations and 424 validation prompts gave **49.53%** accuracy for adaptive routing and **49.67%** for replay with triangle messages enabled. The estimated difference was -0.14 percentage points, with a 95% interval from -4.95 to +4.48. The recurrent weights were random and frozen.

The [evaluation protocol](docs/experiments.md) calls for separate tests of recurrence, sparsity, triangle interactions and topology. The reference implementation still computes dense attention scores. Fewer selected links alone cannot establish a saving in [energy per correct answer](docs/experiments.md#energy-and-configurational-efficiency).

## Quick start

From the repository root, use Python 3.12 or 3.13 on a CPU. After installing NumPy, these examples run offline without a dataset or model download.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python retrieval.py       # Five worked retrieval prompts
python matched.py
python rtt.py
```

Look for `beta1` in the output. The matched example prints **2** and **1**. In the [default trace](examples/README.md), seed 17 keeps **78 links** on every pass while the loop counts are **19, 22, 12 and 7**.

Change one setting at a time and compare the traces.

```sh
python rtt.py --k 0       # Allow all earlier positions
python rtt.py --gain 0    # Disable triangle messages
python rtt.py --steps 6   # Reuse the block for two more passes
python -m unittest discover -s tests -v
```

The [lab guide](docs/lab-guide.md) explains the trace fields. To reproduce the scheduling results, follow the [benchmark and audit commands](docs/control-audit.md#reproduce-the-experiments).

## Research tracks

| Track | Available now | Priority |
| --- | --- | --- |
| **A · [Controlled experiments](docs/roadmap.md)** | NumPy reference, family-disjoint scheduling benchmark and [trainable decoder](rtt_train/) | The [retrieval plan](docs/retrieval.md) gates the adaptive versus frozen comparison. |
| **B · [Pretrained models](docs/pretrained.md)** | A [layer scheduler](retrofit.py) that preserves the original layer order for one pass | Deferred behind retrieval. |
| **C · [Hugging Face release](docs/hugging-face.md)** | Release plan and verification criteria. No trained RTT checkpoint has been published. | Deferred behind retrieval. |

## Further reading

- **Theory** · [Research background](docs/background.md) · [Architecture and equations](docs/architecture.md) · [Topology](docs/topology.md)
- **Experiments** · [Original routing pilot](docs/routing-pilot.md) · [Triangle comparison](docs/triangle-routing.md) · [Control audit](docs/control-audit.md) · [Trained routing](docs/trained-routing.md) · [Meeting names and routes](docs/naming.md)
- **Contribute** · [Contributing guide](CONTRIBUTING.md) · [Run template](docs/run-template.md) · [Tests](tests/) · [MIT license](LICENSE)
