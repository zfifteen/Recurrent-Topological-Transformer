# Recurrent Topological Transformer

**Can a language model use the changing shape of its attention network to decide how to reason?**

[Dionisio Alberto Lopez III (zfifteen)](https://github.com/zfifteen) started with a question about the human brain. How does it support so many kinds of reasoning within such tight limits on space and energy, compared with the hardware used to run frontier language models?

His [founding hypothesis](docs/background.md#the-founding-hypothesis) is that a model can expand what it can do by learning more ways to use the same parameters. RTT investigates whether changing which connections are active during reasoning can improve accuracy within a fixed energy budget.

## Three project tracks

- **Track A** uses the [CPU reference](rtt.py) to isolate recurrence, key selection and triangle messages. The next milestone is training the block itself.
- **Track B** will retrofit [SmolLM2 and Qwen on Apple silicon](docs/pretrained.md). A [layer scheduler](retrofit.py) preserves the original layer order in one pass. Pretrained logit checks and MLX training remain open.
- **Track C** will [publish a modified RTT language model on Hugging Face](docs/hugging-face.md). The release will include runnable inference code and a check that the downloaded model actually uses RTT. No checkpoint has been released yet.

The [triangle experiment](docs/triangle-routing.md) found that three individually strong keys sometimes leave no linked pair for the triangle message. One replacement eliminated those cases at the same link budget. With triangle messages on, both the original and replacement rules scored 52.04% on validation with frozen random weights.

## A first test of the mathematics

We can answer one narrower question exactly. If two causal attention patterns have the same number of connections at every position, and the same number of triangles, can their loops still differ?

**Yes.** The [seven-position example](docs/matched-example.md) gives two such networks. The open question is whether that difference matters for prediction.

| Property | Network A | Network B |
| --- | ---: | ---: |
| Positions | 7 | 7 |
| Connections | 15 | 15 |
| Triangles | 10 | 10 |
| Independent unfilled loops | 2 | 1 |

## Try it locally

Use Python 3.12 and a CPU. The programs need no model files, account or dataset. After NumPy is installed, everything runs offline.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python matched.py
python rtt.py
python -m unittest discover -s tests -v
```

Run the same input with all previous positions available, then disable the extra triangle operation on the sparse model.

```sh
python rtt.py --k 0
python rtt.py --gain 0
python rtt.py --text "A precedes B. B precedes C." --steps 6 --k 3
```

See the [lab guide](docs/lab-guide.md) for setup, trace fields, troubleshooting and a short investigation.

## What runs today

The [single-file prototype](rtt.py) embeds bytes, repeatedly applies one shared causal attention block, and sends an extra message when three selected positions form a triangle. It measures the number of connected components and independent loops after each routing decision. [Three saved traces](examples/README.md) show what to expect.

The RTT block uses frozen random weights. The [two-slot scheduling benchmark](docs/scheduling.md) supplies 3,872 labeled prompts from 968 graph families. A [five-seed pilot](docs/routing-pilot.md) trained linear classifiers on the frozen model. At equal average coverage along selected paths, adaptive routing scored 52.04% and replay scored 51.05% with triangle messages on. The difference remains unresolved. Editing individual letters showed that adaptive routing can use information outside the selected paths. A two-feature classifier also scored 84.21% on the original validation split. The [new benchmark and routing audit](docs/control-audit.md) address these two problems separately. Training the block itself is the next milestone.

```sh
python scheduling.py --seed 17 --views 4
OPENBLAS_NUM_THREADS=1 python probe.py
python triangle_audit.py
OPENBLAS_NUM_THREADS=1 python routing_comparison.py
```

## How the experiment works

```mermaid
flowchart TD
  A["UTF-8 bytes and positions"] --> B["Shared attention block"]
  B --> C["Select earlier positions"]
  C --> D["Measure components and loops"]
  C --> E["Weighted values and triangle products"]
  E --> F["Update hidden states"]
  F -->|"More steps"| B
  F -->|"Last step"| G["Return states"]
  D --> H["Record trace"]
```

The trace is read-only. Feeding a whole sequence's loop count back into earlier positions would leak information about later tokens. A future controller must compute its statistics separately for each available prefix.

## Reading paths

| If you want to | Start here |
| --- | --- |
| Understand the neuroscience and where the analogy ends | [Research background and sources](docs/background.md) |
| Follow one pass through the model | [Architecture and implementation](docs/architecture.md) |
| Check the mathematics | [Topology and invariants](docs/topology.md) |
| Verify the seven-position result by hand | [Matched example](docs/matched-example.md) |
| Run and interpret an experiment | [Lab guide](docs/lab-guide.md) and [reference traces](examples/README.md) |
| Test a claim about reasoning | [Evaluation protocol](docs/experiments.md) |
| Build the next version | [Roadmap](docs/roadmap.md) and [contributing guide](CONTRIBUTING.md) |
| Follow decisions and reproduce work | [Log](CHANGELOG.md) and [run template](docs/run-template.md) |

## The standard for evidence

A changing loop count can appear in a randomly initialized model. To argue that topology helps reasoning, a trained model must beat comparable controls on unseen problems, and interventions must distinguish the effect from extra compute, sparsity and the identities of the selected tokens. A negative result is worth recording.
