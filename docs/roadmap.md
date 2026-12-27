# Roadmap

[Home](../README.md) · [Protocol](experiments.md) · [Contributing](../CONTRIBUTING.md)

## 0. Reference implementation

**Available.** The NumPy instrument computes recurrent states, selected edges, triangle messages and exact low-dimensional homology. It includes a seven-position counterexample, three traces and deterministic tests.

## 1. Build a benchmark with reliable labels

**Complete for the reference run.** The [benchmark](scheduling.md) includes a generator, independent solvers, a fixed pair of prompts and a manifest. The solvers agreed on all 1,100 labeled graphs through five vertices including the empty graph. All four splits have disjoint families and both shortcut baselines scored 50%. The [frozen-model pilot](routing-pilot.md) found no clear benefit from changing routes.

**Exit test.** Solvers agree on all small instances, no graph family crosses splits, and the simple baselines in the protocol have been measured.

## 2. Train a minimal model

**Next.** Port the reference operations to a differentiable backend. Retain a CPU path. Add batched examples, padding masks, a vocabulary projection, checkpoints and a single-command training run. Import reference weights to compare the two implementations before training.

**Exit test.** The port reproduces the reference masks and states within a documented tolerance, overfits a tiny dataset, and passes the prefix test with padding and mixed lengths.

## 3. Measure the contribution of each change

Run the eight comparison cells in the protocol. Save per-seed results and report the time spent measuring topology separately. Compare adaptive routing with frozen and replayed routes using the [energy protocol](experiments.md#energy-and-configurational-efficiency). Add a second task involving variable binding or multi-step retrieval to check transfer.

**Exit test.** A clean checkout can regenerate the results table and show every comparison, including outcomes that favor the simpler model.

## 4. Intervene before adding feedback

Implement matched rewiring and keep complete records of which examples admit valid swaps. Test whether knowledge of the first Betti number adds predictive value over ordinary graph statistics. Keep any exploratory feature search separate from the final evaluation.

**Decision.** Build a topology-aware stopping controller only if the predictive signal survives held-out evaluation and has a plausible cost advantage. Otherwise keep topology as an analysis tool and explain the result.

## Longer-term questions

Can a small summary of higher-order interactions replace exact rank calculations? Does the result change when vertices represent learned features instead of byte positions? Can adaptive routing help outside synthetic tasks? These questions depend on earlier work and remain open.
