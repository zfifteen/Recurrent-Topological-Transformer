# Research background

[Home](../README.md) · [Architecture](architecture.md) · [Experiments](experiments.md)

## The founding hypothesis

Months before the discussion of algebraic topology that led to RTT, Dionisio Alberto Lopez III (zfifteen) independently arrived at the idea of dynamic reconfiguration. He was considering the compactness and energy efficiency of the human brain alongside the hardware demands of frontier language models.

The question he brought to the project was how a system with limited physical resources could support so many different kinds of computation. One possibility is that the same components participate in many temporary arrangements. A model could learn to choose an arrangement for a particular problem, revise it as intermediate results become available, and reuse those components for a different task without changing their learned weights.

This reasoning suggests two ways to scale a model.

- **Structural scaling** adds parameters or other computational components.
- **Configurational scaling** increases the range of useful computations a fixed set of components can perform by changing how they interact.

These approaches can coexist. The difficult word is *useful*. A random router can generate many distinct connection patterns. To count that variety as a benefit, we need evidence that choosing the right pattern for the input improves performance on unseen problems.

We use **configurational efficiency** as a research question. At a fixed parameter count and memory limit, can a model solve more problems correctly per joule by reorganizing its computation? A smaller model can lose its energy advantage if it requires too many passes. The [energy comparison](experiments.md#energy-and-configurational-efficiency) measures that tradeoff.

The comparison with the brain motivates the hypothesis. Biological tissue and computing hardware do different work, and their energy budgets cover different processes. RTT tests the idea by comparing models on the same hardware and tasks. Whether the brain achieves its efficiency through this mechanism remains open.

## How topology entered the project

A fixed network can use different subsets of its connections from one moment to the next. Does the arrangement of those active connections influence what the network can compute? RTT studies this question using repeated attention over a fixed input.

In 2017, Michael Reimann and colleagues studied reconstructed microcircuits from juvenile rat cortex. Their structural graphs described possible connections. A second set of graphs described connections whose endpoints fired in a particular time window. Groups of neurons in ordered cliques showed related firing patterns. Simulated sensory inputs produced a rise and fall in the complexity of the active networks.

Several distinctions matter for this project.

- A clique of eight ordered vertices has dimension seven. This convention says nothing about extra physical dimensions.
- The 42 circuit reconstructions represented variations based on measurements from five rats and their average. They were not 42 independent animals.
- The tissue recordings found a five-neuron directed clique. The largest rat-model cliques and the detailed dynamics relied on simulation.
- Shared input can make neurons fire together. Timing alone cannot identify which signal caused another neuron to fire.

A 2024 study with an overlapping lead author used mouse visual cortex data from MICrONS. It found stronger activity correlations in certain large directed cliques and toward their receiving end. It supports a relationship between wiring and activity. It leaves open the computational role of cavities.

## Translating the idea carefully

| Biology | RTT measurement | Important difference |
| --- | --- | --- |
| Neuron | Byte position | A position contains a vector and has no fixed biological identity. |
| Synaptic connection | Allowed attention link | The causal mask follows sequence order. |
| Activity within a time window | Link selected during a recurrent step | Selection follows a score and budget. |
| Overlapping directed cliques | Fully linked sets of positions | Time order fixes the orientation of every link. |
| Evolution of cavities | Sequence of first Betti numbers | Equal counts can describe different loops. |

The model measures a graph of selected routes. A route may have a tiny weight, send a nearly zero value or be canceled by another message. Its presence gives no guarantee of influence. This is why the evaluation plan includes interventions.

## Related work and what it contributes

1. [Markram et al., 2015, Cell](https://doi.org/10.1016/j.cell.2015.09.029) describes the biological measurements and assumptions behind the reconstructed microcircuit.
2. [Reimann et al., 2017, Frontiers in Computational Neuroscience](https://doi.org/10.3389/fncom.2017.00048) develops the structural and activity graphs. Sections 2.2, 2.5 and 4.9 are especially useful for checking the model, dynamics and timing rule.
3. [Reimann et al., 2024, Cerebral Cortex](https://doi.org/10.1093/cercor/bhae433) tests clique-related predictions in mouse tissue. Figure 1C connects clique position to activity.
4. [Vaswani et al., 2017](https://arxiv.org/abs/1706.03762) gives the scaled dot-product attention used as the starting point here.
5. [Kushnareva et al., 2022](https://arxiv.org/abs/2207.01903) uses topology of BERT attention graphs for classification. Our first prototype computes separate snapshots. It does not implement persistent homology.
6. [Geiping et al., 2025](https://arxiv.org/abs/2502.05171) investigates repeated computation inside a language model. RTT borrows weight sharing across depth. Any improvement must be compared with recurrence alone.
7. [Roy et al., 2025](https://arxiv.org/abs/2507.02754) studies trilinear attention and token efficiency. RTT uses a simpler product gated by three selected edges. Results from that paper do not transfer to this operator.

For later work on converting pretrained models, see the [retrofit studies, public checkpoints and MLX documentation](pretrained.md#prior-work-and-limits).

## What would change our minds?

If an ordinary recurrent model predicts just as well at the same cost, there is little reason to build a more expensive controller. If simple edge statistics predict the same errors, use them. If the effect vanishes after matching which evidence remains available, information access is a more plausible explanation than loop structure.

## Looped transformers on graph walks

[Sesodia, Sock, Torr and Schroeder de Witt, *Inside the Loop*](https://arxiv.org/abs/2610.24135v2)
study shuffled edges of a directed cycle. At a fixed effective depth, tying
layers changed how reliably traversal was learned under their training
recipe. Probes and interventions show intermediate nodes becoming readable
at different depths as the loop budget changes. Their width-256, eight-head
models use blocks of several layers and iteration embeddings. Their
thresholds do not predict how many passes a single shared RTT layer needs.

[Wu, Hu and Zhang, *Shared Weights, Selected Computations*](https://arxiv.org/abs/2609.39892v1)
show that a graph walker can stay put or advance by different amounts per
loop. They steer a frozen loop by transforming its incoming state and
switch transitions by patching attention patterns. Intermediate supervision
changes which transitions are available to the steering map. Ordering training
questions by hop count in RTT still supervises just the final answer.

Neither study tests the specific sparse support comparison in the
[RTT protocol](retrieval.md#step-2-conditional-on-a-pass-and-report).
Does reselecting three earlier keys on each of eight passes improve
unseen accuracy over a fixed content-independent schedule that also
changes the keys and guarantees full direct coverage? RTT also requires
a gain over a separately trained frozen-support model and over replaying
other prompts' masks at the adaptive model's own weights. This tests the
choice of allowed edges separately from the weighting of those edges.
Neither the [development diagnostic](retrieval-diagnostic.md) nor the
[reliability study](retrieval-reliability.md) runs this routing test.
