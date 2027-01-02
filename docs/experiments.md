# Evaluation protocol

[Home](../README.md) · [Run record](run-template.md) · [Roadmap](roadmap.md)

**Stopped.** The [fixed-weight intervention](fixed-weights.md) is complete. The [two-hop gate](two-hop.md) still bars the separately trained comparison. The scheduling plans below are paused and their test split stays locked.

The current code runs the structural checks in Stage 0 and generates the [Stage 2 scheduling data](scheduling.md). The [readout pilot](routing-pilot.md) compares routes on validation examples with a frozen RTT block. The [trainable block check](tiny-training.md) uses training rows exclusively. The [trained validation comparison](trained-routing.md) overrides routes at fixed learned weights. The [six-key comparison](conflict-links.md) checks whether seeing more conflicts improves learning on omitted training pairs. The [dense message experiment](match-mass.md) tests whether attention on earlier identical letters helps and how much of the change in answers a fixed margin shift reproduces. The [fitting check](fit-loss.md) measures whether each binary model reduced loss on its own targets before interpreting transfer. The eight-cell training study remains open. Record decisions before evaluating on the held-out set.

## Stage 0. Verify the instrument

Run the [lab guide](lab-guide.md). Dense support and one-key routing must both have zero first Betti number. Two-key routing must satisfy the triangle identity. The matched graphs must give different loop counts. Later input bytes must leave earlier states unchanged at every tested depth.

The random-weight example is also a warning. An attractive trajectory can emerge before training. Compare to untrained weights before interpreting any trajectory as learned behavior.

## Stage 1. Isolate three changes

Build a small causal decoder with a vocabulary projection. Train it on the same generated examples in the same order across conditions. Use a factorial design with two choices per factor.

| Factor | Choice 1 | Choice 2 |
| --- | --- | --- |
| Depth | Four distinct blocks | One shared block repeated four times |
| Support | All earlier keys | Three earlier keys per query |
| Extra interaction | Disabled | Triangle message enabled |

This gives eight cells. Also measure a single pass through the shared block. Vary the number of recurrent steps at evaluation and plot performance against actual cost.

Report two comparisons. First hold width, number of passes and training examples fixed. Then match total training compute by tuning width or training duration using validation data. Shared blocks change parameter count, and triangle enumeration changes cost. One comparison cannot hold every resource fixed. Report parameters, training tokens, measured runtime, peak memory and inference latency for each cell.

### Compare routing policies

Use [the first-pass audit](triangle-routing.md) to verify how often a query has a linked pair. Keep the original score policy for the eight cells above. Add a separate comparison of score selection, a topology-aware swap and a variable budget, with gain zero and one. Report graph coverage, triangle message norm, prediction quality and cost separately. Distinguish reselecting keys on each pass from learning how many keys to select.

For the [pretrained experiments](pretrained.md), first establish one-pass equivalence. Reuse a single checkpoint revision and fixed tokenizer across conditions. Record the realized edge budget per head and the number of queries for which a cap actually removed keys.

## Energy and configurational efficiency

Compare the trained recurrent model with two controls that reuse its weights. In the first, freeze each input's routing mask after the first pass. In the second, replay the sequence of masks from another input of the same length. The first control tests the value of revising a route. The second tests whether matching the route to the problem matters. Keep the number of passes, precision, key budget and batch size fixed. Recompute attention weights on the selected keys in every condition.

For every routing comparison, report the fraction of complete constraints reachable along selected messages at the readout, plus visible odd-cycle counts among infeasible prompts. Include a replay permutation within each split and byte length. Require at least one comparator within two percentage points of adaptive **selected-path coverage** and report the residual difference. Also report next-name edit sensitivity, off-path changes and self-attention by pass using the [control audit](control-audit.md). Matching paths alone does not match information access. Show common-witness counts and outcomes. Before and after training, record these diagnostics and the rate of support changes. State whether gradients hold discrete indices fixed. A surrogate gradient is a separate experiment and must pass forward equivalence first. See the [pilot](routing-pilot.md).

For the intervention study, run the selector in all conditions and override its choices in the controls. This keeps the selection work comparable. For a deployment comparison, also measure a fixed-routing implementation that skips unnecessary selection. Include the cost of producing any replayed routes or label replay as an experimental control only.

Use the same held-out tasks, machine and power settings. Warm up each condition, alternate their order, and repeat batches long enough to measure reliably. Record the meter, sampling interval, and whether measurements cover the whole machine or only a device. Integrate power over elapsed time or take the difference between energy counter readings. Include routing, recurrent passes, any topology used for decisions, and answer generation. Report offline diagnostics and training separately.

Report accuracy, latency, parameter count, peak memory and total inference joules. Divide total joules spent on **all** attempts by the number correct. If none are correct, report the ratio as undefined. When energy data are unavailable, mark them unmeasured. Parameter count and runtime alone cannot establish energy savings.

For example, a model using 2 joules per pass for six passes spends 12 joules per attempt. A larger model completing the same task in one 8-joule pass uses less energy at equal accuracy. These are illustrative numbers. A useful gain would be higher accuracy at the same energy budget or lower energy at matched accuracy, within the declared memory limit. Compare against the separate-block baseline too.

## Stage 2. Test joint consistency

Consider three meetings A, B and C. Each can use one of two time slots. A list of constraints names pairs that must use different slots. Can all meetings be scheduled?

With A different from B and B different from C, a solution exists. Adding C different from A makes the schedule impossible. Each individual pair remains feasible. This task tests whether a model combines constraints.

Generate larger instances using a graph with meetings as vertices and inequalities as edges. A breadth-first two-coloring algorithm provides exact labels. Preserve the same input syntax for both answers. Balance classes within each graph size and edge count. Include disconnected cases and randomize names and constraint order. Reserve unseen graph structures before generating permutations so that renamed copies cannot cross splits.

Test sizes beyond the training range. Include pairs that differ by one constraint, and pairs with the same degree sequence and different feasibility. Compare against a simple classifier using length, edge count, degree histogram and triangle count. Report both the four-cycle lookup and the three-edge path plus four-cycle ridge control. Include raw, [four-cycle-balanced](scheduling.md#four-cycle-shortcut) and jointly balanced accuracy, pair-preserving training-label permutations, a full-input positive control and a trained baseline. Include a separate regression probe for four-cycle count and error by symmetric one-edge proximity to training. Use the original dataset for one-conflict interventions. The joint benchmark fixes the edge count at each size and therefore excludes such neighbors. If shortcuts persist under balancing, redesign the split before model selection.

The constraint graph and the model's attention graph are different objects. Only the first determines the ground truth. In particular, a filled triangle in an attention graph has zero first homology, while three mutually conflicting meetings are impossible to schedule with two slots.

## Stage 3. Test causality

For each trained model, save the support before message passing. Propose swapping two key assignments between queries. Reject swaps that introduce future keys, duplicate edges or self-links. Such swaps preserve row and column counts. Recompute the weights over the modified support using the original scores.

Compare three groups of interventions.

1. Apply no changes to establish the original prediction.
2. Apply legal swaps that preserve the first Betti number.
3. Apply the same number of legal swaps that change the first Betti number.

Match the groups on triangle count, affected positions, displaced attention mass, distance changes and whether task evidence remains reachable. Record rejected swaps and unmatched examples. Never silently discard hard instances. First intervene at one preregistered step, then examine other steps as exploratory analyses.

Compare paired changes in correct-answer log probability. If both swap groups disrupt performance equally, the evidence favors generic sensitivity to routing. Residual differences can still arise from unmatched information content. Repeat with other tasks and model families before generalizing.

## Stage 4. Evaluate adaptive stopping

Train a lightweight controller to predict whether another pass will improve the answer enough to justify its cost. Start with output confidence and hidden-state change. Add prefix-local topology in the second controller. Use the same training split and controller capacity.

Compare fixed depth, confidence-only stopping and topology-assisted stopping at equal average latency. Include topology computation in the latency. Report accuracy, calibration, the fraction of examples that exhaust the budget and the 95th percentile of latency. For an online model, no decision may use future positions.

## Evidence standard

Use at least ten paired initialization seeds for the first trained comparison. With five nonzero seed differences even unanimous signs give a minimum exact two-sided sign-flip probability of 2/32. Ten seeds improve resolution but do not guarantee power. Before training, simulate power using the planned metric and pair counts, accounting for unequal stratum weights. Report the minimum detectable effect at 80% power and a two-sided 5% level. Expand the design or label the result exploratory if the target effect is smaller. Choose a primary outcome, test set size and smallest practically useful gain before training. Report every seed, paired differences and uncertainty intervals. Keep all views of each family and both families of each sampled pair together. Report a crossed seed and pair interval as well as separate intervals. Recompute balanced scores inside each replicate and report missing strata. Separate uncertainty across inputs from uncertainty across training runs.

A promising accuracy gain with worse cost may still be useful, but label the tradeoff. If only recurrence helps, credit recurrence. If only the local product helps, report a local interaction effect. If no tested intervention separates topology from other factors, leave the causal question open.

### Check learning on the fitting rows (#1, #17)

For new binary fits, report mean cross-entropy in nats on each model's
own fitting targets at the final update. A uniform prediction gives
$\ln 2$ nats. For the dense direct message require loss below 0.68 on
1,072 fitting prompts for at least six of ten true-label fits in each
seed group before new omitted-pair scoring. Preserve all seeds, including
those above the threshold, and report the shuffled control. This
exploratory screen measures optimization. The separate requirements on
jointly balanced accuracy and uncertainty still apply.

### First trained routing comparison and power plan (#1)

The primary contrast is the difference in jointly balanced accuracy, in percentage points, between reselecting each pass and freezing the first mask **at the same learned weights**. Use unrestricted answer-byte argmax. Keep one width-24 block, four passes, score selection with three earlier keys, gain one, precision and batches identical. Run the selector in both conditions. This measures the effect of overriding routing at inference in an adaptively trained model. Separately trained controls and replay answer different questions.

Set the smallest useful gain to **five percentage points**, one additional correct answer per twenty attempts under the target weighting. That is a project decision threshold for pursuing a more complex inference policy at matched work. Require a positive crossed 95% interval and at least that point estimate to advance. The first design has ten paired training seeds and 53 test pairs (106 families, 424 prompts), conditional on the fixed training set. Use validation for development. Reserve test outcomes and fresh seeds for a frozen configuration. If the estimated minimum detectable gain exceeds five points, treat this design as exploratory. Do not use it to reject a useful effect.

Before full training, estimate sensitivity with the existing gain-one joint validation pilot, seeds 17 through 21. Reconstruct adaptive and frozen predictions, require the saved counts and joint scores, then group all eight views of each matched pair. Average within each combination of three-edge path and four-cycle counts, then across represented combinations. Each pair already contains four rows of each class. Resample whole pairs and seed rows independently with replacement. Recompute the weights and count missing combinations in every draw.

1. Use 20,000 draws of 53 pairs and ten seeds with simulation seed 1704. Center at the pilot estimate and take the 95th percentile of absolute deviations as a two-sided 5% cutoff under this noise model.
2. Use 20,000 independent draws with seed 1705. Report the null rejection frequency and the chance that a positive five-point shift exceeds the positive cutoff. Find the first positive shift in 0.1-point increments giving at least 80% correct-direction detection. Also show the five-seed pilot's separate seed, pair and crossed 95% percentile intervals.
3. Limit the planning run to five CPU minutes and 2 GiB. Use only the pinned training and validation files. This simulation shifts aggregate differences. It assumes similar variability after training and on test. Five frozen initializations cannot establish either assumption. Report simulation uncertainty and any underpowered result. No tuning of this threshold, seed count or effect size after the run.

The [preregistered plan](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/9681409767f047c1125eb510f600fcef54d446eb) used the existing pilot. The [planning run](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/bcd2e383c9340ed6f673c021e57e9083b0f1a19c) reproduced all ten counts and both joint scores. The five frozen-weight seed differences were +2.589, +0.496, +2.774, +3.596 and +5.164 points. The mean of +2.924 had seed and pair intervals of +1.535 to +4.223 and +0.388 to +4.947. The crossed interval was **-1.121 to +6.316**. Its inclusion of zero shows why separate intervals do not settle the question.

Under the specified pilot noise model, ten seeds gave **86.59%** estimated power for a five-point shift (Monte Carlo SE 0.24 percentage points conditional on the simulated cutoff). The 80% minimum was 4.6 points. Null rejection was 4.955% at a 3.105-point absolute cutoff. Of 14 joint strata, three had just one pair. Of 20,000 evaluation draws, 17,043 omitted at least one stratum, averaging 1.549 omitted per draw. Omitted strata get no weight. Power here measures detection against zero. The additional five-point decision threshold is stricter. Transfer to trained models is uncertain. Recompute actual uncertainty from trained predictions. Never use the planning cutoff to declare a result.

With the joint data generated in the [training instructions](tiny-training.md#reproduce), run `OPENBLAS_NUM_THREADS=1 python power.py > runs/power.json` and compare to [the saved report](../examples/power.json). The run took 18.53 seconds and 231 MiB on the same M1 Max CPU. Energy was unmeasured.

### Probability of advancing under the pilot model (#1, #11)

Keep the original simulation and detection result. Check the prediction in #11 that far fewer than 80% of five-point shifts also clear the five-point estimate threshold. On the same draws, require both a shift plus noise strictly above the simulated cutoff and an estimate **at least** 5. Report the fraction at +5, its conditional Monte Carlo SE and the first 0.1-point grid shift giving at least 80% passage. Use the same five CPU minutes and 2 GiB per run. Mark the design exploratory for advancement when the pass probability is below 80%.

As a sensitivity check, multiply each seed's deviation from its pair's seed mean by the square root of 5/4, preserving all pair means. Recalibrate and repeat with the same indices. This changes seed variation and seed by pair interactions together. Neither simulation constructs a new percentile interval inside each draw or checks absolute scores against chance and shuffled training. Both approximate the two requirements on the routing difference with a fixed cutoff. Use the observed crossed interval for actual decisions.

**At a five-point shift, 43.64% of draws cleared both thresholds.** Detection alone reached 86.59%. Under the original pilot noise, the 80% threshold for clearing both was **6.5 points**. The ten-seed design is exploratory for the advancement decision. Adding precision alone does not ensure that an estimate at the decision boundary lands on its upper side.

| Variation model | Cutoff | Detection at +5 | 80% detection | Both at +5 | 80% for both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 3.105 | 86.59% | 4.6 | 43.64% | 6.5 |
| Rescaled seed deviations | 3.281 | 83.205% | 4.9 | 43.75% | 6.6 |

Cutoffs and shifts are percentage points. The conditional Monte Carlo SE for both-threshold passage was 0.35 percentage points in each row. The [plan](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/d3998b40b053a05ed53dbfc90890921284862ddf) and [run](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/a176707d3441d59928fcdbf5461e303816c7b79d) preserve the original draws and all 20 prior report fields. Same reproduction command as above, 18.39 seconds and 222 MiB on the M1 Max CPU during concurrent training. Recalculate using trained predictions if a configuration earns a routing comparison.
