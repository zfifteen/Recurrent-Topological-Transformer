# Roadmap

[Home](../README.md) · [Protocol](experiments.md) · [Contributing](../CONTRIBUTING.md)

## Central claim and active plan

Learning multi-step retrieval with full access would let us test whether rearranging communication improves capability while the weights stay the same.

**Claim under test.** A model can become more capable by learning to rearrange how its parts communicate, while its weights stay the same.

**Awaiting approval.** The [original gate](retrieval.md#gate-result)
failed on all ten seeds. In the approved [development diagnostic](retrieval-diagnostic.md#stage-b-result),
eight passes with mixed training gave perfect results on all three hops
for two of three seeds on unseen written mappings. The third scored
385/1,280 on three hops. No cell averaged 90% there. The routing claim
remains untested. The [revised gate](retrieval-diagnostic.md#one-proposed-revised-gate-awaiting-approval)
and any routing comparison each need explicit approval. No further runs.

### Original conditional sequence, stopped

1. Gate on unseen three-hop retrieval with full attention, four shared
   passes, distinct letters and no triangles. Require at least 90% for
   eight of ten fresh seeds within 120 CPU minutes. Stop and report before
   Step 2. Failure ends this line of work pending direction, with no
   diagnostic series.
2. Only after passing and reporting, compare separately trained adaptive,
   frozen, one-pass and full models on paired data and seeds. At adaptive
   weights also freeze and replay other prompts' routes. Use the
   [five-point decision rule](retrieval.md#step-2-conditional-on-a-pass-and-report)
   within 600 CPU minutes.
3. Only with support, compare one shared block against four separate
   blocks, add triangle messages, then return to scheduling.

**Paused.** All scheduling fits, shuffle rankings, edge order, mixed-order
training and learning-rate taper. Preserve [all fits](fit-loss.md),
[crossed controls](crossed.md), [structural checks](shuffle-structure.md)
and [reversed training](reordered.md). Keep the scheduling test locked.
Earlier plans and the other tracks below are historical or deferred.

Begin each plan with one sentence explaining how the result could change
belief in the central claim. Without it, do not run. Commit the plan
before results, verify NumPy agreement and causality, and report every
seed and failure. Lead reports with the implication for the claim in
plain language. At most one diagnostic follow-up per result. Ask the
owner before a second. The gate's stop rule takes precedence.

## Earlier tracks and evidence

**Track A** keeps the laptop-scale reference and controlled tests below. **Track B** applies the same questions to an existing language model. Both use the same scheduling families, accuracy definitions and energy protocol. Report each model separately since tokenization, training and available information differ.

**Track C** turns a trained Track B candidate into a downloadable Hugging Face release. Track A supplies controls and verification methods.

## Track A. Controlled experiments

### 0. Reference implementation

**Available.** The NumPy instrument computes recurrent states, selected edges, triangle messages and exact low-dimensional homology. It includes a seven-position counterexample, three traces and deterministic tests.

### 1. Build a benchmark with reliable labels

**Complete for the reference run.** The [benchmark](scheduling.md) includes a generator, independent solvers, a fixed pair of prompts and a manifest. The solvers agreed on all 1,100 labeled graphs through five vertices including the empty graph. All four splits have disjoint families. Both original baselines scored 50%, but a four-cycle lookup scored 71.05% on validation. Adding a three-edge path count raised the local classifier to 84.21%. Use the [joint benchmark](control-audit.md) for new experiments. Keep the original data to reproduce the historical pilot. Replay matches average selected-path coverage but changes sensitivity to input edits.

**Exit test.** Solvers agree on all small instances, no graph family crosses splits, and the simple baselines in the protocol have been measured.

### 2. Train a minimal model

**Complete on the CPU reference.** The [trainable decoder](tiny-training.md) matched NumPy, passed the prefix and padding tests and reproduced all checkpoint logits. With decreasing Adam steps, every seed fit all 16 prompts in each of two disjoint training batches. The constant rate missed two first-batch fits and tied on the repeat.

**Exit test.** The port reproduces the reference masks and states within a documented tolerance, overfits a tiny dataset, and passes the prefix test with padding and mixed lengths.

### 3. Measure the contribution of each change

The [first trained comparison](trained-routing.md) changed three of 4,240 validation answers when reselecting instead of freezing the routes. Nine of ten seeds gave constant answers even on training. Grouping matched pairs restored both answers on every seed but missed the five-point training criterion. On [66 families withheld from fresh training fits](paired-training.md), true labels beat shuffled labels by 0.58 points with three keys and 0.29 with all earlier keys. Both intervals included zero. Neither configuration advances to validation.

[Restricting the answer choices](trained-routing.md#the-apparent-replay-advantage-depends-on-invalid-outputs) removed most of the observed replay deficit on the earlier checkpoints. [Two-answer training](paired-training.md#most-graphs-received-both-answers) gained 2.59 and 2.69 points over the full loss on the same internal partition with two groups of ten initializations. Both crossed intervals included zero. Neither group reached five points over shuffled labels. The four views produced both answers for most graphs across seeds.

[Keeping the same name for each meeting](naming.md) improved agreement above the level expected from each seed's yes rate. The jointly balanced accuracy changes were -2.038 and -3.228 points, both unresolved. Replaying the pre-renaming routes prevented hundreds of answer flips and induced hundreds more. Neither group showed a reliable stability benefit or a five-point adaptive advantage against the fixed and donor controls.

[Tying the letter embeddings and marking repeated names](meeting-identity.md) preserved every route and logit under cyclic renaming. The leads over shuffled labels were +0.839 and +0.576 points. Neither group showed a reliable advantage for reselecting over freezing or forcing route changes. Two additional passes corrected 950 answers and lost 966 across 5,280 attempts.

[With six keys and a same-conflict link](conflict-links.md), adaptive routes exposed 505 complete odd cycles versus 293 with frozen routes, counting one per infeasible prompt and seed. Both accuracy differences included zero in their crossed intervals. Linking to the same conflict missed the learning target against shuffled labels. The dense identity control gave a solver full access, yet the trained decoder scored 48.695% and 49.597% on omitted training families.

[Adding the attention on repeated names directly to the message](match-mass.md) changed 1,469 answers at fixed weights. Adding one fitted constant per meeting count to the disabled model's answer margin reproduced 1,412 of those changes and introduced 96 more. True minus shuffled accuracy was +0.113 and -0.705 points. Neither group showed a reliable learning advantage.

[Measuring loss on the fitting rows](fit-loss.md) showed that none of the 80 dense fits finished below 0.68 nats after 134 updates. On two disjoint batches of 64 prompts, 600 full-batch steps gave seven perfect fits with true labels and seven with shuffled labels. True minus shuffled was +3.906 and -2.656 points. Both intervals included zero. Thirteen of 34 fits that crossed 0.68 ended above it.

**Next.** The [retrieval gate](retrieval.md) supersedes scheduling work. Its stop rule is active.

The [first triangle comparison](triangle-routing.md) reproduced the missing triangles and tested two deterministic remedies. The fixed-budget swap tied the baseline with triangle gain one. Keep score routing as the default.

**Deferred.** Run the eight comparison cells in the protocol. Save per-seed results and report the time spent measuring topology separately. Compare adaptive routing with frozen and replayed routes using the [energy protocol](experiments.md#energy-and-configurational-efficiency). Add a second task involving variable binding or multi-step retrieval to check transfer.

**Exit test.** A clean checkout can regenerate the results table and show every comparison, including outcomes that favor the simpler model. Require selected-path coverage, edit sensitivity, attention to self and visible odd-cycle counts in each cell. Include a comparison matched on selected-path coverage.

### 4. Intervene before adding feedback

Implement matched rewiring and keep complete records of which examples admit valid swaps. Test whether knowledge of the first Betti number adds predictive value over ordinary graph statistics. Keep any exploratory feature search separate from the final evaluation.

**Decision.** Build a topology-aware stopping controller only if the predictive signal survives held-out evaluation and has a plausible cost advantage. Otherwise keep topology as an analysis tool and explain the result.

## Track B. Pretrained retrofits

Follow the [Apple silicon plan](pretrained.md). Claude proposed introducing recurrence and sparsity incrementally. Preserve every original layer so that an unmodified one-pass execution can serve as the control.

1. **Available.** The [scheduler](../retrofit.py) reuses middle layers and bypasses the bridge on the first pass. Synthetic tests check order, reuse and exact one-pass outputs.
2. **Next.** The [retrieval plan](retrieval.md) takes priority. Its stop rule is active. Deferred work would connect SmolLM2-135M to MLX and verify logits against the intact checkpoint before any updates. Record the model revision, backend and numerical tolerances.
3. Freeze the original weights, install LoRA and a re-entry bridge, then test increasing recurrent depth. Introduce the triangle gain from zero and progressively reduce the key budget.
4. Compare score routing, topology-aware swaps and variable budgets under matched conditions. Check retention and measure energy per correct answer. Repeat with Qwen2.5-0.5B-Instruct after the smaller model passes the checks.

**Exit test.** A pinned checkpoint can be reproduced with the additions disabled. Training and evaluation can be rerun with a documented memory budget. Report the effect of each addition, including null results.

## Track C. Publish an RTT model on Hugging Face

**Planned.** Publish a trained, modified language model that runs the RTT architecture by default. Follow the [release checklist](hugging-face.md) once Track B produces a candidate.

1. Select the checkpoint, verify redistribution terms and package the weights, architecture, tokenizer and runtime.
2. Check that the exported model reproduces the original RTT outputs and runs the intended recurrent and triangle operations. Compare it with the base model.
3. Publish the checkpoint and model card on the Hub. Link the exact release revision and evaluation results here.

**Exit test.** From a clean environment, a researcher can download the pinned release, generate text, verify RTT execution and reproduce the documented comparison using the model card alone.

## Longer-term questions

Can a small summary of higher-order interactions replace exact rank calculations? Does the result change when vertices represent learned features instead of byte positions? Can adaptive routing help outside synthetic tasks? These questions depend on earlier work and remain open.
