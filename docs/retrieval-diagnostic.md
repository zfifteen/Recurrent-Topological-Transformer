# Retrieval diagnostic for #1

This diagnostic could change belief in the central claim only by finding
a task the model can learn so that routing can be tested.

## Plan before measurement

The [failed gate](retrieval.md#gate-result) stands. Exactly three seeds
(202, 206 and 208) got every two-hop answer right. The shortcut that walks
back twice if any self-link exists and once otherwise is exact on the old
three-hop development set and always wrong on the gate. It solves two of
five equally probable training shapes (40%). This is a benchmark flaw.
There is no evidence the model learned it.

Use the existing single-thread CPU float64 decoder, full attention,
no meeting bias or triangles, width 32, constant Adam 0.001, 48 fresh
prompts per update and the original eight-letter final-answer loss.
Check NumPy agreement at initialization and causal prefixes for both
depths. Preserve per-update pre-step mean loss by hop (absent groups
blank), individual predictions with prompt and target for every score,
and model and optimizer at every 8,000 updates, including final weights.
Keep raw records locally. Report failed fits and retain incomplete runs.
No scheduling fits, old gate scoring, confirmation or route interventions.

### A. Learning versus transfer, 15 CPU minutes total

Hypothesis: three-hop answers are reliable on familiar structures but
change when irrelevant links change. Retrain development seeds 101 and
102 for 32,000 updates with four passes and the original streams. Require
252 and 311 hits respectively on the original 1,024 development three-hop
questions before scoring anything else. Stop on mismatch.

Use a common fresh panel (seed 7301), excluding exact prompts from both
training streams, with 128 examples per answer, hop and original training
shape. Keep the original random naming and pair order. For each 5+2+1 row
change its two-cycle to two self-links, holding all sources, order, the
five-cycle and query fixed. Report paired flips, corrections and losses.
Primary: equal-weight three-hop accuracy over five training shapes and
two seeds at 32,000. At 90% or more stop and report a structural transfer
problem. Otherwise continue to B. Report each seed and shape separately.

### B. Depth and order, conditional, 150 CPU minutes total

If more passes or training shorter walks first enables retrieval on
unseen written mappings, we have a candidate task for testing routing.

Cross four and eight shared passes with mixed and ordered training for
64,000 steps on new development seeds 103, 104 and 105. Pair initialization
and the complete prompt collection across all four cells within seed.
Mix 16 prompts per hop per update or present all 1,024,000 one-hop
examples, then two-hop, then three-hop, splitting two batches at the
boundaries. No reset. This isolates order at fixed counts. Check all hops
every 8,000 steps including the end. Extra passes cost extra compute.

Use the same five equiprobable training structures on both sides.
Reserve 256 distinct written permutations per shape (seed 7302, groups
of eight cyclic name shifts for balance), one query per hop per mapping.
Exclude the full map keyed by targets in A to H source order from all
training, independent of pair order, start or hop. Allow renamed copies.
Draw fresh training prompts balanced by answer, shape and hop in total.
Keep the panel common to all cells. This split asks about new mappings,
a different question from transfer across structures.

Primary: final three-hop accuracy by cell and seed. Report which cell
means exceed 90%, individual crossings, first crossings and regressions.
Compare eight minus four and ordered minus mixed within seed, averaging
over the other factor, plus their difference of differences. Give paired
95% Student intervals over seeds, conditional on the panel. Distinguish
a crossing from a reliable factor effect. Inspect earlier scores as
exploratory. Use complete pairs only and disclose missing data. Propose
one fresh confirmation protocol. No automatic advancement.

### Baselines and interpretation

Report uniform chance, start, first target, predecessor, two predecessors,
the self-link switch above, and the best three-hop rule choosing one or
two backward steps by self-link count (ties choose one). Report exact
expected uniform accuracy excluding start, then also all vertices visited
before the answer, then also all self-links. The latter controls use
partial solutions. Never eliminate the answer. Compare to the strongest
declared shortcut. For two seeds show both results. Intervals across
three seeds are descriptive. No claim about efficiency or energy.

## Stage A result

The dense model still fails on familiar structures. A change of structure
alone cannot explain the failed prerequisite. Continue to B. No routing
comparison is authorized.

At 32,000 updates, seeds 101 and 102 reproduced all development counts
including **252 and 311** three-hop hits out of 1,024. The 16,000-update
counts also matched. Fresh three-hop accuracy on training structures was
1,019/5,120 and 1,572/5,120, pooled **2,591/10,240 (25.30%)**.
All fits completed. Training and scoring including tabulation used
408.32 CPU seconds out of 900. Every entry below counts correct answers
out of 1,024 in order of increasing hops.

| Structure | 101 | 102 |
| --- | --- | --- |
| 8 | 1023 / 1024 / 150 | 1022 / 1024 / 297 |
| 7+1 | 1024 / 1023 / 190 | 1024 / 1024 / 304 |
| 6+1+1 | 1024 / 1024 / 243 | 1023 / 1024 / 315 |
| 5+2+1 | 1024 / 1024 / 233 | 1024 / 1024 / 310 |
| 4+2+2 | 1024 / 1024 / 203 | 1024 / 1024 / 346 |
| Matched 5+1+1+1 | 1024 / 1024 / 332 | 1024 / 1024 / 340 |

For each 5+2+1 prompt the edit changes just two off-path targets. On
three hops seed 101 changed 423 answers, correcting 124 and losing 25.
Seed 102 changed 347, correcting 91 and losing 61. Neither changed any
one- or two-hop answers. Three-hop predictions depend on irrelevant edges
even when the five-cycle is identical. The edit also makes two more
letters easy to eliminate. A gain alone does not establish traversal.

[Stage A counts](../examples/retrieval-diagnostic-a.json) include every
checkpoint. The three columns of each change row are flips, corrections
and losses.

### Controls on the five-shape mix

Both panels balance structures equally. Percent correct in column order
matches the baseline vectors in the data files (one vector per hop).

| Rule | One | Two | Three |
| --- | ---: | ---: | ---: |
| Start | 0 | 0 | 0 |
| One forward | 100 | 0 | 0 |
| One backward | 0 | 0 | 20 |
| Two backward | 0 | 20 | 20 |
| Switch on any self-link | 0 | 0 | 40 |
| Best by fixed-point count | 0 | 0 | 40 |
| Uniform | 12.50 | 12.50 | 12.50 |
| Exclude start | 14.29 | 14.29 | 14.29 |
| Exclude visited | 14.29 | 16.67 | 20.00 |
| Exclude visited and self-links | 16.38 | 19.67 | 24.67 |

One backward step solves precisely the four-cycle and two solve the
five-cycle for three-hop questions. No choice between those two rules
solves the longer cycles. The best declared shortcut therefore scores
40%. The last three rows average reciprocals of eligible set sizes.

## Stage B result

**Eight passes made three-hop retrieval learnable for two of three
development seeds while preserving shorter walks under mixed training.**
Neither factor yielded a three-seed mean above 90%, even in combination.
The central routing claim remains untested. The result concerns previously
unseen written maps drawn from familiar structures. The original
structure-transfer gate still failed.

At 64,000 updates, the same two seeds crossed 90% in both eight-pass
conditions. No four-pass seed did. The blocked curriculum had the
largest three-hop mean but lost almost all shorter answers. Each cell
below contains 3,840 attempts per hop across seeds.

| Passes | Order | One hop | Two hops | Three hops | Seeds above 90% on three |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4 | Mixed | 99.84% | 99.82% | 31.15% | 0/3 |
| 4 | Ordered | 0.03% | 4.32% | 67.92% | 0/3 |
| 8 | Mixed | 100.00% | 99.74% | 76.69% | 2/3 |
| 8 | Ordered | 0.73% | 1.56% | 89.51% | 2/3 |

Each entry here gives one-, two- and three-hop hits out of 1,280 per hop.

| Seed | Four mixed | Four ordered | Eight mixed | Eight ordered |
| --- | --- | --- | --- | --- |
| 103 | 1279 / 1280 / 435 | 0 / 0 / 1077 | 1280 / 1280 / 1280 | 26 / 6 / 1173 |
| 104 | 1275 / 1273 / 287 | 1 / 155 / 500 | 1280 / 1270 / 385 | 2 / 54 / 1098 |
| 105 | 1280 / 1280 / 474 | 0 / 11 / 1031 | 1280 / 1280 / 1280 | 0 / 0 / 1166 |

With eight passes, 105 first crossed 90% on three hops at 32,000 mixed
and 48,000 ordered. Seed 103 first crossed at 64,000 in both. None fell
back below 90% at a later scored checkpoint. Mixed 103 moved from
474 to 205 to 1,280 correct at the last three scores. Ordered 105 fell
from 1,239 to 1,166 on the last interval. Ordered 103 scored 1,280 on
one hop at 16,000 and zero at 32,000, when it scored 1,280 on two.
These snapshots show instability and loss of shorter skills. They do
not identify the internal algorithm or the exact update of a transition.

| Three-hop contrast | Mean points | Paired 95% interval |
| --- | ---: | ---: |
| Eight minus four, averaged over orders | +33.57 | +19.84 to +47.29 |
| Ordered minus mixed, averaged over depths | +24.79 | −0.09 to +49.68 |
| Depth gain with ordered minus depth gain with mixed | −23.96 | −159.75 to +111.83 |

Depth improved three-hop accuracy at both orders for every seed.
The order and interaction intervals include zero. These t intervals
have two degrees of freedom and describe variation across seeds on one
fixed evaluation panel. The eight-pass fits use twice as many shared
block evaluations. No result establishes a compute-matched advantage.
[All 96 checkpoint scores and paired effects](../examples/retrieval-diagnostic-b.json)
are retained, including every low score. All 12 fits completed.

## One proposed revised gate, superseded

The proposal below is historical. [Stage C](retrieval-reliability.md)
subsequently required sustained performance before confirmation. Neither
recipe qualified.

If the dense model reliably answers all three retrieval depths on new
maps, we have a task on which to test the contribution of adaptive routes.

Freeze eight shared passes with **mixed** training for 64,000 updates,
width 32, Adam 0.001, batch 48, otherwise identical to B. Mixed training
preserved both shorter walks and gave the same three-hop success count
as ordered training. Use fresh seeds 301 through 310 and a common new
panel from seed 7303 with 256 written mappings per shape, disjoint from
the Stage B evaluation mappings. Exclude those new maps from each
confirmation fit under any pair order, start or hop. Allow relabeling.
Keep the same baseline table, checkpoint cadence and exact scoring.
Cap at 180 CPU minutes. At the final checkpoint require at least 1,152 of
1,280 correct **at each hop count in the same seed**, for at least eight
of ten seeds. Failures count against the threshold. This adds a retention
requirement because the curriculum could succeed at three hops while
losing one and two. Stop and report either way. The gate and any routing
comparison each require explicit approval. Neither has started.

## Audit and reproduction

Started from c4c7880 on an Apple M1 Max, arm64 macOS 27.3.1,
`/usr/local/bin/python` 3.13.0, NumPy 2.3.5 and PyTorch 2.10.0.
[Plan](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/3f847ec)
before fits, A instrument 2624079, A outcome c5ba1a3, B instrument
6e1ebeb. One CPU thread per process, two processes for A and up to six
for B. B took 8,586.38 CPU seconds including tabulation and archive
checks. Replaying the predictions for both stages used another 36.81
seconds. Charging all replay time to B gives 143.72 of 150 minutes.
Energy unmeasured. Each fit checked initial states and masks against
NumPy and unchanged prefixes on all passes.

The local archive holds 104 model and Adam checkpoints, 832,000 rows
of hop-specific training losses, 108 prediction files, and checksums.
Loading every checkpoint and scoring its stored prompts reproduced all
430,080 prediction rows byte for byte. The public JSON files hold counts.
The [two prior studies](background.md#looped-transformers-on-graph-walks)
motivate the depth question. No attention routing intervention ran.

Commands below document the completed experiment. They require a fresh
output directory and are outside the automated test suite. In separate
processes with OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS
all set to 1, the A commands were:

```sh
python -c 'from rtt_train.retrieval_diagnostic import reproduce; reproduce(101)'
python -c 'from rtt_train.retrieval_diagnostic import reproduce; reproduce(102)'
python -c 'from rtt_train.retrieval_diagnostic import transfer; transfer()'
python -c 'import json; from rtt_train.retrieval_report import stage_a; print(json.dumps(stage_a(), indent=2))'
```

For B only after A met the continuation rule, the following calls used
the same per-hop generators in every cell. Permutations of the five
shapes repeat in independently shuffled blocks per hop. The order of
presentation changes exactly twice in the ordered curriculum.

```sh
for seed in 103 104 105; do
  for passes in 4 8; do
    for order in mixed ordered; do
      python -c "from rtt_train.retrieval_diagnostic import factorial; factorial($seed,$passes,'$order')"
    done
  done
done
python -c 'import json; from rtt_train.retrieval_report import stage_b; print(json.dumps(stage_b(), indent=2))'
```
