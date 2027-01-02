# Multi-step retrieval

If the shared block learns unseen three-hop chains with all links available, we can meaningfully test whether changing communication routes helps it follow those chains.

**The three-hop gate failed.** Even with full attention, none of
ten new seeds learned three-hop retrieval to the required 90% accuracy.
Step 1 failed. We stopped without diagnostics or a routing comparison.

The subsequent [approved development diagnostic](retrieval-diagnostic.md)
tested familiar structures and held out written mappings. It preserves
this failure. [Stage C](retrieval-reliability.md#result) failed to
select a reliable recipe. Three-hop work is paused. The later
[two-hop study](two-hop.md) stopped at seven of ten passes. A subsequent
[attention swap](fixed-weights.md) used the saved two-hop models and
met the support rule for causal selection at fixed weights.

## Gate result

Every seed learned to follow one link. Five reached 90% on two links.
On three links the best seed got 185 of 1,024 right (18.07%). The gate
required at least eight seeds with 922 or more correct. All ten runs
completed their 32,000 updates. The same 3,072 fixed evaluation prompts
were used for every seed. Each hop has 1,024 questions.

| Predictor | One hop | Two hops | Three hops |
| --- | ---: | ---: | ---: |
| Uniform chance among eight letters | 12.50% | 12.50% | 12.50% |
| Copy the start | 0% | 0% | 0% |
| Return the first target | 100% | 0% | 0% |
| Full attention, mean of ten seeds | 99.77% | 65.19% | 15.70% |

The three-hop mean has a 95% Student t interval of 14.71% to 16.70%
over the ten seed accuracies, conditional on these evaluation prompts.
The seed count decides the gate. Dense attention offered every earlier
key on every pass. This result cannot decide whether changing sparse
routes helps or hurts.

| Seed | One-hop hits | Two-hop hits | Three-hop hits | Three-hop accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 201 | 1024 | 136 | 138 | 13.48% |
| 202 | 1024 | 1024 | 160 | 15.63% |
| 203 | 1024 | 1020 | 185 | 18.07% |
| 204 | 1005 | 161 | 162 | 15.82% |
| 205 | 1022 | 270 | 171 | 16.70% |
| 206 | 1024 | 1024 | 169 | 16.50% |
| 207 | 1023 | 1023 | 168 | 16.41% |
| 208 | 1024 | 1024 | 163 | 15.92% |
| 209 | 1024 | 161 | 151 | 14.75% |
| 210 | 1022 | 832 | 141 | 13.77% |

[Gate records](../examples/retrieval-gate.json) and
[development records](../examples/retrieval-development.json) give
hit counts by increasing hop count. Each baseline row gives attempts,
start-letter hits and one-hop hits. Chance is exact by construction.
No scheduling validation or held-out test scoring occurred.

## Reproduction record

The [plan](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/7f43ffd)
preceded measurement. We pinned the timed limits at 005e603 and
[froze the recipe](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/cbaa253)
before confirmation. The [generator](../retrieval.py) and
[training code](../rtt_train/retrieve.py) use fixed seeds. All 24
combinations of answer and hop occur twice per update. The two evaluation
families at each stage are disjoint from every training mapping, even
after renaming and reordering. The query starts in a longest cycle.
Self-links off the traversed path are allowed. This choice makes the
evaluation a transfer across cycle structures.

Apple M1 Max, macOS 27.3.1 arm64, Python 3.13.0, NumPy 2.3.5 and PyTorch
2.10.0. Four workers with one CPU thread each. Process-tree user plus
system time for calibration, development and confirmation was 4.61,
2,000.69 and 2,134.85 seconds respectively, **69.00 CPU minutes** in
total against 120. Wall times were 4.77, 522.17 and 632.27 seconds.
The work included fresh prompt generation, training, initial NumPy
checks and scoring. Energy was unmeasured.

The [tests](../tests/test_retrieval.py) check the walks independently,
verify the cycle split and balance, change the suffix to check causality
and compare all four passes with NumPy. Run `python retrieval.py` for
the worked examples and `python -m unittest discover -s tests -v` for
regression tests. The following commands record how the two published
measurements were produced. They are not part of CI or scheduled work
while the stop rule is in force.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -c 'from rtt_train.retrieve import develop; develop()'
python -m rtt_train.retrieve
```

## Step 1 plan, committed before measurement

A prompt has eight directed source-target pairs, the starting letter, a digit
from 1 to 3 and a question mark. Its 19 bytes use A through H for the
vertices. Follow the map the requested number of times. Every vertex is a
source once and a target once. The path including its start has no repeat.
Use a seeded stream of random vertex names and pair orders. Draw fresh
prompts without replacement within each training run. Balance all 24
hop and answer combinations equally in every batch.

A bijective mapping decomposes into disjoint directed cycles. Renaming
vertices or reordering pairs cannot change the multiset of cycle lengths.
Reserve entire multisets, even when the start or hop count differs.

| Use | Cycle lengths in each mapping |
| --- | --- |
| Train | 8 or 7+1 or 6+1+1 or 5+2+1 or 4+2+2 |
| Development | 4+4 or 5+1+1+1 |
| Gate | 6+2 or 5+3 |

Use the long cycle for the query. Rename the cycle vertices uniformly
conditional on the balanced answer. Shuffle the eight pairs independently.
Use 48 prompts per update. Development and confirmation each have 3,072
fixed prompts, equally divided between the two cycle types at every hop
and answer. Score exact answer accuracy among the eight letters for each
hop. Report uniform chance, copying the start, and taking one hop. The
last shortcut is exact on one hop and fails on two and three.

Use the unmodified shared CPU float64 decoder with four passes, full
attention (`k=0`), `meeting_bias=None`, `gain=0`, and the zero-initialized
head. Use mean cross-entropy on the eight letter logits and constant-rate
Adam. Check the NumPy reference at initialization and test prefix
causality. No scheduling data. Limit all of Step 1 to 120 CPU minutes
including development and confirmation. No efficiency or energy inference.

Tune only on development seeds 101 and 102. Cross widths 32 and 64 with
learning rates 0.001 and 0.003. Use one CPU thread per fit. Before scoring,
time 200 development updates per width to set a feasible common update
limit per width. Round 225 seconds divided by measured seconds per update
down to a multiple of 1,000, capped at 32,000. Score halfway and at the
limit. Retain and report failures. Choose the complete recipe with highest
mean three-hop accuracy across both development seeds, breaking ties by
mean two-hop accuracy, then fewer updates, smaller width and lower rate.
Commit that recipe before confirmation. Apply a 365 CPU second guard per
fit, with a separate allowance for calibration and checks inside the total
budget. Use independently seeded training streams paired across recipes.

Confirm on seeds 201 through 210. Report every seed, each hop and paired
data needed for the later comparison. Require at least 922 correct of
1,024 unseen three-hop prompts (90%) for at least eight seeds. Count a
failed fit as a failure. Stop and report after Step 1. If it fails, run
no diagnostic series and do not proceed. A pass establishes task
learnability. It does not test the routing claim.

## Step 2, conditional on a pass and report

If learned routing beats a changing schedule that sees every earlier
position, a frozen policy and unrelated routes at the same weights,
we gain evidence that choosing communication for the problem adds capability.

**Historical eight-pass draft, superseded by the [two-hop protocol](two-hop.md).** Require the
[reliability decision and confirmation](retrieval-reliability.md), a
report to Fate and separate approval of the design and CPU budget.
Use the winning frozen recipe from the gate, the same ten seeds 301 to
310, and the exact gate prompts, streams, initialization, update count
and order for every paired fit. Width 32, Adam 0.001, 48 questions per
update, single shared block, no meeting bias or triangles. Reuse the
gate fits as the dense eight-pass reference. No further tuning.

Train each sparse arm separately with three earlier keys where available
and self-attention. Train and score with the same rule.

| Arm | Passes | Earlier keys |
| --- | ---: | --- |
| A adaptive | 8 | Reselect on each pass using current scores |
| B frozen | 8 | Use the first pass set on all passes, freeze=True |
| C scheduled | 8 | Predetermined changing sets independent of content |
| D one pass | 1 | Select once by score |

### Scheduled exposure

Before training, use Python Random(7304) once. For each query index i
from 0 to 18 in order, shuffle the list of its i earlier indices.
For i greater than three, read the next three entries on each pass
from this circular list, starting at offset 3t on zero-based pass t.
The 24 consecutive slots cover every earlier position at least once
because i is at most 18. Consecutive sets differ: a shift of three
on a circle of more than three cannot preserve that consecutive triple.
For i at most three, every legal key is already required. Changing those
sets would break the budget or causality. Use all of them on every pass.
Self stays available separately. Save the masks and verify coverage,
changes wherever possible, cardinality and causality before any fit.

Use this single schedule across prompts, seeds and training and scoring.
Compute attention weights from each recipient's current scores over
the allowed keys. Keep the dense scoring and selection work in each
multi-pass arm, overriding only the support. A frozen support can carry
new information indirectly through evolving earlier states. C guarantees
direct coverage, while A can revisit keys. Report actual distinct keys
and support changes by pass. The estimand concerns this one schedule.
A win alone cannot establish superiority to every fixed schedule.

### Fixed weights and decision

Also evaluate A with its own first-pass support frozen and with all eight
supports from a different evaluation prompt. Within each hop, shuffle
the fixed panel indices with Random(7305) in hop order and assign each
recipient the next donor in that cycle. Save donor IDs. Each hop has
one row per mapping so donors have different maps. Generate donor masks
in ordinary adaptive runs at A's weights. Replay only those masks,
recomputing the recipient's attention and values. Check identity replay,
NumPy agreement and causality before interpreting any contrasts.

Primary: A minus C in final three-hop answer accuracy. Secondary: A
minus B. Also report A minus donor replay, A minus same-weight frozen,
A minus D and A minus dense separately, each by hop. Predict larger
A minus C and A minus B gaps at three hops than one. Report every seed,
failure, per-seed difference and paired two-sided 95% t interval over
the ten seeds, conditional on the panel and schedule. Use percentage
points and all 1,280 attempts per hop per seed. Save checkpoints, losses
and predictions on the same cadence as the gate.

Support requires A minus C, A minus B and A minus replay **each**
at least five points with a positive lower paired bound on three hops.
A reliable shortfall (upper bound below five points for A minus C or
A minus B after learning) counts against that contrast's predicted
magnitude. Report uncertainty otherwise. If A fails to learn even one
hop, or fits are incomplete, call the test inconclusive. Selection
indices receive no gradient. Failure to train does not resolve the
capability claim. Dense scores remain. No efficiency or energy claim.

### CPU planning estimate before any routing run

Stage B dense training and scoring on the M1 Max averaged 505.55 CPU
seconds per four-pass fit and 924.80 per eight-pass fit at 64,000 updates.
Linear extrapolation by pass count gives 191.11 seconds for one pass.
Ten seeds times three eight-pass arms and one single-pass arm therefore
give a dense proxy of 494 CPU minutes per 64,000 updates. Allowing an
assumed 25% to 50% extra for stable top-k sorting, mask checks, recording
and intervention scoring gives about **620 to 745 CPU minutes for C2**
or **1,240 to 1,490 for C1**. These are planning allowances, not measured
sparse runtime or a hard bound. The full-attention fits are reused. Both
estimates exceed the former 600-minute budget. No sparse pilot was run.

## Step 3, only with support

Comparing shared and separate blocks would reveal how much of the advantage depends on reusing the same weights.

Compare one shared block with four separate blocks first, then add triangle
messages, then return to scheduling. Each needs a separate committed plan.

## Development budget

A 200-update timing on development seed 101 took 1.252262 CPU seconds
at width 32 and 1.958461 at width 64. The prescribed ceilings are 32,000
and 22,000 updates respectively. Compare their halfway and final checkpoints
with equal weight across seeds. Each fit uses one thread. Training data
use the model seed, development rows use 7101 and gate rows use 7201.

## Five examples

Read the first sixteen letters in pairs, then use the last letter as the
start and the digit as the number of links to follow. Each path ends at
the answer. These are the first five training examples from `python retrieval.py`
with example seed 17.

| Prompt | Path | Answer |
| --- | --- | --- |
| `CGFBAEHCEHGFBDDAA3?` | A → E → H → C | C |
| `DGHHGCBDFBEFCEAAE1?` | E → F | F |
| `ECCFHADBBDAHGEFGC2?` | C → F → G | G |
| `FHCGEBHFBEGDDAACA1?` | A → C | C |
| `DGAHEBGFCEHDFCBAH2?` | H → D → G | G |

## Recipe frozen before the gate

The best three-hop development mean was 27.49%, so three-hop learning
remains an open prerequisite for a routing comparison. The rule selects
**width 32, Adam at 0.001, 32,000 updates**. All eight development runs
completed. At the selected checkpoint seeds 101 and 102 scored 252 and
311 out of 1,024 on three hops. All per-seed hit counts, including the
weak width-64 runs, are in the [development record](../examples/retrieval-development.json).

| Width | Rate | Updates | Mean one hop | Two hops | Three hops |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0.001 | 16,000 | 99.85% | 63.87% | 22.75% |
| 32 | 0.001 | 32,000 | 99.95% | 99.95% | 27.49% |
| 32 | 0.003 | 16,000 | 99.41% | 55.27% | 21.48% |
| 32 | 0.003 | 32,000 | 99.95% | 99.95% | 22.41% |
| 64 | 0.001 | 11,000 | 99.90% | 99.51% | 26.27% |
| 64 | 0.001 | 22,000 | 100.00% | 100.00% | 26.12% |
| 64 | 0.003 | 11,000 | 14.75% | 15.38% | 14.60% |
| 64 | 0.003 | 22,000 | 16.50% | 16.99% | 17.33% |
