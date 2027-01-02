# Multi-step retrieval

If the shared block learns unseen three-hop chains with all links available, we can meaningfully test whether changing communication routes helps it follow those chains.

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

If an adaptive block outperforms both a separately trained frozen block and unrelated routes at its own weights, the evidence will favor the claim that rearranging communication adds capability.

Use the frozen recipe, same training streams and initialization for ten
paired seeds. Train separately within 600 CPU minutes.

| Arm | Earlier keys | Passes | Policy |
| --- | ---: | ---: | --- |
| A | 3 | 4 | Reselect every pass |
| B | 3 | 4 | Keep the first support with `freeze=True` in training and evaluation |
| C | 3 | 1 | One pass |
| D | All | 4 | Full reference |

Also evaluate A at its own weights with frozen routes and routes replayed
from a different prompt. Primary comparison is A minus B on unseen
three-hop prompts. Predict that the gap increases from one to three hops.
Report A versus D separately. Scores remain dense. Make no efficiency or
energy claim.

Support requires A minus B and A minus replay each at least five percentage
points with positive lower paired 95% interval bounds. Count against the
claim if A learns yet the upper A minus B bound is below five points.
Everything else is inconclusive, including failure to learn one hop.
Selected indices receive no gradient. Report inability to learn as a
training problem.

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
