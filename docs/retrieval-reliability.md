# Retrieval reliability for #1

This step could change belief in the central claim only by making the task reliable enough to test routing.

## Result

**Neither recipe made retrieval reliable enough to test routing.** Longer
mixed training passed two of three development seeds. Cumulative training
passed one. No recipe was frozen. The confirmation panel was not drawn,
seeds 301 to 310 were unused and no routing arm ran. The failed original
gate stands. [Step 2](retrieval.md#step-2-conditional-on-a-pass-and-report)
is a draft only.

The required minimum was 1,152 correct out of 1,280 on **each** hop at
**both** checkpoints. Entries show hits on one, two and three hops, in
that order. [All scores](../examples/retrieval-reliability.json) include
each 8,000-update checkpoint.

| Recipe | Seed | Penultimate | Final | Pass |
| --- | ---: | --- | --- | --- |
| C1 mixed, 120k and 128k | 103 | 1280 / 1280 / 1280 | 1280 / 1280 / 1280 | Yes |
| C1 | 104 | 1280 / 1278 / 267 | 1280 / 1270 / 359 | No |
| C1 | 105 | 1280 / 1280 / 1279 | 1280 / 1280 / 1280 | Yes |
| C2 cumulative, 56k and 64k | 103 | 1280 / 1280 / 1280 | 1280 / 1280 / 1280 | Yes |
| C2 | 104 | 1280 / 605 / 277 | 1280 / 607 / 273 | No |
| C2 | 105 | 1280 / 1278 / 257 | 1280 / 1273 / 244 | No |

The extra time revealed a reversal. Mixed seed 105 was perfect on three
hops at 64,000, fell to 183 at 72,000, stayed below 190 through 112,000
and recovered to 1,279 at 120,000. Seed 103 sustained its late crossing.
Seed 104 never reached 90% on three hops at any observed checkpoint in
either recipe. At the original 56,000 and 64,000 mixed checkpoints,
only 105 met the two-checkpoint rule. With three seeds on one panel,
these counts cannot establish a population success rate.

Cumulative training retained one-hop performance (all three perfect at
the last two checkpoints). It did not ensure two-hop learning for 104
or three-hop learning for 104 and 105. This comparison does not isolate
duration, hop exposures or training order individually. No further
diagnostic was run.

## Plan committed before training

The [original failure](retrieval.md#gate-result) stands. In the
[written-map diagnostic](retrieval-diagnostic.md#stage-b-result), eight
mixed passes solved every question for seeds 103 and 105. Seed 103 first
passed at 64,000, the last checkpoint. Seed 104 never passed. A longer
run might allow late learning, but a single crossing might also reverse.
If independent seeds each passed with probability 2/3, the binomial
probability of at least eight of ten would be 29.91%. Three observations
do not establish that rate.

Use only development seeds 103, 104, 105 and the identical Stage B panel
(7302). Keep the five equally frequent cycle structures, written mapping
exclusion regardless of edge order or query, 48 fresh prompts per batch,
eight shared full-attention passes, width 32, Adam 0.001, no meeting bias
or triangles, CPU float64 and final-answer cross-entropy. The comparison
is between recipes with different budgets and exposures. No causal effect
of curriculum alone is identified. Combined limit 110 CPU minutes.

* C1. Load model and Adam at 64,000 from each mixed Stage B run. Check
  the file digests, optimizer steps and predictions. Restore all three
  sampling streams, duplicate filters and batch shuffle by consuming
  the identical first 64,000 batches without model updates. Continue
  through 128,000. Compare the same seeds at 56,000 and 64,000 as context.
* C2. Start from those seeds' original initialization with fresh Adam.
  Use 48 one-hop examples for updates 1 through 8,000. Use 24 each of
  one and two for 8,001 through 24,000. Use 16 each of all three through
  64,000. Retain the same per-hop streams throughout. This adapts the
  cumulative range in [Sesodia et al., section 3.3](https://arxiv.org/pdf/2610.24135)
  to three hops and leaves 40,000 updates to learn the full mixture.

Check NumPy agreement at initialization and causal prefixes. Save model,
Adam, individual predictions and exact per-hop hit counts every 8,000
updates, plus pre-update loss by hop each step. Count a seed only if all
three scores reach 1,152/1,280 at **both** last checkpoints (120,000 and
128,000 for C1, 56,000 and 64,000 for C2). Report failures and every
seed. Retain the established baselines (three-hop uniform 12.5%, start
and first target 0%, strongest declared reverse shortcut 40%, elimination
of visited nodes and self-links 24.67%). Prefer C2 if all three pass.
Otherwise choose C1 only if all three pass. If neither qualifies, stop.
No follow-up diagnostics. No use of the discarded replacement curriculum
as a candidate.

## Conditional confirmation

A successful dense gate would establish a reliable task on which the
routing hypothesis could be tested.

Only after committing a winning recipe, train it from scratch on ten
fresh seeds 301 through 310. Reserve a common new panel (7303), excluding
the Stage B evaluation maps when drawing the panel. As in Stage B, take
256 distinct written maps per structure in complete cyclic renaming
groups, one prompt per hop per map. Exclude every reserved written map
from training, allowing renamed maps outside that set. No tuning. Use
the final checkpoint alone. Require at least eight seeds to reach at least
1,152/1,280 on each of the three hops simultaneously. Failures count
against the threshold. Report all counts, baselines and the Wilson 95%
interval on seed success conditional on the panel. Budget 180 CPU minutes
for C2 or 350 for C1. Keep the same archive cadence, retaining all
checkpoints as the future dense reference. Stop and report either way.
No routing run, scheduling fits or scheduling test access.

## Reproduction and audit

From 004fdb6 in a clean detached worktree on Apple M1 Max, arm64 macOS
27.3.1, `/usr/local/bin/python` 3.13.0, NumPy 2.3.5, torch 2.10.0.
[Plan](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/7a4e6f1)
preceded the [training change](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/8ec3c49).
All six fits completed. Total process CPU time for training, scoring,
tabulation and archive verification was 5,683.86 seconds (94.73 of 110
minutes). Energy unmeasured. No scheduling test scoring.

Stage B did not serialize generator state. Reconstructing its prefix
preserves each independent random generator and seen-prompt set.
Extending the mixed stream length leaves the sampling loop unchanged.
The original three 64,000 model and Adam files and prediction files
matched their archived digests. Loaded Adam steps were 64,000 and the
restored predictions matched byte for byte. At 8,000, C2 model weights,
optimizer states and prediction files matched the identical one-hop
prefix of the previous ordered run for each seed. NumPy initial-state
agreement and causal prefixes were checked on all eight passes.

The local archive retains 48 new model and Adam checkpoints, per-hop
losses for 384,000 updates and 184,320 scored rows plus the three
restored prediction files. Independent walks over raw pairs verified
targets and a recount of every saved prediction matched the published
scores. Digest checks covered all 105 files.

These are the completed commands, outside CI. The C1 parent directory
`runs/parents` points to the saved Stage B `retrieval-diagnostic`
directory containing `B-{seed}-8-mixed/64000.pt` and `64000.csv`.
The weights are local. Use separate processes with OMP_NUM_THREADS,
OPENBLAS_NUM_THREADS and MKL_NUM_THREADS set to 1. No new fit or
diagnostic is authorized.

```sh
for seed in 103 104 105; do
  for recipe in C1 C2; do
    python -c "from rtt_train.reliability import develop; develop($seed, '$recipe')"
  done
done
python -c 'from rtt_train.reliability import report; import json; print(json.dumps(report(), indent=2))'
```
