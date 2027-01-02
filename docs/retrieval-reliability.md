# Retrieval reliability for #1

This step could change belief in the central claim only by making the task reliable enough to test routing.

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
