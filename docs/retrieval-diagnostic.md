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
