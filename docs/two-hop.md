# Two-hop retrieval for #1 and #19

Two hops can test whether changing communication helps the model use the first lookup to choose the second at fixed weights.

## Plan committed before any two-hop routing result

We changed the target after inspecting development learning curves,
before any routing result on this task. Two hops held up in mixed
development runs after learning, including the interval when seed 105
lost three hops. The [three-hop failures](retrieval-reliability.md) stand.
Three hops and scheduling are paused. Only five of ten original full
attention seeds reached 90% on two hops under a different recipe and
split. The present confirmation is fresh. Any conclusion is limited to
two-hop retrieval on unseen written maps from familiar cycle structures.
A successful prediction need not reveal the internal lookup algorithm.

### Gate, 100 CPU minutes

Train seeds 301 through 310. Full attention, four shared passes, width
32, constant Adam 0.001, CPU float64, 64,000 updates, zero output head,
no meeting bias or triangles. Keep the original eight-letter final-answer
loss and fresh 19-byte prompts. Each update contains 24 of each hop,
three per answer per hop. Use the five equally frequent training shapes
and the Stage B per-hop streams. Reserve panel 7303 as specified for
[confirmation](retrieval-reliability.md#conditional-confirmation).
Exclude the 7302 evaluation maps when selecting the new panel. Preserve
the generator's sequence of shuffles and discard the third-hop queries.
Use 256 distinct mappings per shape, 1,280 questions per hop. Exclude
all panel maps from training under any order, start or hop. Relabelings
outside the reserved set are allowed. Score uniform, start, first target,
backward and elimination controls on the same panel.

Record hits by hop, individual predictions, model and Adam every 8,000
steps and pre-update loss by hop at every step for all fits. Check NumPy
agreement at initialization and prefix causality. A gate success needs
at least 1,152/1,280 at both hops at **both** 56,000 and 64,000. Require
at least eight successes. Count failures against the threshold, report
every seed and stop on failure without tuning.

### Routing, conditional on gate and timing, 450 CPU minutes

If a problem-specific selection beats both a changing content-independent
schedule and frozen selection, and its gain disappears with unrelated
routes at the same weights, the comparison would support the claim on
two hops.

Before any sparse study fit time 200 actual adaptive updates on development
seed 103 with the same batch generator, loss logging, initialization and
thread settings. Exclude one-time setup from the update timer. Include
the timing run in the budget. Project ten times 64,000 times the measured
seconds per update times 3.4 (three four-pass fits plus 0.4 for one pass
using the Stage B time slope, 191/506), plus 5% for setup, checkpoint
scoring and interventions and the timing run itself. Stop if this exceeds
27,000 CPU seconds. No alternative recipe. Track actual CPU time as well.

Use the same ten seeds, paired starts, batches, update count and panel as
the gate. Reuse its fits as full attention. Train separately with five
earlier keys where available plus self:

* A selects on each of four passes.
* B keeps the first support for four passes during training and scoring.
* C uses the same four scheduled sets for every prompt, seed and update.
  Shuffle each query's earlier indices in ascending query order with one
  Python Random(7304). Consume five consecutive positions per pass in
  circular order. Twenty slots cover all 18 or fewer earlier positions.
  Rows with at most five predecessors necessarily use all of them.
* D makes one adaptive pass.

Compute dense scores in every arm and reweight the selected keys.
At each saved A checkpoint also score frozen first-pass routes and
replay adaptive masks of another prompt. Within each hop, shuffle panel
indices with one Random(7305) in hop order and assign the next index in
that cycle as donor. Keep recipient states and scores. Check donor
identity, self replay, key counts, causal order and schedule coverage.
Include every seed. Report all checkpoint scores and paired differences
against C (primary), B, own replay, own frozen, D and full separately.

At 64,000 use ten paired seed differences in two-hop percentage points,
two-sided 95% Student intervals (9 df) conditional on this panel and
schedule. Support requires mean A minus C, B and own replay each at
least five points and all three lower bounds strictly positive. Count
against if A reaches 90% at both hops in at least eight seeds at the
final checkpoint and the upper A minus C bound is strictly below five
points. Otherwise inconclusive, including incomplete pairs. Selection
indices carry no gradient. Treat failure to learn as a training problem.
No efficiency or energy inference.

### Archive only

For mixed eight-pass seed 105, check loss-file hashes and inspect the
three-hop training loss from 64,000 through 72,000, including consecutive
100-update means around the largest rise. Distinguish a transient maximum
from a sustained change. No training or intervention for this check.
