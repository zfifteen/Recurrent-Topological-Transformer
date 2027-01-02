# Two-hop retrieval for #1 and #19

Two hops can test whether changing communication helps the model use the first lookup to choose the second at fixed weights.

## Gate result

**Seven of ten seeds met the learning rule. Eight were required.** A later
[fixed-weight intervention](fixed-weights.md) used these checkpoints
without reopening the gate. Full attention averaged
99.96% and 82.68% on one and two hops at 56,000 updates, then 99.98%
and 82.91% at 64,000. All seeds cleared one hop at both checkpoints.
Seeds 302, 304 and 306 missed two hops at both. All fits completed.
We stopped before the 200-update timing run. No sparse model, replay
intervention or tuning run was started during the gate.

Each entry gives one-hop / two-hop correct out of 1,280 per hop.
The two bold columns decide the gate. Both counts in both columns
must reach 1,152. [Raw counts](../examples/two-hop-gate.json) include
the controls and passing seeds.

| Seed | 8k | 16k | 24k | 32k | 40k | 48k | **56k** | **64k** | Pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 301 | 1277/210 | 1241/1253 | 1280/1280 | 1280/1280 | 1280/1280 | 1280/1280 | 1280/1280 | 1280/1280 | Yes |
| 302 | 1277/197 | 1279/174 | 1271/180 | 1277/239 | 1278/825 | 1280/935 | 1280/935 | 1280/962 | No |
| 303 | 1167/176 | 1185/195 | 1280/195 | 1280/197 | 1280/159 | 1279/210 | 1275/1234 | 1280/1280 | Yes |
| 304 | 1280/185 | 1279/203 | 1280/178 | 1280/180 | 1274/211 | 1280/540 | 1280/556 | 1280/548 | No |
| 305 | 1279/220 | 1275/1263 | 1277/1280 | 1280/1280 | 1280/1280 | 1278/1274 | 1280/1280 | 1278/1249 | Yes |
| 306 | 1274/181 | 1280/183 | 1280/191 | 1279/175 | 1280/184 | 1280/184 | 1280/178 | 1280/173 | No |
| 307 | 1255/901 | 1280/1280 | 1280/1280 | 1280/1280 | 1280/1280 | 1280/1280 | 1280/1280 | 1280/1280 | Yes |
| 308 | 1280/193 | 1278/1277 | 1234/1262 | 1280/1280 | 1280/1280 | 1280/1280 | 1280/1280 | 1280/1280 | Yes |
| 309 | 1280/1280 | 1280/1280 | 1280/1280 | 1280/1280 | 1280/1280 | 1280/1280 | 1280/1280 | 1280/1280 | Yes |
| 310 | 1278/1265 | 1280/1280 | 1280/1280 | 1280/1280 | 1280/1280 | 1280/1280 | 1280/1280 | 1280/1280 | Yes |

| Control, in record order | One hop | Two hops |
| --- | ---: | ---: |
| Return start | 0% | 0% |
| First target | 100% | 0% |
| One backward step | 0% | 0% |
| Two backward steps | 0% | 20% |
| Two backward if any self-link, otherwise one | 0% | 0% |
| Two backward if exactly one self-link, otherwise one | 0% | 0% |
| Uniform | 12.50% | 12.50% |
| Exclude start | 14.29% | 14.29% |
| Exclude visited letters | 14.29% | 16.67% |
| Also exclude self-links | 16.38% | 19.67% |

The reverse two-step rule succeeds on four-cycles. The elimination
rows are exact uniform expectations, with partial information supplied.
The seven passing runs demonstrate that the dense model can solve the
task on this panel. The observed failures concern training reliability.
No adaptive contrast was observed, so neither routing decision applies.
The three-hop record used a different split, training budget and target
mix. Its two-hop scores are context, not a matched treatment comparison.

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

## Archive findings

**Seed 105 lost three-hop performance abruptly.** The mixed model's
per-update three-hop cross-entropy was still tiny for over a thousand
updates after restoring its [Stage B](retrieval-diagnostic.md) state.
[Stage C](retrieval-reliability.md) records show a jump over three
updates, then persistent high loss. These are pre-update losses on fresh
16-example three-hop minibatches, in nats.

| Update or inclusive interval | Loss (mean for intervals) |
| --- | ---: |
| 64,000 | 0.000000880 |
| 64,001 to 65,000 | 0.000000465 |
| 65,001 to 65,100 | 0.000000372 |
| 65,101 to 65,200 | 1.444633 |
| 65,136 | 0.000000289 |
| 65,137 | 0.015353 |
| 65,138 | 4.037478 |
| 65,139 (maximum) | 4.679937 |
| 65,201 to 65,300 | 1.982372 |
| 65,201 to 72,000 | 1.965315 |
| 72,000 | 1.945205 |

The 100-update means use nonoverlapping windows ending on multiples of
100. The largest increase was into the window starting at 65,101. The
first post-64,000 value above 0.0001 occurred at 65,137. The archived
files were checked against the saved SHA-256 manifests. No new fit was
used for this analysis.

* B-105-8-mixed/loss.csv: `f7bc09322f7fbcfbcdf7338066965c2ecdc3ec7d8c8a4d5f2cbb09ae9a15290d`
* C1-105/loss.csv: `f1816fe6177077630da25bf9f2558884fd7a1a79e9b940f2056a693367800b7c`

[Inside the Loop, appendix A](https://arxiv.org/pdf/2610.24135) uses
AdamW, warmup, cosine decay and clipping. RTT used constant-rate Adam.
[Thilak et al.](https://arxiv.org/abs/2206.04817) describe cycles of
instability with a characteristic last-layer weight norm pattern. A loss
spike alone cannot establish that mechanism. The causal explanation
remains open and the three-hop study stays paused.

All eight mixed development runs crossed 90% at two hops. The five
four-pass seeds reached that level by 24,000. Counting checkpoints
strictly after first crossing in each run gives 3 for A, 52 for mixed B
including C1 continuations and 9 for C2. All 64 remained above 90%.
This tally excludes replacement curricula which dropped earlier hops.
It is descriptive evidence used for task selection.

## Verification and reproduction

[Plan 9d7d760](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/9d7d760)
preceded the training instrument at 919056e, decision code at 83f1d4c
and [counts at d153f74](https://github.com/zfifteen/Recurrent-Topological-Transformer/commit/d153f74).
Started from d9e578e in an isolated worktree on Apple M1 Max arm64,
macOS 27.3.1, `/usr/local/bin/python` 3.13.0, NumPy 2.3.5 and
PyTorch 2.10.0. Five independent single-thread processes at a time.
Training and scoring used 4,824.47 CPU seconds. With tabulation and
record checks the measured total was 4,827.42 seconds (80.46 CPU
minutes of 100). Energy unmeasured. This is one host. [Issue #19](https://github.com/zfifteen/Recurrent-Topological-Transformer/issues/19)
reports differences when retraining earlier recipes on Linux. Their
cause remains unresolved.

Verified all 80 model and Adam checkpoints and 640,000 pre-update loss
rows locally. Recounted 204,800 predictions against independent walks
over the raw source-target pairs. The archive includes cumulative digests
of ordered training examples in each checkpoint. No scheduling test
scoring. The following records the completed commands in a fresh output
directory. The stop rule remains in effect. CI does not launch these fits.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for seed in 301 302 303 304 305 306 307 308 309 310; do
  python -c "from rtt_train.two_hop import gate; gate($seed)"
done
python -c 'import json; from rtt_train.two_hop_report import gate_report; print(json.dumps(gate_report(), indent=2))'
```
