# When three keys produce no triangle

[Architecture](architecture.md) · [Scheduling data](scheduling.md) · [Per-seed counts](../examples/triangle-audit.json) · [Validation results](../examples/routing-comparison.json)

With three earlier keys, a query has three possible pairs. The triangle message can use a pair only when the later key also reads the earlier one. If all three links are absent, the query gets no direct triangle contribution. It can still receive ordinary attention and information mixed during earlier passes.

## Reproduce on a CPU

Use the [lab setup](lab-guide.md). These commands regenerate the seed-17 scheduling data, count first-pass triangles, then fit and evaluate the readouts. The two analyses read only training or training plus validation. Neither uses test labels.

```sh
python scheduling.py --seed 17 --views 4
python triangle_audit.py > runs/triangle-audit.json
OPENBLAS_NUM_THREADS=1 python routing_comparison.py > runs/routing-comparison.json
diff examples/triangle-audit.json runs/triangle-audit.json
diff examples/routing-comparison.json runs/routing-comparison.json
```

The original run appeared in 978eb98. The expanded evaluation starts from c4847c7. It used Linux x86_64, Python 3.12.16 and NumPy 2.3.5. The previous six-condition comparison ran in about 59 seconds with 63,544 KiB peak resident memory, including offline diagnostics. Energy and joules per correct answer were unmeasured. No Apple hardware measurements were made.

## First-pass audit

[triangle_audit.py](../triangle_audit.py) measures the final question mark of each of the 1,016 training prompts. It counts links among the selected keys. Each such link closes exactly one triangle ending at that query. It uses the reference initialization, width 24 and three previous keys. The first selection precedes any message, so triangle gain cannot affect it.

| Weight seed | Mean triangles with score routing | Queries with zero | Fraction |
| ---: | ---: | ---: | ---: |
| 17 | 1.588 | 109 | 10.7% |
| 18 | 1.347 | 226 | 22.2% |
| 19 | 1.737 | 89 | 8.8% |
| 20 | 1.185 | 223 | 21.9% |
| 21 | 1.469 | 160 | 15.7% |

Score routing left **807 of 5,080 observations (15.89%)** without a triangle. Both alternative rules reduced that count to zero. The observations reuse 254 training families across views and seeds. They do not estimate prevalence in a pretrained model.

## Three selection rules

All three process queries in position order. They use a stable ranking by score and favor the earlier position on ties. Here k counts prior keys. The self-link stays separate. Each rule runs again on every recurrent pass unless routes are frozen.

| Policy | If no selected pair is linked | Prior keys |
| --- | --- | --- |
| `score` | Keep the highest scores unchanged | Up to k |
| `swap` | Keep the top k minus one and replace the weakest key with the highest-scoring outside neighbor of a retained key | Up to k |
| `expand` | Keep all k and add the highest-scoring outside neighbor of any selected key | Up to k plus one |

Use `python rtt.py --policy swap` or `python rtt.py --policy expand`. The default remains `score`. For dense attention, a budget of one or fewer than k predecessors, all three use the original support. Expansion is an explicit rule. A learned variable budget remains a separate research question.

### Why one replacement suffices

For k at least two, every prefix with at least two positions is connected when we ignore arrow direction. Position one reads zero and every later position reads at least one earlier key. Thus every vertex in that prefix has a neighbor. If none of the selected keys link to each other, every neighbor of a retained key lies outside the original selection. Choosing one of those neighbors closes a triangle. This argument depends on the reference mask and would need checking for a windowed or segmented model.

For example, suppose positions 3, 4 and 5 each read 0, 1 and 2. Position 6 selects 3, 4 and 5. No triangle ends at 6. Replacing 5 with 1 closes two triangles at 6 using the same number of keys. Adding 1 while preserving 5 closes three. A [unit test](../tests/test_triangle_routing.py) checks both the counts and the resulting message.

There is a useful boundary case. At k = 2 the swap rule always attaches the new vertex along a filled triangle from the third position onward. Every new cycle is filled, so the first Betti number stays zero. Improving local triangle coverage can remove variation in a global topology measurement.

## Does coverage help prediction?

[routing_comparison.py](../routing_comparison.py) fits a fresh linear ridge classifier on the final byte's hidden state for each policy, seed and gain. It reuses the [pilot readout and bootstrap](routing-pilot.md). Each random RTT block stays fixed for four passes. Gain zero disables the product term while still applying the selected routes. Gain one enables it. The experiment matches parameters, inputs and passes. Only score and swap also have identical link counts. Both topology-aware rules incur additional selection work.

The [control audit](control-audit.md) explains the two balancing rules. Path counts constraints reached through selected messages. Edit counts constraints where each endpoint substitution separately changed the final state. Self is the final query's mean diagonal attention on pass four. The JSON gives every pass. Odd witnesses count infeasible prompts with a visible odd cycle across seeds. The local two-count classifier scored 84.21% raw, 68.54% square balanced and 50% jointly balanced on the original validation split.

| Gain | Mode | Raw | Square balanced | Joint balanced | Path | Edit | Self | Odd witnesses |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Score | 51.65% | 50.48% | 49.08% | 48.02% | 67.76% | 15.65% | 46/760 |
| 0 | Swap | 51.71% | 51.56% | 50.33% | 45.41% | 66.03% | 16.19% | 31/760 |
| 0 | Expand | 52.70% | 52.09% | 50.08% | 49.61% | 69.42% | 15.23% | 48/760 |
| 1 | Score | 52.04% | 53.09% | 52.08% | 48.15% | 68.54% | 15.14% | 45/760 |
| 1 | Swap | 52.04% | 53.71% | 52.08% | 45.09% | 66.66% | 15.72% | 37/760 |
| 1 | Expand | 51.05% | 51.78% | 50.08% | 49.67% | 70.00% | 14.81% | 55/760 |

The [same controls](routing-pilot.md#controls) give 100% for the hand-built parity readout and 71.05% raw or 50% balanced for the four-cycle lookup. The JSON includes pair-preserving permutation bands. At gain one with score routing, the final query's triangle norm divided by ordinary message norm was 0.232, 0.175, 0.163 and 0.150 across passes. We sum Euclidean norms over all validation rows and seeds before dividing, before applying gain or output projection. A measurable contribution need not help classification.

With gain one, swap changed the number correct relative to score by **+1, +5, +5, +1, and -12** across the five seeds. Each policy scored 791 correct out of 1,520 validation predictions. The paired 95% bootstrap intervals for the accuracy difference were -1.97 to +1.38 percentage points across seeds and -2.04 to +1.97 across families. Expansion used 3.81% more selected links across training and validation and scored 776 correct. All reported paired intervals in the JSON include zero.

The experiment found no reliable predictive gain. A closed triangle permits a contribution, but a small weight or an uninformative value can make that contribution negligible. Replacing a key also changes the ordinary message. The triangle rule changes earlier rows too, so a final query can change even if its original selection already contained a triangle.

## Decision

Keep the original score rule as the default. Compare the three rules after training the block, and measure contribution norms alongside triangle counts. For a causal test, include swaps matched on displaced attention mass and key distance that leave triangle availability unchanged. Compare a learned controller with both fixed-budget routing and a score-only control at the same average link count and measured cost. The [intervention protocol](experiments.md#stage-3-test-causality) describes further checks.
