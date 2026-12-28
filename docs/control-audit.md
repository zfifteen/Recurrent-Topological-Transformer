# How much information gets through a route?

[Evaluation protocol](experiments.md) · [Original data](scheduling.md) · [New manifest](../examples/joint-manifest.json)

This December 28 audit starts from 6b00d74 and follows reviews #5, #6 and #8. We changed two things separately. We checked which inputs can affect a random block. We also built a second scheduling benchmark because a simple shortcut beats every state readout on the original data.

## A shortcut that survived balancing

Count the paths that use exactly three edges and four distinct meetings. For each middle edge, multiply the two endpoint degrees after subtracting one from each. Subtract the number of common neighbors to exclude a repeated outer vertex. Sum over undirected edges. A chain of four meetings contributes one, a square contributes four and a triangle contributes zero.

We fitted the same standardized ridge readout as the pilot to this count and the number of squares. No text embeddings or RTT weights were involved. The table audits the benchmark. Only this predetermined shortcut was evaluated on test and larger. All RTT comparisons use training and validation.

| Dataset | Split | Raw | Square balanced | Jointly balanced | Rows in joint score |
| --- | --- | ---: | ---: | ---: | ---: |
| Original | Validation | 84.21% | 68.54% | 50% | 60/304 |
| Original | Test | 77.63% | 65.92% | 50% | 116/304 |
| Original | Larger | 69.04% | 62.30% | 50% | 1,384/2,248 |
| Joint | Validation | 50% | 50% | 50% | 424/424 |
| Joint | Test | 50% | 50% | 50% | 424/424 |
| Joint | Larger | 50% | 50% | 50% | 1,424/1,424 |

The joint score gives equal weight to each observed combination of the two counts that contains both labels. Within each combination, each label gets half its weight. Any prediction using only these counts scores exactly 50% under this weighting. Only five combinations spanning 15 original validation families qualify. This small subset cannot support precise estimates.

### A separate benchmark for the next model

Use `python scheduling.py --joint` to generate 11 and 12 meeting graphs with exactly as many constraints as meetings. Reserve 13 meetings for extrapolation. All sizes differ from the original pilot. Keep the old matching rules and add exact matches on both counts. As before, prevent family overlap and check every label with both solvers. A total of 334 families train the readout. Validation and test each have 106 families, including ten disconnected families. The larger split has 356 families. Each family has four views.

At fixed vertex count, a single insertion or deletion necessarily leaves this dataset. In contrast, all 76 original validation families have a training neighbor at distance one when checking both directions. Of these, 33 have neighbors of both labels, 22 only feasible and 21 only infeasible. Store all tied neighbor labels rather than arbitrarily picking one. Report counts but suppress subgroup accuracy below ten families or when only one label occurs. `beyond_one_edit` means no one-edge neighbor was found at fixed size, without estimating a greater distance.

The new benchmark changes size, density and graph distribution together. Each connected graph has a single independent cycle, so its parity determines feasibility. Other structural cues may remain. Use the original split for controlled one-edge interventions. Never pool splits across versions or interpret a change between versions as an architectural effect.

## Selected paths and input edits measure different things

The selected-path statistic traces residuals and selected keys backwards from the question mark. It treats each pass as one simultaneous update. For every validation prompt, replace one constraint letter at a time by the next meeting name, wrapping around. Count a letter if the final state changes under exact array comparison. Count a constraint if **each** of its two separate edits changes the state. Average over constraints within each prompt and then over prompts and weight seeds. The JSON calls this `effective_constraint_coverage`.

Edits can create self-conflicts or duplicates. We test byte sensitivity, without interpreting edited graphs as labeled problems. A bit change need not change a prediction, and a single substitution can miss other influences. These numbers are neither a reasoning score nor a bound on usable evidence. Hold the donor masks fixed during each edit. Frozen routing selects its first mask again for the edited input. A test checks that replaying fixed masks keeps off-path edits from changing the final state.

On the original data at gain one, adaptive routing reacted to 4,834 of 10,652 off-path letter edits. Plain replay reacted to zero. Frozen routing reacted to 4,455 of 15,590. Equal average selected-path coverage leaves different sensitivity to changes outside the selected paths. In particular, the 0.72 point difference between the adaptive and replay rules that reject exactly when a visible odd cycle exists is specific to that rule. It is not an accuracy ceiling for other predictors.

### Matching attention to self creates a second information channel

Plain replay uses recipient scores on donor keys. Those keys may score poorly against the recipient's own position. In the mass replay diagnostic, copy the recipient's own adaptive diagonal weight for every position and pass. Allocate the remaining probability over donor-selected keys by the recipient's softmax. The first position still attends only to itself. This closed form needs no logit search. Tests verify the proportions and the pilot checks exact diagonal equality at every validation position.

This control requires a separate adaptive pass. Recomputing its targets for each edit allows information to travel through those scalars even when the donor mask stays fixed. On the original validation data this produced 7,934 changes among 10,652 off-path edits at gain one. Matching self weights can increase input sensitivity. Treat this as a diagnostic, never a deployment comparison at equal compute.

On the original validation split at gain one, the final query paid 15.14% to itself on pass four under adaptive routing and 29.48% under plain replay. Adaptive minus plain replay was +0.99 raw points. Adaptive minus mass replay was +1.97, with a crossed 95% interval of -2.96 to +6.91. Neither contrast establishes a benefit.

The original donors include 36 matched partners among 1,016 training rows and 28 among 304 validation rows. Same-label counts were 464 and 160. Gain-one replay scored 56.43% on partners and 50.51% on others. These are descriptive subgroups. Donors were assigned by length and family, without using labels. Some lengths have very few families.

## Joint benchmark pilot

[Readout results](../examples/joint-pilot.json) · [Joint edit audit](../examples/joint-influence.json) · [Original edit audit](../examples/influence.json) · [Original pilot](routing-pilot.md)

The joint benchmark keeps all 424 rows under either weighting. Equal weights across count combinations still change the relative importance of examples. Path and edit use the definitions above. Self is mean attention to the final query itself on pass four. Odd witnesses count visible odd cycles on infeasible examples, once per example and weight seed. The local classifier scored 50% under all three metrics.

| Gain | Mode | Raw | Square balanced | Joint balanced | Path | Edit | Self | Odd witnesses |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Adaptive | 49.86% | 51.65% | 51.37% | 46.13% | 66.32% | 12.43% | 21/1060 |
| 0 | Frozen | 47.74% | 45.33% | 47.48% | 25.57% | 40.15% | 21.15% | 3/1060 |
| 0 | Replay | 49.15% | 50.98% | 50.35% | 46.13% | 46.13% | 23.37% | 11/1060 |
| 0 | Mass Replay | 49.58% | 50.92% | 50.38% | 46.13% | 82.58% | 12.43% | 11/1060 |
| 1 | Adaptive | 49.53% | 50.61% | 50.68% | 46.23% | 67.14% | 11.93% | 21/1060 |
| 1 | Frozen | 47.78% | 46.22% | 47.76% | 25.57% | 40.27% | 19.96% | 3/1060 |
| 1 | Replay | 49.67% | 51.83% | 50.71% | 46.23% | 46.23% | 23.12% | 14/1060 |
| 1 | Mass Replay | 50.19% | 52.97% | 50.95% | 46.23% | 82.91% | 11.93% | 14/1060 |

With triangle gain one, adaptive minus replay was -0.14 raw percentage points. The crossed seed and pair interval was -4.95 to +4.48. Adaptive minus mass replay was -0.66 points with an interval of -4.95 to +3.45. The [bootstrap](routing-pilot.md#original-comparison) conditions on one split and donor assignment. Only 21 of 1,060 adaptive infeasible observations had a visible odd cycle. The new benchmark removes two specific shortcuts. These five random initializations provide no reliable evidence of an advantage from changing routes.

## Meaning-preserving endpoint changes

The [presentation experiment](../examples/presentations.json) uses the original data at gain one. For each validation draw, independently reverse each constraint's endpoints with probability one half. Preserve names, order, headers, families, labels and split-local donor row IDs. Recompute each donor's masks on the corresponding draw. Fit once on unchanged training prompts for each condition and initialization. This deliberately isolates validation sensitivity. It differs from changing the training set too.

Each contrast below averages the five weight seeds within each draw, in percentage points. The spread is the population standard deviation across the five new draws. It is not an uncertainty interval. A flip is a change in the binary prediction relative to the original orientation.

| Adaptive minus | Original | Mean over draws | SD | Comparator predictions flipped |
| --- | ---: | ---: | ---: | ---: |
| Frozen | +1.71 | +1.21 | 1.15 | 29.54% |
| Replay | +0.99 | +0.26 | 1.94 | 37.97% |
| Mass replay | +1.97 | +0.11 | 1.23 | 38.57% |
| Swap | 0.00 | -0.51 | 0.76 | 33.97% |
| Expand | +0.99 | +0.04 | 0.75 | 33.49% |

Adaptive predictions themselves flipped 32.46% of the time. The adaptive minus replay difference varied from -3.22 to +2.04 points and reversed sign on two draws. These draws reuse the same graph families. Counting them as additional independent graphs would overstate precision.

## Reproduce the experiments

Use the [CPU environment](lab-guide.md). Start with Python 3.12.16, NumPy 2.3.5 and the repository root. The runs use width 24, four recurrent passes, three prior keys, paired weight seeds 17 through 21 and triangle gains zero and one unless specified. Expansion permits an additional key. Training affects only the final ridge readout. We measured neither energy nor joules per correct answer. No energy meter was available. The edit audit is an offline analysis with one rerun per letter per condition. It can take several minutes. Adjust the worker count to limit CPU use.

```sh
export OPENBLAS_NUM_THREADS=1
python scheduling.py --seed 17 --views 4
python scheduling.py --joint --seed 17 --views 4
diff examples/scheduling-manifest.json runs/scheduling/manifest.json
diff examples/joint-manifest.json runs/joint/manifest.json
python probe.py > runs/routing-pilot.json
python routing_comparison.py > runs/routing-comparison.json
python presentations.py > runs/presentations.json
python influence.py --workers 5 > runs/influence.json
python probe.py --data runs/joint > runs/joint-pilot.json
python influence.py --data runs/joint --pilot-only --workers 6 > runs/joint-influence.json
for name in routing-pilot routing-comparison presentations influence joint-pilot joint-influence
do
    diff "examples/$name.json" "runs/$name.json"
done
python -m unittest discover -s tests -v
```

To check the local baseline on every held-out split without fitting an RTT model, run the following after generation.

```sh
python - <<'PY'
import json
from pathlib import Path
from evaluation import Evaluation
from probe import local_control

for version in ("scheduling", "joint"):
    def rows(split):
        path = Path("runs") / version / (split + ".jsonl")
        return list(map(json.loads, path.read_text().splitlines()))
    train = rows("train")
    for split in ("validation", "test", "larger"):
        metrics = Evaluation(train, rows(split))
        print(version, split, local_control(train, metrics))
PY
```
