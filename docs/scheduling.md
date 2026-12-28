# Two-slot scheduling benchmark

[Home](../README.md) · [Generator](../scheduling.py) · [Reference manifest](../examples/scheduling-manifest.json) · [Pilot](routing-pilot.md)

Can every meeting be assigned to one of two slots so that each conflicting pair uses different slots? The model sees only the prompt. The label is 1 for feasible or 0 for impossible. Keep family and pair identifiers out of model inputs. Regenerate older files to obtain pair IDs.

## Reproduce the reference dataset

Use Python 3.12 from the project root. The generator uses only the standard library.

```sh
python scheduling.py --seed 17 --views 4 --output runs/scheduling
diff examples/scheduling-manifest.json runs/scheduling/manifest.json
python -m unittest discover -s tests -v
```

The command writes train, validation, test and larger JSONL files plus a JSON manifest. The manifest includes SHA-256 digests of the exact UTF-8 JSONL files with LF endings, including row order and pair IDs. The CI manifest comparison therefore detects changes to individual prompts. Reusing an output directory replaces those five files. Keep generated rows under the ignored runs directory. Reproduction uses Python 3.12.16. Use separate directories for other seeds and keep all splits from a single generation together.

## Read a prompt by hand

In the [fixture](../examples/scheduling-pair.jsonl), the first prompt is `09FIFAEBHEEDDIEAAGCIGI?`. The first two digits give the meeting count. Read the following letters in pairs until the question mark. FI means F and I conflict. Reversing the pair makes the same demand.

These two illustrative graphs share a matching key. They come from different sampled pairs. In the first graph, A, E, D, I, F and back to A form an odd cycle. Alternating slots around it forces A to conflict with itself. The second prompt is feasible. Put A, C, E and H in one slot and B, D, F, G and I in the other. Both graphs are connected and have the same degrees, ten conflicts, and zero triangles.

## How labels and splits are checked

1. Draw 12,000 candidates per size with a uniform choice of edge count from n minus one through n plus two. Sample distinct unordered edges. Drop isolates and triangles. Any triangle makes an instance impossible, so leaving them in would provide a shortcut.
2. Assign a canonical family identifier using [partition refinement](../scheduling.py). Within each cell, group vertices by how many neighbors they have in each ordered cell. Refine until stable. Break remaining ties recursively, keeping the smallest adjacency string over branches. Branches related by a swap of identical external neighborhoods are equivalent. Prefix the encoding with vertex count. This exact search targets small graphs and can be expensive on highly symmetric inputs.
3. Deduplicate before pairing. Within each size, match opposite labels on edge count, sorted degree sequence and sorted component sizes. Drop excess unmatched graphs. Split the resulting pairs within size and connectivity groups. Reserve one fifth rounded down for validation and another fifth for test. Keep every ten-vertex graph in the larger split.
4. Generate four views per retained family by permuting meeting names, endpoint orientation and constraint order. Shuffle rows. Reject duplicate prompts, family overlap, incorrect metadata, unexpected multiplicities and class imbalance. The audit requires a stable pair ID across views, with exactly two families of opposite labels, identical matching features and a shared split. These checks apply within one generation. New seeds can reuse families across runs.
5. Compare breadth-first two-coloring against direct enumeration of slot assignments on every labeled simple graph with zero through five vertices and again on every generated prompt. Tests also compare the family partition on all 1,024 five-vertex graphs to all 120 vertex permutations each.

## Reference results

The solvers agreed on 1,100 small graphs including the empty graph and all 3,872 generated rows. Two runs produced byte-identical files.

| Split | Meetings | Families | Rows | Yes | No | Disconnected rows | One-edit no families |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 8 or 9 | 254 | 1,016 | 508 | 508 | 72 | 52 |
| Validation | 8 or 9 | 76 | 304 | 152 | 152 | 8 | 7 |
| Test | 8 or 9 | 76 | 304 | 152 | 152 | 8 | 10 |
| Larger | 10 | 562 | 2,248 | 1,124 | 1,124 | 208 | 128 |

The last column counts infeasible families where deleting one conflict yields a feasible family present in the same split, up to renaming. The exported prompts randomize presentation independently. To create a controlled edit, remove the conflict from the original prompt and retain all other names and order.

Always answering no and a training-majority lookup by byte length, edge count, sorted degrees and triangle count both scored 50% on each split. The lookup resolves ties and unseen keys to no. Exact matching guarantees that any deterministic rule using only those features will split each group evenly between correct and incorrect predictions. That guarantee covers only those features.

## Four-cycle shortcut

A four-cycle is a square of conflicts. For each pair of opposite vertices choose two shared neighbors, then divide the total by two because each square has two opposite pairs. A complete graph on four vertices has three such squares. This statistic belongs to the schedule, separate from the attention graph.

A training-majority lookup using **only** this count, predicting no on ties or unseen counts, correctly classified 708/1,016 training rows, 216/304 validation rows (71.05%), 200/304 test rows (65.79%) and 1,560/2,248 larger rows (69.40%). This is a benchmark audit. Model selection still uses training and validation only.

The original pilot’s descriptive score averages accuracy separately for each label within each four-cycle count. Average the two labels equally, then average equally over counts containing both labels. Return null if none qualify. On validation, counts 0 through 3 retain 284 rows. Count 4 has 20 feasible rows and no infeasible rows. Raw accuracy still includes all 304. The lookup scores exactly 50% under this weighting. It removes the advantage of using this count alone. Other shortcuts can remain. Some cells have only two families, so individual errors carry substantial weight.

Exact matching on this count left just 26 validation and 26 test families with no disconnected cases in either. We retained the existing split. Reproduce this sensitivity check without changing any dataset files.

```sh
python - <<'PY'
import scheduling as s
from unittest.mock import patch
original = s.features
def augmented(n, edges):
    return (*original(n, edges), s.cycle4(n, edges))
with patch.object(s, "features", augmented):
    for split, rows in s.generate(seed=17, views=4).items():
        disconnected = sum(len(s.components(*s.parse(r["text"]))) > 1 for r in rows)
        print(split, len(rows) // 4, disconnected)
PY
```

Deleting one constraint from 62 of the 76 validation families can produce a training family up to renaming. Another three require two deletions. The remaining 11 have no match within two deletions. This historical calculation is directional. The [evaluation code](../evaluation.py) now checks both directions. All 76 validation families are one edge from training. Just two are disconnected. See the [joint benchmark](control-audit.md) for a split without one-edge neighbors and with both local counts controlled.

This benchmark deliberately concentrates on harder examples. It does not estimate how often real schedules are feasible. A family is one graph up to renaming, so count four views as repeated measurements. Keep the test and larger splits out of model selection.
