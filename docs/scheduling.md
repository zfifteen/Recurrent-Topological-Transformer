# Two-slot scheduling benchmark

[Home](../README.md) · [Generator](../scheduling.py) · [Reference manifest](../examples/scheduling-manifest.json) · [Pilot](routing-pilot.md)

Can every meeting be assigned to one of two slots so that each conflicting pair uses different slots? The model sees only the prompt. The label is 1 for feasible or 0 for impossible. Keep the family identifier out of model inputs.

## Reproduce the reference dataset

Use Python 3.12 from the project root. The generator uses only the standard library.

```sh
python scheduling.py --seed 17 --views 4 --output runs/scheduling
diff examples/scheduling-manifest.json runs/scheduling/manifest.json
python -m unittest discover -s tests -v
```

The command writes train, validation, test and larger JSONL files plus a JSON manifest. Reusing an output directory replaces those five files. Keep generated rows under the ignored runs directory. Reproduction uses Python 3.12.16. Use separate directories for other seeds and keep all splits from a single generation together.

## Read a prompt by hand

In the [fixture](../examples/scheduling-pair.jsonl), the first prompt is `09FIFAEBHEEDDIEAAGCIGI?`. The first two digits give the meeting count. Read the following letters in pairs until the question mark. FI means F and I conflict. Reversing the pair makes the same demand.

In this example, A, E, D, I, F and back to A form an odd cycle. Alternating slots around it forces A to conflict with itself. The second prompt is feasible. Put A, C, E and H in one slot and B, D, F, G and I in the other. Both graphs are connected and have the same degrees, ten conflicts, and zero triangles.

## How labels and splits are checked

1. Draw 12,000 candidates per size with a uniform choice of edge count from n minus one through n plus two. Sample distinct unordered edges. Drop isolates and triangles. Any triangle makes an instance impossible, so leaving them in would provide a shortcut.
2. Assign a canonical family identifier using [partition refinement](../scheduling.py). Within each cell, group vertices by how many neighbors they have in each ordered cell. Refine until stable. Break remaining ties recursively, keeping the smallest adjacency string over branches. Branches related by a swap of identical external neighborhoods are equivalent. Prefix the encoding with vertex count. This exact search targets small graphs and can be expensive on highly symmetric inputs.
3. Deduplicate before pairing. Within each size, match opposite labels on edge count, sorted degree sequence and sorted component sizes. Drop excess unmatched graphs. Split the resulting pairs within size and connectivity groups. Reserve one fifth rounded down for validation and another fifth for test. Keep every ten-vertex graph in the larger split.
4. Generate four views per retained family by permuting meeting names, endpoint orientation and constraint order. Shuffle rows. Reject duplicate prompts, family overlap, incorrect metadata, unexpected multiplicities and class imbalance. These checks apply within one generation. New seeds can reuse families across runs.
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

Always answering no and a training-majority lookup by byte length, edge count, sorted degrees and triangle count both scored 50% on each split. The lookup resolves ties and unseen keys to no. Exact matching guarantees that any deterministic rule using only those features will split each group evenly between correct and incorrect predictions. Other shortcuts may remain.

This benchmark deliberately concentrates on harder examples. It does not estimate how often real schedules are feasible. A family is one graph up to renaming, so count four views as repeated measurements. Keep the test and larger splits out of model selection.
