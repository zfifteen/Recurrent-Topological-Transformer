# Seven positions with identical degrees and different loop counts

[Home](../README.md) · [Derivation](topology.md) · [Run the example](../matched.py)

Take seven positions numbered 0 through 6. Each row lists the earlier positions that the query reads. The two networks differ in only the final two rows.

| Query | Keys in A | Keys in B |
| ---: | --- | --- |
| 0 | None | None |
| 1 | 0 | 0 |
| 2 | 0, 1 | 0, 1 |
| 3 | 0, 1, 2 | 0, 1, 2 |
| 4 | 0, 1, 2 | 0, 1, 2 |
| 5 | 0, 1, 2 | 0, 3, 4 |
| 6 | 3, 4, 5 | 1, 2, 5 |

Run `python matched.py` from the repository root. Each line is a JSON object. Both networks have the same row counts (0, 1, 2, 3, 3, 3, 3) and the same column counts (5, 4, 3, 1, 1, 1, 0). They also have the same total edge length since that sum depends only on the row and column counts.

## Work it out by hand

The common first five positions make two tetrahedra sharing a filled triangle. There are seven triangles and no unfilled loops. Consider the two additional positions.

**Network A.** Position 5 attaches to the filled triangle on 0, 1 and 2. It adds three triangles without creating a loop. Position 6 then attaches to three mutually disconnected neighbors, 3, 4 and 5. Its first edge joins it to the network. Its other two edges create independent cycles. Neither is filled. The final counts are ten triangles and two loops.

**Network B.** Position 5 attaches to the path 3, 0, 4. Its two new triangles fill both potential cycles. Position 6 attaches to 1, 2 and 5. Only 1 and 2 are linked within that set. One new triangle fills one cycle, leaving one loop. The final counts are ten triangles and one loop.

## Cross-check by rank

| Quantity | A | B |
| --- | ---: | ---: |
| Edge boundary rank | 6 | 6 |
| Graph cycle dimension | 9 | 9 |
| Triangle boundary rank | 7 | 8 |
| First Betti number | 2 | 1 |

This is a counterexample to the claim that per-position degrees and total triangle count determine the first Betti number. It makes no claim of mathematical priority.

## What it does and does not control

The masks are valid top-three patterns. They were chosen to show the counting result. They are not outputs from a trained model. They differ in neighbor identity, the distribution of edge lengths, local triangle counts and tetrahedron count. Swapping these masks inside a model would change the evidence available to the last two positions. A performance difference alone could not establish that loops caused it.

For a stronger test, compare many matched swaps that alter loop counts with many equally large swaps that preserve them. Record how often the relevant evidence remains reachable. See the [evaluation protocol](experiments.md).
