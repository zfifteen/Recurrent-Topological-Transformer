# Reference traces

[Home](../README.md) · [Flag definitions](../docs/lab-guide.md)

These traces use the same default 28-byte input, width 24, seed 17 and four passes. Run from the project root.

| Command | Edges per step | Triangles by step | First Betti number by step |
| --- | ---: | --- | --- |
| [python rtt.py](sparse.json) | 78 | 35, 33, 44, 54 | 19, 22, 12, 7 |
| [python rtt.py --gain 0](pairwise.json) | 78 | 35, 33, 37, 49 | 19, 22, 19, 8 |
| [python rtt.py --k 0](dense.json) | 378 | 3276 at every step | 0 at every step |

The two sparse runs have the same triangle and loop counts on step two. Check their changed edge counts. One records 58 and the other 56. Since the first support is identical, the second supports must differ. Equal summary statistics can hide different routes.

The dense case also illustrates a measurement limit. Every permitted link stays available, so the graph remains constant even as the states evolve. All three runs have random weights. Nothing here scores the quality of an answer.
