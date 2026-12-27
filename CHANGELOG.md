# Research log

## 2026-12-27

We documented how Dionisio Alberto Lopez III (zfifteen) arrived at the reconfiguration hypothesis months before the topology discussion. His starting point was the brain's ability to do so much within a small physical and energy budget. We added a way to test whether choosing different routes for each problem saves enough energy to justify the extra work.

We started with a question about how attention changes over repeated passes. The first thing we learned was that a dense causal mask gives us no variation in loop counts. Selecting only one earlier position also leaves no loops.

With two earlier positions, counting triangles already tells us the loop count. That made three earlier positions a more interesting place to start. We found two seven-position examples with matching row counts, column counts and triangle totals. One has two independent loops and the other has one.

We added a small recurrent block, a switch for the triangle interaction and a read-only trace. The first runs show that the graph can reorganize even with random weights. The next useful question is whether a trained model benefits from that reorganization.
