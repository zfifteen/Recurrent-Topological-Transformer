# Research log

## 2026-12-27

### A public model is the goal of Track C

We added [a Hugging Face release](docs/hugging-face.md) to the roadmap. The goal is for someone outside the project to download a trained RTT model, generate text and verify which parts of RTT ran. We will compare the downloaded model with both the trained candidate and its original base. The next dependency is a trained checkpoint from Track B.

### Three strong keys can leave the triangle message empty

We reproduced the [triangle audit](docs/triangle-routing.md). Across five seeds, the final position had no linked pair on the first pass in 807 of 5,080 training observations. We added two optional rules. Swapping a key closed a triangle without adding links. Expanding allowed one extra link.

With triangle messages enabled, the swap rule gained 12 correct validation predictions across four seeds and lost 12 on the fifth. Both score and swap finished at 791 of 1,520. The block still uses random weights. We left score routing as the default. Energy was unmeasured.

We also adopted [two research tracks](docs/roadmap.md). Alongside the trainable CPU reference, we will test Claude's pretrained retrofit proposal on SmolLM2 and then Qwen. The new scheduler passes synthetic checks. Comparing real one-pass logits on Apple silicon is still ahead.

### The first scheduling benchmark

We built [a two-slot scheduling task](docs/scheduling.md) and checked the labels two ways. Both solvers agreed on 1,100 small graphs and every generated prompt. The first draft had more disconnected graphs in one class. We matched component sizes too. The final dataset has 968 distinct graph families, each confined to one split. Four ways of writing each problem give 3,872 prompts.

In [the first routing pilot](docs/routing-pilot.md), we trained only a linear classifier. With triangle messages enabled, changing routes reached 52.04% on validation against 50.33% for keeping the first routes. The advantage reversed on one of five seeds. Both uncertainty intervals included zero. We could not measure energy. Next we will train the block itself, starting with a check that the trainable implementation reproduces the NumPy states.

### Founding hypothesis and reference model

We documented how Dionisio Alberto Lopez III (zfifteen) arrived at the reconfiguration hypothesis months before the topology discussion. His starting point was the brain's ability to do so much within a small physical and energy budget. We added a way to test whether choosing different routes for each problem saves enough energy to justify the extra work.

We started with a question about how attention changes over repeated passes. The first thing we learned was that a dense causal mask gives us no variation in loop counts. Selecting only one earlier position also leaves no loops.

With two earlier positions, counting triangles already tells us the loop count. That made three earlier positions a more interesting place to start. We found two seven-position examples with matching row counts, column counts and triangle totals. One has two independent loops and the other has one.

We added a small recurrent block, a switch for the triangle interaction and a read-only trace. The first runs show that the graph can reorganize even with random weights. The next useful question is whether a trained model benefits from that reorganization.
