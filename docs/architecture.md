# Architecture and implementation

[Home](../README.md) · [Mathematics](topology.md) · [Lab guide](lab-guide.md)

## One forward pass

The input has N bytes and a hidden width d. A seeded NumPy generator initializes one 256 by d embedding table, one 64 by d positional table and six d by d matrices. All recurrent steps use the same parameters. Positions start at zero. The model uses double precision for transparent CPU experiments.

The initial state at position i is the corresponding byte embedding plus one quarter of its position embedding. This makes repeated bytes distinguishable. No tokenization model or external vocabulary is involved.

### 1. Score routes

Normalize each row independently using its mean and variance with epsilon 0.00001. For normalized states H, compute

$$S = (H W_Q)(H W_K)^T / \sqrt{d}.$$

Row i is the receiving query. Column j is a possible sender. Only j less than i can enter the binary support matrix M. Each row keeps its k highest-scoring earlier positions, or all available positions if there are fewer. Ties favor earlier positions. The special value k = 0 requests dense attention.

The default `score` policy ends here. Optional `swap` and `expand` rules inspect links among the selected keys using only completed earlier rows. They replace one key or add one when necessary to form a triangle. See the [selection algorithm and limits](triangle-routing.md). With expansion, use k plus one when bounding the number of keys. The [pretrained model plan](pretrained.md) applies these rules separately per query head.

### 2. Normalize selected scores

Apply row softmax over the selected keys plus the query itself. Subtract the largest permitted logit before exponentiation. This gives the attention matrix A. A self-link keeps the first row valid and supplies a local value at every position. Graph analysis excludes those self-links.

### 3. Combine two sources of information

Let V be the projected normalized states. The ordinary message is AV. Each query i also receives a vector from pairs of earlier positions a and b.

$$T_i = \sum_{a < b < i} M_{ia} M_{ib} M_{ba} A_{ia} A_{ib} (V_a \odot V_b).$$

The symbol $\odot$ means componentwise multiplication. A contribution requires two incoming edges and a link between the two senders. The third edge is a binary gate. Its attention weight does not multiply the message. We count each ordered triangle once.

For a concrete scalar example, take three positions with equal attention logits and full support. At position 2, each weight is one third. If the two earlier values are 3 and 6, the triangle contributes 2 before applying the gain. Removing the connection between positions 0 and 1 makes this contribution zero. The test suite checks this calculation directly.

### 4. Update and repeat

Combine the messages and apply the output projection and a residual update. Then normalize again and apply a small two-matrix feed-forward network.

$$Y=X+0.5(AV+gT)W_O$$

$$X_{next}=Y+0.5\tanh(\mathrm{norm}(Y)W_U)W_D$$

The gain g defaults to one. Setting it to zero skips the triangle operation. The next step normally selects its own routes from the updated states. The optional Python argument `freeze_routes=True` keeps the first support and recalculates its attention weights at every step. See the [routing pilot](routing-pilot.md). Reusing weights permits a controlled change in the number of steps without adding parameters.

### 5. Observe

Each trace entry describes the support used to produce that step's output. A change in gain cannot affect the first routing decision for a fixed input and seed. It can affect the first output and every later decision. This timing distinction is useful when investigating unexpected traces.

## Code map

| Function in [rtt.py](../rtt.py) | Responsibility |
| --- | --- |
| `Config` | Validate the experimental settings |
| `initial_parameters`, `initialize`, `normalize`, `attention_scores` | Share parameter draws across backends, build states, scale rows and score keys |
| `POLICIES` | Enumerate score, swap and expand |
| `dependency_set` | Trace selected message paths backwards through the passes |
| `prefix_topology` | Run exact topology separately on each prefix |
| `run` | Initialize once, repeat the block and return states and trace |
| `select_support`, `attention_weights`, `route` | Select earlier keys, normalize the scores and expose both results |
| `triangle_messages` | Compute the additional feature interaction |
| `topology` | Count vertices, edges, triangles and two Betti numbers |
| `rank_mod2` | Reduce binary boundary columns |
| `main` | Parse flags and serialize the trace |

## Cost and boundaries

The prototype forms dense scores and uses dense matrix multiplication even when the support is sparse. Attention requires order N squared times d arithmetic. Sorting all eligible scores costs up to order N squared log N. Score and swap examine at most k choose two pairs per position in sparse mode. Expansion permits (k + 1) choose two, or six instead of three at k = 3. In dense mode the number of triples grows cubically. Exact boundary reduction adds separate time and memory costs.

Consecutive identical supports reuse the topology summary. Selection and normalization still run each time. Use `diagnostics="edges"` to omit homology. With `capture=True`, each trace entry also holds a copy of the boolean mask and final-query norms before gain and output projection. This computes the diagnostic triangle even at gain zero. It leaves states unchanged and adds overhead. The default JSON traces stay unchanged. Pass the captured trace to `evaluation.access(text, trace)`. Captured records also include the diagonal attention weights. `match_self_mass` preserves their exact values on replay while allocating the remaining weight to donor-selected keys in proportion to the recipient softmax. This extra intervention needs an adaptive reference run on the recipient. See the [control audit](control-audit.md).

`prefix_topology` makes N independent calls on progressively larger squares. Dense triangle enumeration alone visits order N to the fourth triples across prefixes, before boundary reduction. This reference check stays outside the block. Appending positions leaves all earlier results unchanged.

The 64-byte cap keeps this reference implementation small. A production experiment should benchmark selection, message passing and homology separately. Reporting only selected edges as a measure of compute would be misleading.

## Training the shared block

The [PyTorch decoder](../rtt_train/__init__.py) implements score routing. It builds a mask from detached scores and normalizes the original scores over the selected keys and self. This keeps gradients through selected scores and values. Excluded scores get zero direct gradient. The shared matrices still change, so a previously excluded key can win on a later pass. A score-dependent multiplier on selected messages would change the reference forward operation. Any surrogate gradient needs a separate comparison. For a larger training run also measure how frequently each key receives no gradient.

Valid lengths count UTF-8 bytes, including any zero byte. Right padding has no selected edges. Its temporary diagonal makes softmax finite, then its weights are zeroed. The last real state predicts one of 256 bytes. The [training experiment](tiny-training.md) uses Adam and cross entropy. The triangle contraction builds weighted values for every query and sender, then uses the strictly causal support to sum linked pairs once. Its dense arithmetic is cubic in length at fixed width.

The model lives in the `rtt_train` namespace (#2). Importing `Decoder` needs PyTorch and no project scripts. The research command runs from the checkout and supplies the reference config and arrays. Release packaging and clean installation remain part of Track C.

A topology-aware controller could use prefix statistics to request another recurrent step. It must see only available keys, compare against a confidence-only controller and include the cost of computing its inputs. The current program always takes a fixed number of steps.
