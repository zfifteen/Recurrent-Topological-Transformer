# Track B. Retrofit a pretrained model on Apple silicon

[Roadmap](roadmap.md) · [Layer scheduler](../retrofit.py) · [Routing controls](triangle-routing.md) · [Experimental protocol](experiments.md)

## Scope and status

Claude proposed starting with an existing checkpoint, looping the middle layers, and introducing sparse routing and triangle messages in stages. This track asks whether those changes help a model that has already learned language. Track A keeps the small CPU reference so we can isolate individual changes.

The repository includes an executable layer scheduler and tests with synthetic layers. The pretrained model loader, MLX attention implementation, LoRA training and Mac power measurements remain open. No results from this repository establish that a pretrained retrofit preserves logits, reduces energy or improves reasoning.

## Handoff to Track C

Keep the base revision, tokenizer, training configuration, reference outputs and all trained RTT parameters together for each candidate. [Track C](hugging-face.md) uses these records to verify that a downloaded model behaves like the trained model.

## Start with an intact model

Target an Apple M1 Max with 32 GB of unified memory. Use MLX and MLX-LM for the initial backend. Keep the NumPy setup independent of Apple-only packages. Begin with the smaller checkpoint, then repeat with Qwen. These splits are proposed starting points. Indices start at zero and the stop index is excluded.

| Checkpoint and configuration | Layers | Query / KV heads | Run once before | Repeat | Run once after |
| --- | ---: | ---: | --- | --- | --- |
| [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/main/config.json) | 30 | 9 / 3 | [0, 8) | [8, 22) | [22, 30) |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json) | 24 | 14 / 2 | [0, 6) | [6, 18) | [18, 24) |

The adapter budget in another experiment is a reference point. Compute and log the actual trainable parameter count from each configuration. Freeze the base weights. Start with rank-16 LoRA on query and value projections in the repeated block. Keep a separate re-entry bridge for later passes. Check that only intended parameters receive updates.

### Check the layer order locally

Run this from the project root with Python. It shows the sequence of original indices and needs no model download.

```python
from retrofit import PLANS

plan = PLANS["HuggingFaceTB/SmolLM2-135M"]
layers = list(range(plan.depth))
order = plan.forward(layers, [], loops=2,
                     apply=lambda layer, state, i, step: state + [layer],
                     bridge=lambda prelude, state, step: state)
assert order == layers[:22] + layers[8:]
```

For the real integration, supply an apply function that calls the original layer with its position information and causal mask. Keep embeddings, output normalization and the vocabulary projection outside this loop. Use the original layer objects on every pass. The identity bridge above only demonstrates ordering. Train a bridge that can combine the fixed prelude state with the preceding pass on re-entry. The first pass always bypasses the bridge.

## Acceptance tests in order

1. **Record the base.** Pin the model and tokenizer revisions, MLX versions, dtype, prompt format and seed. Record the unmodified checkpoint's logits in evaluation mode without a KV cache. Use short, long, repeated, padded and mixed-length prompts. Keep an unrelated language task to check retention.
2. **Require one-pass equivalence before training.** Run all original layers exactly once with dense attention, triangle gain zero, no adapter contribution, and no re-entry. Compare every valid position's logits with the original on identical inputs. Prefer the original attention path in this mode. Check hidden states to find the first divergence. Log maximum absolute and relative errors and a dtype-specific tolerance set before comparing. Do not proceed on unexplained drift. After training, rerun with all additions disabled to check base recovery.
3. **Install recurrence alone.** Test 1, 2, 4 and 8 passes with the same block. Start training at one pass and increase depth gradually. Verify nonzero gradients on the bridge at two passes. Track state norms and the effect of additional passes. Start uncached. A future decoding cache must distinguish layer, recurrent pass and token position.
4. **Introduce the triangle branch.** Start with scalar gain zero. If it is trainable, evaluate the triangle term even at zero and multiply by the gain in the differentiable graph. Check that the gain receives a gradient on a fixture with a nonzero triangle contribution. Copying the NumPy shortcut that skips the entire branch at zero would prevent learning the gain. If the gain is scheduled externally, declare the schedule and test it separately.
5. **Reduce connectivity in stages.** Try dense, 64, 16, 8 and 3 previous keys, fine-tuning between effective reductions. Skip any stage equivalent to dense for the current sequence lengths. Count actual edges, valid queries and triangle opportunities at each step. The reference training prompts are only 17 to 25 bytes. Measure lengths again after tokenization. On longer contexts, avoid materializing a dense tensor of all triples.
6. **Compare on identical inputs.** From the same checkpoint, compare the original, dense recurrent, frozen routes, score-based reselection, fixed-budget triangle swaps and variable-budget expansion. Run each sparse treatment with and without triangle messages. Fit a learned key budget only after comparing the fixed rules. Compare at equal average cost, including routing overhead. Include the same training examples and record differences in parameters and optimizer updates.

## Port the graph carefully

Each vertex now corresponds to a tokenizer position. Compute a separate support for each example, layer, pass and query head. Shared key and value heads can serve several query heads. Taking a union across query heads can manufacture a triangle that no individual head uses. Exclude padding, keep the original position encoding, and preserve the original attention scale and self-link convention.

Collect a sample of selected key indices and scores for offline analysis. Convert one valid prefix at a time into the strictly lower triangular support expected by [the reference](../rtt.py). The reference computes topology during a run and returns counts. Saving the actual masks for offline replay is a new integration task. Do not feed whole-sequence diagnostics back into earlier positions.

## Memory, power and decision rule

Start with a microbatch of one. Record peak unified memory and synchronize device work when timing. Profile score selection, indexed gathers, triangle products and the rest of the block separately. If activation memory is limiting, compare full backpropagation with checkpointing or gradients through only the last few passes. Record truncation depth since it changes training. Keep the full reference as a control.

Use macOS power telemetry when available. State which components it covers. Measure repeated warmed batches, include failed attempts and report total joules divided by correct answers. If no calibrated reading is available, report energy as unmeasured. Match latency, memory and accuracy as described in the [energy protocol](experiments.md#energy-and-configurational-efficiency).

Use the fixed [scheduling splits](scheduling.md). Check that tokenization preserves each prompt and excludes the family identifier and answer. Keep the final test splits sealed until the comparison is fixed. The existing training split is small. Generalization and language retention must be measured before scaling up.

## Prior work and limits

- [McLeish et al., 2025](https://arxiv.org/abs/2511.07384) report improvements on math tasks at matched training compute. Their TinyLlama example keeps 16 of 22 layers. Removing six layers prevents an exact one-pass replay of that original stack. See their [conversion code](https://github.com/mcleish7/retrofitting-recurrence) and [checkpoint collection](https://huggingface.co/collections/tomg-group-umd/retrofitting-recurrence).
- [Shapiro, 2026 preprint](https://arxiv.org/abs/2608.11233) describes an identity-preserving first pass on Qwen2.5-0.5B-Instruct, including an adapter experiment with roughly six million trainable parameters. Its supervision, tasks and hardware differ from RTT.
- [Geiping et al., 2025](https://arxiv.org/abs/2502.05171) motivate variable recurrent depth and truncated gradients. [MLX-LM's LoRA guide](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md) describes adapter training. A custom recurrent block and triangle operation still require implementation and validation.
