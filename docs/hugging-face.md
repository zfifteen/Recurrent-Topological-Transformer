# Track C. Publish an RTT model on Hugging Face

[Roadmap](roadmap.md) · [Pretrained retrofit](pretrained.md) · [Evaluation protocol](experiments.md)

**Goal.** Publish a modified language model on the Hugging Face Hub that another researcher can download, run with RTT enabled and independently evaluate.

**Status.** Planned. The repository currently has a research prototype and a layer scheduler. No trained RTT release is available yet. The first candidate will come from Track B. SmolLM2-135M is the initial development target. The final checkpoint, Hub name and release license remain open.

## What makes it an RTT release?

A user should be able to tell whether the model actually executed the recurrent block, selected earlier keys and computed triangle messages. A text completion alone cannot establish that. A model can produce plausible text after a loader silently falls back to the base architecture.

Ship two documented modes for the same checkpoint. The default runs the trained RTT configuration. The control runs the original stack once with dense attention, the bridge bypassed, triangle gain zero and adapter updates disabled. Preserve a way to recover the pinned base if the export merges weights.

## Prepare a release candidate

- [ ] Pin the Track B base model and tokenizer revisions, RTT source commit, environment, training settings and evaluation manifest. Verify redistribution terms for the exact weights, tokenizer, code and training inputs. Record notices and attribution separately from this project's code license.
- [ ] Prefer a complete, directly loadable checkpoint when redistribution permits. If the release requires separate base weights, supply the exact base revision, all trained additions and a tested command to reconstruct the modified model. Label that distribution clearly.
- [ ] Include the runtime that implements RTT. Save the loop boundaries, default passes, bridge, routing policy, key budget, triangle gain and per-head conventions. Verify that the loader restores all trained tensors, including any outside LoRA. Fail clearly if required RTT code or weights are missing.
- [ ] Supply a versioned dependency list, a short inference example and a reproducible verification command. Identify the supported backend and any custom code that the user must review. Keep credentials, local paths and private inputs out of the package.

## Verify after export

Use fresh processes and an empty model cache. First run these checks on the local candidate. After publication, repeat them against the exact Hub revision.

| Check | Evidence to save |
| --- | --- |
| Base recovery | Compare valid-position logits with the pinned base in control mode using the [Track B tests](pretrained.md#acceptance-tests-in-order). |
| RTT round trip | Compare the reloaded model with the pre-export RTT model on fixed token IDs, using a declared numerical tolerance. Check configuration and weight loading too. |
| Active computation | On a fixture chosen before export, record actual middle-block pass counts, selected keys and at least one nonzero triangle contribution. Check that zeroing the gain removes that contribution. |
| Usability | Follow only the model card to generate text and run the verification command outside the development checkout. Record hardware, versions and peak memory. |
| Evaluation | Compare with the original checkpoint on the same held-out tasks. Report uncertainty, regressions, language retention, latency and energy per correct answer when measured. |

The earlier [routing comparison](triangle-routing.md) is a prototype result. Evaluate the exported checkpoint separately. An inconclusive comparison can still justify a research release. Make any performance claim specific to the measured tasks and budgets.

## Publish and verify

Write the Hub model card with the base lineage, architecture changes, intended uses, limitations, training data, evaluation table, license, exact loading instructions and a link to the matching GitHub revision. Explain how to switch between RTT and control mode. Mark missing measurements explicitly.

At release time, publish the verified candidate to the chosen Hub repository. Record its immutable revision, link it from the GitHub README and research log, and include the clean-download verification results. A GitHub commit alone does not complete this milestone.

## Packaging references

- [Hugging Face model cards](https://huggingface.co/docs/hub/en/model-cards)
- [Custom Transformers models](https://huggingface.co/docs/transformers/en/custom_models) if a Transformers implementation is shipped
- [PEFT checkpoint format](https://huggingface.co/docs/peft/en/developer_guides/checkpoint) if a PEFT-compatible adapter is shipped
