# Experiment roadmap

E00 is an arithmetic probe; E01 has a [trainable baseline and smoke results](results/E01.md). E02–E06 are proposed, not implemented.

| ID | Question | Design | Evidence |
|---|---|---|---|
| E00 | Can we reproduce elementary attention arithmetic? | Fixed vectors; dense and grouped head mapping; RoPE common-shift comparison | Exact shape and numerical tolerance tests; cache element counts |
| E01 | Can a tiny dense model learn controlled languages? | Establish a microGPT-style training baseline on seeded synthetic names, arithmetic and bracket sequences | Held-out next-token loss, exact sequence accuracy, parameter count and reproducible runs |
| E02 | How do positions affect generalization? | Compare learned absolute embeddings, RoPE, and no explicit positional encoding; shift test sequences and vary lengths | Accuracy on matched and shifted contexts, length extrapolation, unchanged task content where possible |
| E03 | What does KV sharing cost? | Compare MHA, GQA and MQA at fixed query width, depth and training tokens; also report parameter-matched controls | Task quality, cache elements, arithmetic and measured runtime |
| E04 | Are experts functionally distinct? | Replace dense FFN with jointly trained top-k MoE; compare balancing-only, shared expert and diversity-regularized variants | Utilization, routing by task, output similarity on common inputs, ablation and expert substitution |
| E05 | Can specialization survive pruning? | Prune experts using held-out calibration, compare random pruning and domain-targeted pruning; control active expert count | Per-task degradation, retained capacity, generalization, and cross-domain transfer |
| E06 | Does structural position help code-like tasks? | Compare sequential positions with explicitly supplied tree or scope relations on synthetic code; hold data access constant or disclose extra structural information | Declaration binding, nested scope, bracket matching and out-of-distribution depth |

## Evaluation protocol

- Generate synthetic tasks with deterministic seeds and disjoint train, calibration and evaluation examples; split by structure as well as examples.
- Include multiple seeds and uncertainty estimates for trained models. Report training tokens, active and total parameters, and compute rather than silently equating unequal models.
- Report negative results and compare with simple non-neural baselines where useful.
- For MoE, balanced routing is not proof of distinct computation. Evaluate functional similarity on identical inputs and measure task-specific damage from removal. Do not equate unused experts on one prompt with globally unnecessary weights.
- For structural inputs, distinguish an architectural improvement from the advantage of extra information supplied by a parser.
- Commit experiment configuration and results together; avoid committing large checkpoints.

## Initial milestone

E01 now has a readable training loop, gradient checks and fixed-seed regression tests. Establish useful completion performance on calibration before comparing architecture variants in E02 and E03; introduce MoE afterward.
