# Experiment roadmap

E00 is an arithmetic probe; E01 has a [trainable baseline and smoke results](results/E01.md). E02 is complete: [position comparison](results/E02.md), [next-closer diagnostic](results/E02-next-closer.md), and [relative-layout diagnostic](results/E02-relative-layout.md). E08 has a [versioned synthetic program corpus](docs/E08-program-dataset.md). Remaining research directions are tracked in GitHub issues.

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

## Research milestones

These groups are ordered by research question, not experiment number or due date. A reproducible negative result can complete a milestone. Milestones can overlap. The issue tracker remains authoritative for individual issue status.

| Milestone | Issues | Completion criterion |
|---|---|---|
| M0 — Experimental foundations | [#1](https://github.com/jmontrose/microgpt-lab/issues/1), [#2](https://github.com/jmontrose/microgpt-lab/issues/2) | Trainable reference and controlled position/layout diagnostics. Complete. |
| M1 — A richer synthetic world | [#13](https://github.com/jmontrose/microgpt-lab/issues/13), [#14](https://github.com/jmontrose/microgpt-lab/issues/14), [#15](https://github.com/jmontrose/microgpt-lab/issues/15), [#19](https://github.com/jmontrose/microgpt-lab/issues/19) (P1) | Reproducible language and interpreter, training-budget curves, configurable reference and portable checkpoints, and a benchmark resistant to fixed-answer and arithmetic shortcuts. |
| M2 — Learning program semantics | [#6](https://github.com/jmontrose/microgpt-lab/issues/6), [#16](https://github.com/jmontrose/microgpt-lab/issues/16) | Controlled structural-position comparison and capability/size/budget map on synthetic programs. |
| M3 — Computational efficiency | [#3](https://github.com/jmontrose/microgpt-lab/issues/3), [#8](https://github.com/jmontrose/microgpt-lab/issues/8) | Quantify GQA and repeated dense depth tradeoffs in quality, weights, cache and compute. |
| M4 — Modular intelligence | [#4](https://github.com/jmontrose/microgpt-lab/issues/4), [#5](https://github.com/jmontrose/microgpt-lab/issues/5), [#17](https://github.com/jmontrose/microgpt-lab/issues/17) | Test expert specialization, task-specific pruning and repeated depth with shared routed experts. |

### Execution order

- #13 is complete. #14, #15 and #19 (high priority) can proceed independently. The initial #6 bracket pilot can also start now, without waiting for the synthetic language; its program-semantics extension should use the #16 baseline.
- The #16 v1 pilot can start once its existing prerequisites are ready; use the extended corpus from #19 for stronger semantic generalization claims. Start #8's dense pilot when configurable depth is available (#15), using #14's budget guidance; use #16 for substantive capability comparisons.
- Run #3 against a meaningful baseline. A small arithmetic/correctness pilot can run earlier, but do not draw capacity conclusions from an undertrained model.
- Run #4 after the mixed-task baseline and attention controls; #5 follows #4. #17 follows #8, #4 and #16, and can proceed independently of #5 once those prerequisites are met.
- Keep the scalar reference inspectable. Do not equate larger training budgets, fewer stored parameters and cheaper computation. Record the protocol before measurement and preserve negative results.

No due dates. The project is a research lab, not a production delivery roadmap.
