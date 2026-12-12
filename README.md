# microgpt-lab

**Experimental research playground. Not a production model, inference engine, or claim of improved model quality.**

Inspired by [Andrej Karpathy's microGPT](https://karpathy.github.io/2026/02/12/microgpt/), this project investigates transformer mechanisms through small, readable, reproducible experiments. The initial code is independently written; the upstream implementation is a reference, not vendored here.

## Questions

- How much attention capacity is required for structural reasoning, independent of factual knowledge?
- What happens when query heads share key/value heads?
- How do absolute positions, rotary positions, and structural relationships affect generalization?
- Can jointly trained experts learn distinct, reusable computations instead of duplicating each other?
- Can task-specific expert subsets retain reasoning and coding-like skills after pruning?

These are hypotheses, not established conclusions. Toy results cannot establish frontier-scale behavior.

## First experiment: position and head sharing

The dependency-free Python probe implements scaled dot-product attention, rotary positional encoding, and grouped-query head assignment. It compares a common shift in query/key positions with a change in relative separation, and reports the logical KV-cache payload. It uses fixed synthetic vectors, not learned weights; it is an arithmetic witness, not a language-model benchmark.

```sh
python3 attention_probe.py
python3 -m unittest discover -s tests -v
```

## Trainable baseline (E01)

`baseline.py` implements a one-block character transformer with scalar autodiff, learned absolute positions, causal attention, a ReLU MLP, and Adam. Three fixed-seed smoke runs reduce held-out loss but have zero exact held-out completions. See [the results and limitations](results/E01.md).

```sh
python3 baseline.py --seed 1 --steps 100
```

## Planned experiments

See [EXPERIMENTS.md](EXPERIMENTS.md) for controlled experiments and evaluation criteria. No model-quality or frontier-scale claims have been established.

## Principles

Keep the reference implementation small and inspectable. Separate experimental variables. Record seeds, data splits, parameter counts, compute budgets and evaluation metrics. Preserve failed hypotheses and report negative results. Prefer executable correctness tests over architectural claims. Introduce dependencies only when required to run an experiment at meaningful scale.

## Status

Early experimental scaffold. Licensing is to be decided before distributing code for reuse; public visibility alone does not grant an open-source license.
