# E01 — Bracket calibration and depth extrapolation

Run on Python 3.13.5 using the unchanged dense baseline from main (commit b32903fcdae8ecb32e20badad6a9c616b052a84d; baseline blob 2eda1e3a523086d8c2d86cf62c1e56269559790a). No external dependencies.

```sh
python3 -m unittest discover -s tests -p test_bracket_calibration.py -v
python3 bracket_calibration.py
```

All four new tests passed locally. Full measurements are in [E01-brackets.json](E01-brackets.json).

## Design

1,648 parameters, width 8, two 4D heads, one transformer block, learned absolute positions, context 16, Adam learning rate 0.01. Train on one bracket example per step, with replacement. All three depth-one examples and fixed disjoint subsets of depth two and three form 27 training, 5 calibration, and 7 held-out examples; all 81 depth-four sequences are excluded from training and calibration. Data seed 17; initialization seeds 1–3; sampling seeds 2–4.

Select one common budget among 100, 200 and 400 steps by pooled calibration exact matches, then mean answer-only NLL, then smaller budget. Evaluate held-out and depth-four sequences only at the selected checkpoint. Full-sequence loss trains the model; answer-only NLL (including EOS, excluding prompt) and exact greedy EOS-terminated completion evaluate it.

## Calibration

| Steps | Exact (pooled) | Mean answer NLL |
|---:|---:|---:|
| 100 | 1/15 | 1.0856 |
| 200 | 0/15 | 0.9701 |
| 400 | 2/15 | 0.8123 |

Selected: **400 steps**. Training tokens per seed: 3,614; 3,660; 3,610 respectively.

## Held-out results

| Seed | Depth 2–3 exact | Answer NLL | Depth 4 exact | Answer NLL |
|---:|---:|---:|---:|---:|
| 1 | 2/7 | 0.6401 | 0/81 | 3.8955 |
| 2 | 1/7 | 0.8498 | 0/81 | 4.1502 |
| 3 | 6/7 | 0.2342 | 0/81 | 3.3030 |

Pooled: 9/21 (42.9%) familiar-depth held-out completions; 0/243 depth-four completions. Seed results share examples and are not independent test samples.

## Interpretation

There is nonzero held-out accuracy within familiar depths, but no demonstrated depth extrapolation. This is a deliberately small calibration pilot, not evidence that the model learned a general stack algorithm. The absolute positional embeddings at position 10 and beyond receive no training exposure (maximum training input position 9); depth four requires positions through 11. The depth test also shifts the delimiter and changes the expected answer length. These are confounds, not evidence that absolute position alone causes failure. The small calibration set and large seed variance limit conclusions; no budget is claimed optimal. Training distribution differs from the original mixed-task smoke run, so no direct improvement claim is made.

Next: E02 compare absolute, rotary and no explicit positional encoding on matched seeds and training streams, report parameter differences, and control separately for unused position embeddings (e.g. train with random prefix shifts). Lock comparison design before further evaluation, and use fresh held-out structural conditions for stronger claims. No frontier-scale inference.
