# E06 causal depth bias on bracket completion

A causal depth bias gave a small, seed-specific improvement on new layouts. At 6,400 updates, it solved 225/432 held-out pairs, compared with 216/432 for both distance and shuffled depth and 160/432 for ordinary positions. All nine extra successes over distance and shuffled depth came from seed 2. Direct lookup using the depth trace solved every pair.

All four arms sampled from the same 1,152-example training corpus. Evaluation covered 432 distinct prompts in 216 matched pairs. Every row with pooled seeds counts three predictions of each prompt by independently initialized models. The table entries give **correct next closers / examples · both correct / pairs · mean NLL**. NLL is measured in nats and rounded to three decimals.

## Results by depth

| Updates | Arm | Familiar depth 2 | New layouts depth 2 | New layouts depth 4 | All new layouts |
| ---: | --- | --- | --- | --- | --- |
| 400 | Ordinary | 223/432 · 55/216 · 1.039 | 188/432 · 23/216 · 1.279 | 196/432 · 34/216 · 1.143 | 384/864 · 57/432 · 1.211 |
| 400 | Distance | 370/432 · 156/216 · 0.476 | 270/432 · 81/216 · 1.891 | 273/432 · 91/216 · 1.670 | 543/864 · 172/432 · 1.780 |
| 400 | Depth | 288/432 · 95/216 · 0.607 | 263/432 · 73/216 · 1.243 | 284/432 · 87/216 · 1.145 | 547/864 · 160/432 · 1.194 |
| 400 | Shuffled depth | 217/432 · 51/216 · 1.014 | 185/432 · 26/216 · 1.270 | 212/432 · 48/216 · 1.075 | 397/864 · 74/432 · 1.173 |
| 6400 | Ordinary | 426/432 · 212/216 · 0.086 | 270/432 · 83/216 · 3.699 | 249/432 · 77/216 · 4.218 | 519/864 · 160/432 · 3.959 |
| 6400 | Distance | 432/432 · 216/216 · 0.000 | 297/432 · 108/216 · 5.568 | 279/432 · 108/216 · 6.334 | 576/864 · 216/432 · 5.951 |
| 6400 | Depth | 432/432 · 216/216 · 0.000 | 306/432 · 114/216 · 4.953 | 287/432 · 111/216 · 5.648 | 593/864 · 225/432 · 5.300 |
| 6400 | Shuffled depth | 432/432 · 216/216 · 0.000 | 297/432 · 108/216 · 5.582 | 279/432 · 108/216 · 6.096 | 576/864 · 216/432 · 5.839 |

## New layouts by seed

This pools the four new-layout cells, with equal representation of depths two and four and target distances three and five.

| Updates | Arm | Seed 1 | Seed 2 | Seed 3 |
| ---: | --- | --- | --- | --- |
| 400 | Ordinary | 181/288 · 51/144 · 1.357 | 107/288 · 6/144 · 1.092 | 96/288 · 0/144 · 1.184 |
| 400 | Distance | 192/288 · 72/144 · 2.343 | 206/288 · 76/144 · 1.930 | 145/288 · 24/144 · 1.068 |
| 400 | Depth | 216/288 · 88/144 · 1.409 | 155/288 · 32/144 · 1.402 | 176/288 · 40/144 · 0.771 |
| 400 | Shuffled depth | 204/288 · 74/144 · 1.245 | 97/288 · 0/144 · 1.103 | 96/288 · 0/144 · 1.169 |
| 6400 | Ordinary | 192/288 · 72/144 · 4.637 | 179/288 · 55/144 · 4.143 | 148/288 · 33/144 · 3.096 |
| 6400 | Distance | 192/288 · 72/144 · 6.021 | 192/288 · 72/144 · 5.638 | 192/288 · 72/144 · 6.193 |
| 6400 | Depth | 192/288 · 72/144 · 5.374 | 209/288 · 81/144 · 4.986 | 192/288 · 72/144 · 5.541 |
| 6400 | Shuffled depth | 192/288 · 72/144 · 5.789 | 192/288 · 72/144 · 7.492 | 192/288 · 72/144 · 4.236 |

## New layouts by target distance

Distance is measured from the delimiter to the target opener in tokens.

| Updates | Arm | New depth 2, d=3 | New depth 2, d=5 | New depth 4, d=3 | New depth 4, d=5 |
| ---: | --- | --- | --- | --- | --- |
| 400 | Ordinary | 92/216 · 8/108 · 1.323 | 96/216 · 15/108 · 1.236 | 113/216 · 25/108 · 0.991 | 83/216 · 9/108 · 1.295 |
| 400 | Distance | 174/216 · 72/108 · 0.907 | 96/216 · 9/108 · 2.874 | 192/216 · 84/108 · 0.205 | 81/216 · 7/108 · 3.135 |
| 400 | Depth | 135/216 · 40/108 · 0.830 | 128/216 · 33/108 · 1.656 | 168/216 · 60/108 · 0.367 | 116/216 · 27/108 · 1.923 |
| 400 | Shuffled depth | 90/216 · 12/108 · 1.262 | 95/216 · 14/108 · 1.279 | 118/216 · 33/108 · 0.872 | 94/216 · 15/108 · 1.278 |
| 6400 | Ordinary | 161/216 · 59/108 · 1.271 | 109/216 · 24/108 · 6.128 | 181/216 · 77/108 · 0.764 | 68/216 · 0/108 · 7.671 |
| 6400 | Distance | 216/216 · 108/108 · 0.000 | 81/216 · 0/108 · 11.135 | 216/216 · 108/108 · 0.000 | 63/216 · 0/108 · 12.669 |
| 6400 | Depth | 216/216 · 108/108 · 0.000 | 90/216 · 6/108 · 9.906 | 216/216 · 108/108 · 0.000 | 71/216 · 3/108 · 11.295 |
| 6400 | Shuffled depth | 216/216 · 108/108 · 0.000 | 81/216 · 0/108 · 11.165 | 216/216 · 108/108 · 0.000 | 63/216 · 0/108 · 12.192 |

## Heuristic controls

These baselines were scored once over the corpus. The fitted training rule selected distance five. Both oracle baselines receive enough information to identify the correct opener on every prompt.

| Baseline | New depth 2, d=3 | New depth 2, d=5 | New depth 4, d=3 | New depth 4, d=5 |
| --- | --- | --- | --- | --- |
| Uniform | 24/72 · 0/36 · 1.099 | 24/72 · 0/36 · 1.099 | 24/72 · 0/36 · 1.099 | 24/72 · 0/36 · 1.099 |
| First adjacent | 21/72 · 0/36 · 3.268 | 33/72 · 0/36 · 2.504 | 24/72 · 0/36 · 3.077 | 24/72 · 0/36 · 3.077 |
| Fitted distance | 18/72 · 0/36 · 3.459 | 72/72 · 36/36 · 0.020 | 24/72 · 0/36 · 1.099 | 72/72 · 36/36 · 0.020 |
| Oracle distance | 72/72 · 36/36 · 0.020 | 72/72 · 36/36 · 0.020 | 72/72 · 36/36 · 0.020 | 72/72 · 36/36 · 0.020 |
| Depth lookup | 72/72 · 36/36 · 0.020 | 72/72 · 36/36 · 0.020 | 72/72 · 36/36 · 0.020 | 72/72 · 36/36 · 0.020 |

## Interpretation

At distance three, depth, shuffled depth and distance solved all 216 held-out pairs across seeds and depths at 6,400 updates. At distance five, depth solved 6/108 pairs at depth two and 3/108 at depth four. Both matched attention-bias controls scored zero pairs in both cells. Ordinary positions solved 24/108 at depth two and zero at depth four. All three bias arms reached perfect familiar-layout accuracy at the same budget.

At 400 updates, depth had better distance-five pair counts than the distance control in both held-out depth groups, while the distance control led at distance three and pooled across distances. Held-out NLL worsened from 400 to 6,400 updates in all four arms. At 6,400, depth gave held-out NLL of 5.300 nats versus 5.951 for distance, 5.839 for shuffled depth and 3.959 for ordinary positions. Its distance-five NLL rose above nine nats at both depths. The longer run improved pooled pair accuracy while assigning substantially less probability to correct answers on average.

This pilot shows that the attention bias used little of the information available in the causal depth trace on the harder layouts. The result supports keeping parser-only resolution as a control in the next #6 experiment. For declaration binding, first build length-matched pairs with competing same-name declarations. Cross lexical distance and scope visibility so a distance rule cannot solve either group reliably. Use prefix-only scope relations that leave multiple declarations eligible for attention, measure their contribution over distance and shuffled controls, and report an explicit parser-resolved binding arm as a separate comparison. The bracket evidence leaves open whether a different structural representation aids learned binding.

## Reproduce

The [protocol](E06-brackets-protocol.md) was committed as `7678633` before the preflight or training. The run used Python 3.12.14 and four workers and finished in 5m05s. Run from the repository root.

```sh
python3 -m unittest discover -s tests -v
python3 structural_bracket_experiment.py --preflight-only
python3 structural_bracket_experiment.py --checkpoints 400 6400 --jobs 4
```

[Raw measurements](E06-brackets.json) contain all 144 model cells and 30 baseline cells, exact counts and NLL sums, training-stream hashes, and per-trajectory timings. All 38 tests passed. A separate comparison against the sequential reference forward pass matched losses, parameters and evaluation logits exactly after six ordinary-arm updates. A replay of the seed-one ordinary and depth arms matched all 12 cells at 400 updates exactly, including NLL sums.

## Scope and limitations

- Every arm keeps the learned absolute position table and 1,648 parameters. The only model intervention is a fixed attention bias at the delimiter. At 400 and 6,400 updates, each arm sees 6,400 and 102,400 input tokens and scores 400 and 6,400 targets, respectively. The optimizer and update budgets are inherited from E09. The prefix length and delimiter-only loss change the compute and supervision per update.
- The new-layout groups are disjoint from training by bracket layout. Familiar evaluation holds out bracket-type assignments. The deeper group also changes the layout, so differences between the two held-out depth groups combine depth and layout. All prompts use one length and one absolute delimiter position. The study covers two target distances, two test depths and three initialization seeds. Cyclic relabelings share layout and bracket-type assignments, so the counts describe this dataset and the three seeds.
- Each contrast pair preserves the entire depth trace. The trace still identifies the answer when combined with token identity and causal order. Direct lookup reports the attainable performance with that information. The per-distance oracle shows how far a method given the correct distance can go on this corpus.
- The fixed-distance comparator tests one recency slope. The shuffled-depth comparator preserves the depth bias values while changing their association with keys. Neither gives a matched sweep of recency scales. The deterministic heuristic NLLs rely on the fixed probabilities in the protocol.
