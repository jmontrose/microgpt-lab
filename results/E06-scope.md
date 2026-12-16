# E06 declaration binding with a causal scope bias

A causal scope bias helped on a new brace layout at the training depth and gave almost no transfer at the new depth. At 6,400 updates it solved 95/360 pairs with the new boundary at depth two, compared with zero for all three model controls. At depth three it solved 2/720 pairs across both layouts, with zero for the controls. The E08 interpreter solved every pair.

Every model was trained on the same 2,400-pair corpus. The test set contains 480 distinct matched pairs across eight cells. Pooled model rows count predictions by three independently initialized models on those same prompts. Unless labeled otherwise, each cell gives **correct digits / examples · both correct / pairs · mean NLL**. NLL is in nats. Distance refers to the nearest textual declaration, including when it lies in a closed scope.

## Pair success, accuracy and NLL by evaluation group

Familiar and new boundary cells have query depth two. New depth and both new cells have query depth three.

| Updates | Arm | Familiar | New boundary | New depth | Both new | All novel |
| ---: | --- | --- | --- | --- | --- | --- |
| 400 | Ordinary | 72/720 · 0/360 · 2.357 | 72/720 · 0/360 · 2.357 | 72/720 · 0/360 · 2.357 | 72/720 · 0/360 · 2.357 | 216/2160 · 0/1080 · 2.357 |
| 400 | Distance | 72/720 · 0/360 · 2.353 | 72/720 · 0/360 · 2.353 | 72/720 · 0/360 · 2.353 | 72/720 · 0/360 · 2.353 | 216/2160 · 0/1080 · 2.353 |
| 400 | Scope | 72/720 · 0/360 · 2.357 | 72/720 · 0/360 · 2.356 | 72/720 · 0/360 · 2.357 | 72/720 · 0/360 · 2.357 | 216/2160 · 0/1080 · 2.357 |
| 400 | Shuffled scope | 72/720 · 0/360 · 2.358 | 72/720 · 0/360 · 2.358 | 72/720 · 0/360 · 2.358 | 72/720 · 0/360 · 2.358 | 216/2160 · 0/1080 · 2.358 |
| 6400 | Ordinary | 186/720 · 0/360 · 2.118 | 169/720 · 0/360 · 2.156 | 70/720 · 0/360 · 2.575 | 76/720 · 0/360 · 2.470 | 315/2160 · 0/1080 · 2.401 |
| 6400 | Distance | 112/720 · 0/360 · 2.309 | 110/720 · 0/360 · 2.317 | 79/720 · 0/360 · 2.418 | 83/720 · 0/360 · 2.397 | 272/2160 · 0/1080 · 2.377 |
| 6400 | Scope | 382/720 · 91/360 · 1.378 | 377/720 · 95/360 · 1.425 | 81/720 · 2/360 · 4.106 | 75/720 · 0/360 · 4.228 | 533/2160 · 97/1080 · 3.253 |
| 6400 | Shuffled scope | 128/720 · 1/360 · 2.255 | 125/720 · 0/360 · 2.261 | 71/720 · 0/360 · 2.346 | 73/720 · 0/360 · 2.347 | 269/2160 · 0/1080 · 2.318 |

## Novel-layout and novel-depth results by seed

This pools the six novel cells for each seed.

| Updates | Arm | Seed 1 | Seed 2 | Seed 3 |
| ---: | --- | --- | --- | --- |
| 400 | Ordinary | 72/720 · 0/360 · 2.342 | 72/720 · 0/360 · 2.380 | 72/720 · 0/360 · 2.349 |
| 400 | Distance | 72/720 · 0/360 · 2.336 | 72/720 · 0/360 · 2.379 | 72/720 · 0/360 · 2.344 |
| 400 | Scope | 72/720 · 0/360 · 2.340 | 72/720 · 0/360 · 2.382 | 72/720 · 0/360 · 2.348 |
| 400 | Shuffled scope | 72/720 · 0/360 · 2.342 | 72/720 · 0/360 · 2.383 | 72/720 · 0/360 · 2.349 |
| 6400 | Ordinary | 112/720 · 0/360 · 2.609 | 117/720 · 0/360 · 2.314 | 86/720 · 0/360 · 2.279 |
| 6400 | Distance | 72/720 · 0/360 · 2.322 | 74/720 · 0/360 · 2.382 | 126/720 · 0/360 · 2.428 |
| 6400 | Scope | 104/720 · 1/360 · 2.463 | 216/720 · 51/360 · 4.549 | 213/720 · 45/360 · 2.747 |
| 6400 | Shuffled scope | 100/720 · 0/360 · 2.354 | 97/720 · 0/360 · 2.290 | 72/720 · 0/360 · 2.310 |

## Results by nearest-declaration distance

| Updates | Arm | Familiar 15 | Familiar 19 | New boundary 15 | New boundary 19 | New depth 15 | New depth 19 | Both new 15 | Both new 19 |
| ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 400 | Ordinary | 36/360 · 0/180 · 2.357 | 36/360 · 0/180 · 2.357 | 36/360 · 0/180 · 2.357 | 36/360 · 0/180 · 2.357 | 36/360 · 0/180 · 2.357 | 36/360 · 0/180 · 2.357 | 36/360 · 0/180 · 2.357 | 36/360 · 0/180 · 2.357 |
| 400 | Distance | 36/360 · 0/180 · 2.353 | 36/360 · 0/180 · 2.353 | 36/360 · 0/180 · 2.353 | 36/360 · 0/180 · 2.353 | 36/360 · 0/180 · 2.353 | 36/360 · 0/180 · 2.353 | 36/360 · 0/180 · 2.353 | 36/360 · 0/180 · 2.353 |
| 400 | Scope | 36/360 · 0/180 · 2.356 | 36/360 · 0/180 · 2.357 | 36/360 · 0/180 · 2.356 | 36/360 · 0/180 · 2.356 | 36/360 · 0/180 · 2.357 | 36/360 · 0/180 · 2.357 | 36/360 · 0/180 · 2.357 | 36/360 · 0/180 · 2.357 |
| 400 | Shuffled scope | 36/360 · 0/180 · 2.358 | 36/360 · 0/180 · 2.358 | 36/360 · 0/180 · 2.358 | 36/360 · 0/180 · 2.358 | 36/360 · 0/180 · 2.358 | 36/360 · 0/180 · 2.358 | 36/360 · 0/180 · 2.358 | 36/360 · 0/180 · 2.358 |
| 6400 | Ordinary | 90/360 · 0/180 · 2.131 | 96/360 · 0/180 · 2.105 | 82/360 · 0/180 · 2.178 | 87/360 · 0/180 · 2.134 | 29/360 · 0/180 · 2.592 | 41/360 · 0/180 · 2.559 | 35/360 · 0/180 · 2.486 | 41/360 · 0/180 · 2.455 |
| 6400 | Distance | 56/360 · 0/180 · 2.306 | 56/360 · 0/180 · 2.311 | 55/360 · 0/180 · 2.314 | 55/360 · 0/180 · 2.319 | 38/360 · 0/180 · 2.416 | 41/360 · 0/180 · 2.420 | 42/360 · 0/180 · 2.396 | 41/360 · 0/180 · 2.399 |
| 6400 | Scope | 202/360 · 57/180 · 1.324 | 180/360 · 34/180 · 1.432 | 198/360 · 58/180 · 1.369 | 179/360 · 37/180 · 1.481 | 41/360 · 1/180 · 4.118 | 40/360 · 1/180 · 4.093 | 37/360 · 0/180 · 4.234 | 38/360 · 0/180 · 4.223 |
| 6400 | Shuffled scope | 60/360 · 0/180 · 2.262 | 68/360 · 1/180 · 2.248 | 60/360 · 0/180 · 2.266 | 65/360 · 0/180 · 2.255 | 35/360 · 0/180 · 2.346 | 36/360 · 0/180 · 2.346 | 36/360 · 0/180 · 2.347 | 37/360 · 0/180 · 2.348 |

## Hidden and visible declaration accuracy

Each cell gives **correct when nearest declaration is hidden / examples · correct when nearest declaration is visible / examples**.

| Updates | Arm | Familiar 15 | Familiar 19 | New boundary 15 | New boundary 19 | New depth 15 | New depth 19 | Both new 15 | Both new 19 |
| ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 400 | Ordinary | 18/180 · 18/180 | 18/180 · 18/180 | 18/180 · 18/180 | 18/180 · 18/180 | 18/180 · 18/180 | 18/180 · 18/180 | 18/180 · 18/180 | 18/180 · 18/180 |
| 400 | Distance | 18/180 · 18/180 | 18/180 · 18/180 | 18/180 · 18/180 | 18/180 · 18/180 | 18/180 · 18/180 | 18/180 · 18/180 | 18/180 · 18/180 | 18/180 · 18/180 |
| 400 | Scope | 18/180 · 18/180 | 18/180 · 18/180 | 18/180 · 18/180 | 18/180 · 18/180 | 18/180 · 18/180 | 18/180 · 18/180 | 18/180 · 18/180 | 18/180 · 18/180 |
| 400 | Shuffled scope | 18/180 · 18/180 | 18/180 · 18/180 | 18/180 · 18/180 | 18/180 · 18/180 | 18/180 · 18/180 | 18/180 · 18/180 | 18/180 · 18/180 | 18/180 · 18/180 |
| 6400 | Ordinary | 69/180 · 21/180 | 69/180 · 27/180 | 64/180 · 18/180 | 64/180 · 23/180 | 16/180 · 13/180 | 19/180 · 22/180 | 17/180 · 18/180 | 21/180 · 20/180 |
| 6400 | Distance | 32/180 · 24/180 | 32/180 · 24/180 | 31/180 · 24/180 | 31/180 · 24/180 | 15/180 · 23/180 | 19/180 · 22/180 | 18/180 · 24/180 | 19/180 · 22/180 |
| 6400 | Scope | 132/180 · 70/180 | 130/180 · 50/180 | 127/180 · 71/180 | 128/180 · 51/180 | 18/180 · 23/180 | 20/180 · 20/180 | 19/180 · 18/180 | 19/180 · 19/180 |
| 6400 | Shuffled scope | 46/180 · 14/180 | 47/180 · 21/180 | 45/180 · 15/180 | 45/180 · 20/180 | 19/180 · 16/180 | 19/180 · 17/180 | 19/180 · 17/180 | 19/180 · 18/180 |

## Heuristic controls

These controls run once on the 360 novel pairs. The middle-declaration rule and the nearest-declaration rule each get one member right in every pair. The parser resolver gets both.

| Baseline | All novel | Hidden · Visible |
| --- | --- | --- |
| Uniform | 72/720 · 0/360 · 2.303 | 36/360 · 36/360 |
| First declaration | 0/720 · 0/360 · 4.605 | 0/360 · 0/360 |
| Middle declaration | 360/720 · 0/360 · 2.350 | 360/360 · 0/360 |
| Nearest declaration | 360/720 · 0/360 · 2.350 | 0/360 · 360/360 |
| Parser resolver | 720/720 · 360/360 · 0.094 | 360/360 · 360/360 |

## Interpretation

At 400 updates every model achieved 10% next-digit accuracy and zero pair successes in every group. At 6,400 the scope arm solved 91/360 familiar pairs and 95/360 at the new boundary at depth two. The new-boundary successes were 1, 51 and 43 out of 120 pairs for seeds 1, 2 and 3, respectively. At both distances the scope arm answered substantially more hidden than visible examples correctly. At distance 15 it solved 58/180 new-boundary pairs. At distance 19 it solved 37/180. All three controls solved zero at both distances in this split.

On the primary pooled novel slice, the scope arm solved 97/1,080 pairs and gave 533/2,160 correct digits. The controls solved zero pairs. The scope arm also had the highest pooled NLL, 3.253 versus 2.401 for ordinary, 2.377 for distance and 2.318 for shuffled scope. Its depth-three NLL was 4.106 on the familiar boundary and 4.228 when both factors changed. The benefit at depth two was concentrated in two seeds and came with confident errors at depth three.

These results support using the scope relation to transfer across this specific boundary relocation at the training depth. They leave the effect of depth unresolved independently of absolute position because the depth-three wrapper also shifts the query and declaration positions. The next diagnostic should cross depth and absolute slot shifts before changing the architecture. Vary the declaration slots at each depth, include query-position shifts at the original depth, and keep the same visibility pairs and parser controls. This would test whether the current gain depends on recognizing where the candidate declarations usually occur.

## Reproduce

The [protocol](E06-scope-protocol.md) was committed as `09d9c04` before preflight or training. The run used Python 3.12.14 and four workers and finished in 19m56s. Run from the repository root.

```sh
python3 -m unittest discover -s tests -v
python3 scope_binding_experiment.py --preflight-only
python3 scope_binding_experiment.py --checkpoints 400 6400 --jobs 4
```

[Raw measurements](E06-scope.json) contain all 192 model cells and 40 baseline cells, with exact counts, NLL sums, parameter counts, training-stream hashes and per-trajectory timings. All 43 tests passed. The model tests verify reference logits, matched initialization, scope-bias invariance under renaming and digit relabeling, and the scope-loss gradient. A separate seed-one replay of ordinary and scope matched all 16 cells at 400 updates exactly, including NLL sums.

Each arm has 1,896 parameters. A 400-update run processes 18,800 input tokens and scores 400 targets. A 6,400-update run processes 300,800 input tokens and scores 6,400 targets. The longer input and position table change the cost and parameter count relative to the bracket pilot. All arms in this study share that input shape and optimization schedule.

## Scope and limitations

- The scope relation identifies lexical scope ownership and ancestry, without scoring names, values, or declarations. At least two declarations of the query name are visible per prompt. An explicit parser resolves the full binding and serves as a ceiling for this deterministic task.
- The query and the three declarations occupy predetermined token slots within a cell. Even in a new layout a model can use the changing brace positions and fixed declaration slots. There are six held-out assignments with ten correlated digit relabelings each. Pooled counts describe three trained models on these prompts.
- Length and the final delimiter position are fixed. Wrapping the program at the new depth shifts the query and candidate slots by one position. Near lexical distance measures the nearest textual declaration even in the hidden member, where the earlier parent is the true target.
- The shuffled feature preserves the scope-bias histogram. The histogram can carry information about layout and visibility. The recency arm uses a single fixed distance slope. Heuristic NLL uses the protocol's fixed digit probabilities and the trained models are scored over the full vocabulary.
