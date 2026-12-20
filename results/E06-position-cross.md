# E06 declaration binding across depth and position IDs

The depth-three failure was largely reversible by restoring the learned position IDs used at depth two. With the scope bias at 6,400 updates, moving depth-two declaration and query IDs one position earlier reduced pair success from 186/720 to 2/720. On the same depth-three programs, moving those IDs one position later raised success from 2/720 to 185/720. The intervention changes the position embeddings while fixing the program, brace and delimiter IDs, and scope features at each depth.

## Results

Each entry gives **correct digits / examples · both correct / pairs · mean NLL in nats**. The pooled cells cover both boundary layouts, both lexical distances and all three seeds. The late IDs are native at depth two and the early IDs are native at depth three.

| Updates | Arm | Depth 2 · early | Depth 2 · late | Depth 3 · early | Depth 3 · late |
| ---: | --- | --- | --- | --- | --- |
| 400 | Ordinary | 144/1440 · 0/720 · 2.357 | 144/1440 · 0/720 · 2.357 | 144/1440 · 0/720 · 2.357 | 144/1440 · 0/720 · 2.357 |
| 400 | Distance | 144/1440 · 0/720 · 2.353 | 144/1440 · 0/720 · 2.353 | 144/1440 · 0/720 · 2.353 | 144/1440 · 0/720 · 2.353 |
| 400 | Scope | 144/1440 · 0/720 · 2.357 | 144/1440 · 0/720 · 2.356 | 144/1440 · 0/720 · 2.357 | 144/1440 · 0/720 · 2.357 |
| 400 | Shuffled scope | 144/1440 · 0/720 · 2.358 | 144/1440 · 0/720 · 2.358 | 144/1440 · 0/720 · 2.358 | 144/1440 · 0/720 · 2.358 |
| 6400 | Ordinary | 164/1440 · 0/720 · 2.520 | 355/1440 · 0/720 · 2.137 | 146/1440 · 0/720 · 2.523 | 359/1440 · 0/720 · 2.138 |
| 6400 | Distance | 162/1440 · 0/720 · 2.407 | 222/1440 · 0/720 · 2.313 | 162/1440 · 0/720 · 2.408 | 220/1440 · 0/720 · 2.313 |
| 6400 | Scope | 158/1440 · 2/720 · 4.128 | 759/1440 · 186/720 · 1.402 | 156/1440 · 2/720 · 4.167 | 760/1440 · 185/720 · 1.448 |
| 6400 | Shuffled scope | 138/1440 · 1/720 · 2.345 | 253/1440 · 1/720 · 2.258 | 144/1440 · 0/720 · 2.347 | 260/1440 · 0/720 · 2.260 |

At matched late IDs, depth-three next-digit accuracy was 760/1,440 against 759/1,440 at depth two. The remaining gap is one pair and 0.046 nats. At early IDs, both depths were near the uniform-digit accuracy of 10% and achieved 2/720 pairs. The ordinary, distance and shuffled controls also had lower NLL at late IDs, and solved at most one pair in any pooled cell. At 400 updates all arms had 10% accuracy and zero pair successes across the four conditions.

The E08 interpreter still solves all 480 pairs. Nearest and middle textual selection each get one member of every pair right and complete zero pairs. Those controls use the program text, which stays fixed under the intervention.

## Scope arm by seed

The depth-three recovery at late IDs came from seeds 2 and 3. The two seeds also accounted for 184 of 186 successes at depth two with late IDs. Full per-seed counts for the controls are in the JSON.

| Updates | Arm | Depth | IDs | Seed 1 | Seed 2 | Seed 3 |
| ---: | --- | ---: | --- | --- | --- | --- |
| 400 | Scope | 2 | early | 48/480 · 0/240 · 2.340 | 48/480 · 0/240 · 2.383 | 48/480 · 0/240 · 2.348 |
| 400 | Scope | 2 | late | 48/480 · 0/240 · 2.341 | 48/480 · 0/240 · 2.381 | 48/480 · 0/240 · 2.348 |
| 400 | Scope | 3 | early | 48/480 · 0/240 · 2.340 | 48/480 · 0/240 · 2.383 | 48/480 · 0/240 · 2.347 |
| 400 | Scope | 3 | late | 48/480 · 0/240 · 2.341 | 48/480 · 0/240 · 2.382 | 48/480 · 0/240 · 2.347 |
| 6400 | Scope | 2 | early | 54/480 · 0/240 · 2.352 | 48/480 · 0/240 · 6.412 | 56/480 · 2/240 · 3.620 |
| 6400 | Scope | 2 | late | 109/480 · 2/240 · 2.325 | 334/480 · 99/240 · 0.851 | 316/480 · 85/240 · 1.028 |
| 6400 | Scope | 3 | early | 52/480 · 0/240 · 2.508 | 48/480 · 0/240 · 6.392 | 56/480 · 2/240 · 3.600 |
| 6400 | Scope | 3 | late | 111/480 · 0/240 · 2.453 | 336/480 · 100/240 · 0.853 | 313/480 · 85/240 · 1.037 |

## Scope arm by boundary and distance

The table separates the boundary layout seen during training and the relocated boundary. The distance is measured to the nearest textual declaration, which can be hidden. At late IDs, the relocated layout gives 95/360 at depth two and 94/360 at depth three.

| Updates | Arm | Depth | IDs | Familiar 15 | Familiar 19 | Relocated 15 | Relocated 19 |
| ---: | --- | ---: | --- | --- | --- | --- | --- |
| 400 | Scope | 2 | early | 36/360 · 0/180 · 2.357 | 36/360 · 0/180 · 2.357 | 36/360 · 0/180 · 2.357 | 36/360 · 0/180 · 2.357 |
| 400 | Scope | 2 | late | 36/360 · 0/180 · 2.356 | 36/360 · 0/180 · 2.357 | 36/360 · 0/180 · 2.356 | 36/360 · 0/180 · 2.356 |
| 400 | Scope | 3 | early | 36/360 · 0/180 · 2.357 | 36/360 · 0/180 · 2.357 | 36/360 · 0/180 · 2.357 | 36/360 · 0/180 · 2.357 |
| 400 | Scope | 3 | late | 36/360 · 0/180 · 2.357 | 36/360 · 0/180 · 2.357 | 36/360 · 0/180 · 2.357 | 36/360 · 0/180 · 2.357 |
| 6400 | Scope | 2 | early | 41/360 · 1/180 · 4.081 | 41/360 · 1/180 · 4.050 | 37/360 · 0/180 · 4.199 | 39/360 · 0/180 · 4.183 |
| 6400 | Scope | 2 | late | 202/360 · 57/180 · 1.324 | 180/360 · 34/180 · 1.432 | 198/360 · 58/180 · 1.369 | 179/360 · 37/180 · 1.481 |
| 6400 | Scope | 3 | early | 41/360 · 1/180 · 4.118 | 40/360 · 1/180 · 4.093 | 37/360 · 0/180 · 4.234 | 38/360 · 0/180 · 4.223 |
| 6400 | Scope | 3 | late | 203/360 · 56/180 · 1.355 | 182/360 · 35/180 · 1.480 | 197/360 · 57/180 · 1.413 | 178/360 · 37/180 · 1.543 |

## Accuracy by visibility

Each entry gives **correct with the nearest declaration hidden / examples · correct with it visible / examples**. With late IDs, the scope model answers more hidden than visible cases correctly at both depths.

| Updates | Arm | Depth 2 · early | Depth 2 · late | Depth 3 · early | Depth 3 · late |
| ---: | --- | --- | --- | --- | --- |
| 400 | Ordinary | 72/720 · 72/720 | 72/720 · 72/720 | 72/720 · 72/720 | 72/720 · 72/720 |
| 400 | Distance | 72/720 · 72/720 | 72/720 · 72/720 | 72/720 · 72/720 | 72/720 · 72/720 |
| 400 | Scope | 72/720 · 72/720 | 72/720 · 72/720 | 72/720 · 72/720 | 72/720 · 72/720 |
| 400 | Shuffled scope | 72/720 · 72/720 | 72/720 · 72/720 | 72/720 · 72/720 | 72/720 · 72/720 |
| 6400 | Ordinary | 83/720 · 81/720 | 266/720 · 89/720 | 73/720 · 73/720 | 274/720 · 85/720 |
| 6400 | Distance | 71/720 · 91/720 | 126/720 · 96/720 | 71/720 · 91/720 | 126/720 · 94/720 |
| 6400 | Scope | 76/720 · 82/720 | 517/720 · 242/720 | 76/720 · 80/720 | 513/720 · 247/720 |
| 6400 | Shuffled scope | 75/720 · 63/720 | 183/720 · 70/720 | 76/720 · 68/720 | 187/720 · 73/720 |

## Implication for #6

The absolute IDs of the declaration and query statements account for nearly the entire measured depth gap in this intervention. The scope bias still matters: the position controls rarely solve both members even when they receive the training-depth IDs. This combination is consistent with learning to use scope information at familiar statement slots. A direct next test would vary absolute statement slots during training, then hold out depth and slot combinations in legal programs. Keep interpreter, distance and shuffled-scope controls so that gains can be attributed to transfer across positions and depth.

## Reproduce

The [protocol](E06-position-cross-protocol.md) was committed as `16a5484` before preflight or training. Run from the repository root with Python 3.12.14. The four-worker run took 34m17s.

```sh
python3 -m unittest discover -s tests -v
python3 scope_position_experiment.py --preflight-only
python3 scope_position_experiment.py --checkpoints 400 6400 --jobs 4
```

All 46 tests passed. The replay reproduced all 192 [archived native-position cells](E06-scope.json) exactly, including NLL sums, and matched all training-stream hashes. Preflight matched all 40 archived interpreter and heuristic cells. A separate 400-update smoke replay matched all 16 native cells for the first ordinary and scope runs. [Raw measurements](E06-position-cross.json) give the 384 model cells, counts, NLL sums, training-stream hashes and timings.

Each trajectory retains 1,896 parameters. The 400-update checkpoint processes 18,800 input tokens and scores 400 targets. The 6,400-update checkpoint processes 300,800 input tokens and scores 6,400 targets. Both position conditions score the same program with the same trained weights and paired nonce.

## Scope and limitations

- The position change applies to the learned embedding IDs for all six non-root declarations and the query. The token order, brace embeddings, query scope, lexical distance feature and delimiter embedding stay fixed. The mapping can reuse an ID or leave a gap next to a brace. This is an embedding intervention with equivalent prompt contents.
- Matching statement IDs across depth leaves the wrapper, brace sequence and causal scope relation free to differ. Any gap after alignment combines those factors. The probe cannot attribute the residual to one of them.
- Each position condition reuses the same 480 held-out E06 contrast pairs and retains the original depth-two training split. Three seeds and fixed program templates bound the scope of the result.
