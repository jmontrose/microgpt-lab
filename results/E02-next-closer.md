# E02 follow-up — Next-closer diagnostic

## Reproduction

The [protocol](E02-next-closer-protocol.md) was committed as `9a7f118d4ced280c716ece6fba13456f94f10129` before measurement. Run from the repository root using Python 3.12.14 and the standard library.

```sh
python3 -m unittest discover -s tests -v
python3 next_closer_experiment.py --steps 400 --seeds 1 2 3 --jobs 4 > results/E02-next-closer.json
```

All 26 tests passed. The four new tests check length, bracket targets, split isolation and label balance, confirm that evaluation uses the delimiter logits over the full vocabulary, check position-free logits on swapped prompts, and verify matched training streams and token counts. Four worker processes run independent configurations and preserve seed and configuration order in the output.

All configurations used 400 updates and 5,200 training targets per seed. Learned absolute used 1,648 trainable parameters. RoPE and the model without explicit positions each used 1,520. The 216 training prompts, 36 calibration prompts, and 72 test prompts per depth had 11 characters each. At evaluation the delimiter was at index 11 or 13, counting BOS as index 0. Scores come from the distribution immediately after the delimiter. The next closer is the sole scored target, so EOS can hurt the score only if it competes with that target. The training loss included the prompt, closer and EOS as specified in the protocol.

## Results

Each cell gives **correct / prompts · mean NLL · both-correct / contrast pairs**. A contrast pair swaps the last two unmatched openers, changing the target while preserving the prompt length and token counts. All seeds share the same test set. Pooled counts describe seed–prompt or seed–pair outcomes. [Full-precision results with calibration and suffix breakdowns](E02-next-closer.json)

### Pooled across seeds

| Position mode | Training offsets | Depth 2, offset 0 | Depth 2, offset +2 | Depth 4, offset 0 | Depth 4, offset +2 |
|---|---|---:|---:|---:|---:|
| absolute | Fixed | 189/216 · 0.3916 · 82/108 | 97/216 · 2.4655 · 24/108 | 150/216 · 0.9242 · 52/108 | 86/216 · 3.1736 · 13/108 |
| absolute | Random | 72/216 · 1.4552 · 0/108 | 81/216 · 1.4945 · 4/108 | 73/216 · 1.4584 · 0/108 | 82/216 · 1.4664 · 4/108 |
| rope | Fixed | 78/216 · 1.2879 · 1/108 | 78/216 · 1.2879 · 1/108 | 73/216 · 1.2544 · 0/108 | 73/216 · 1.2544 · 0/108 |
| rope | Random | 78/216 · 1.2879 · 1/108 | 78/216 · 1.2879 · 1/108 | 73/216 · 1.2544 · 0/108 | 73/216 · 1.2544 · 0/108 |
| none | Fixed | 78/216 · 1.2385 · 0/108 | 78/216 · 1.2385 · 0/108 | 91/216 · 1.2006 · 0/108 | 91/216 · 1.2006 · 0/108 |
| none | Random | 78/216 · 1.2385 · 0/108 | 78/216 · 1.2385 · 0/108 | 91/216 · 1.2006 · 0/108 | 91/216 · 1.2006 · 0/108 |

### Per seed

| Position mode | Training offsets | Seed | Depth 2, offset 0 | Depth 2, offset +2 | Depth 4, offset 0 | Depth 4, offset +2 |
|---|---|---:|---:|---:|---:|---:|
| absolute | Fixed | 1 | 45/72 · 1.1155 · 10/36 | 25/72 · 1.4270 · 0/36 | 40/72 · 1.1223 · 8/36 | 24/72 · 1.4223 · 0/36 |
| absolute | Random | 1 | 24/72 · 1.8613 · 0/36 | 24/72 · 1.9854 · 0/36 | 24/72 · 1.8302 · 0/36 | 24/72 · 1.8915 · 0/36 |
| rope | Fixed | 1 | 24/72 · 1.2966 · 0/36 | 24/72 · 1.2966 · 0/36 | 26/72 · 1.2112 · 0/36 | 26/72 · 1.2112 · 0/36 |
| rope | Random | 1 | 24/72 · 1.2966 · 0/36 | 24/72 · 1.2966 · 0/36 | 26/72 · 1.2112 · 0/36 | 26/72 · 1.2112 · 0/36 |
| none | Fixed | 1 | 24/72 · 1.2374 · 0/36 | 24/72 · 1.2374 · 0/36 | 30/72 · 1.1076 · 0/36 | 30/72 · 1.1076 · 0/36 |
| none | Random | 1 | 24/72 · 1.2374 · 0/36 | 24/72 · 1.2374 · 0/36 | 30/72 · 1.1076 · 0/36 | 30/72 · 1.1076 · 0/36 |
| absolute | Fixed | 2 | 72/72 · 0.0194 · 36/36 | 48/72 · 2.2347 · 18/36 | 51/72 · 1.1611 · 18/36 | 32/72 · 4.0383 · 7/36 |
| absolute | Random | 2 | 24/72 · 1.1067 · 0/36 | 33/72 · 1.0827 · 4/36 | 25/72 · 1.1106 · 0/36 | 34/72 · 1.0842 · 4/36 |
| rope | Fixed | 2 | 30/72 · 1.0875 · 1/36 | 30/72 · 1.0875 · 1/36 | 23/72 · 1.1163 · 0/36 | 23/72 · 1.1163 · 0/36 |
| rope | Random | 2 | 30/72 · 1.0875 · 1/36 | 30/72 · 1.0875 · 1/36 | 23/72 · 1.1163 · 0/36 | 23/72 · 1.1163 · 0/36 |
| none | Fixed | 2 | 27/72 · 1.1103 · 0/36 | 27/72 · 1.1103 · 0/36 | 31/72 · 1.1017 · 0/36 | 31/72 · 1.1017 · 0/36 |
| none | Random | 2 | 27/72 · 1.1103 · 0/36 | 27/72 · 1.1103 · 0/36 | 31/72 · 1.1017 · 0/36 | 31/72 · 1.1017 · 0/36 |
| absolute | Fixed | 3 | 72/72 · 0.0400 · 36/36 | 24/72 · 3.7347 · 6/36 | 59/72 · 0.4892 · 26/36 | 30/72 · 4.0602 · 6/36 |
| absolute | Random | 3 | 24/72 · 1.3976 · 0/36 | 24/72 · 1.4154 · 0/36 | 24/72 · 1.4343 · 0/36 | 24/72 · 1.4235 · 0/36 |
| rope | Fixed | 3 | 24/72 · 1.4797 · 0/36 | 24/72 · 1.4797 · 0/36 | 24/72 · 1.4357 · 0/36 | 24/72 · 1.4357 · 0/36 |
| rope | Random | 3 | 24/72 · 1.4797 · 0/36 | 24/72 · 1.4797 · 0/36 | 24/72 · 1.4357 · 0/36 | 24/72 · 1.4357 · 0/36 |
| none | Fixed | 3 | 27/72 · 1.3678 · 0/36 | 27/72 · 1.3678 · 0/36 | 30/72 · 1.3924 · 0/36 | 30/72 · 1.3924 · 0/36 |
| none | Random | 3 | 27/72 · 1.3678 · 0/36 | 27/72 · 1.3678 · 0/36 | 30/72 · 1.3924 · 0/36 | 30/72 · 1.3924 · 0/36 |

### Pooled by number of trailing matched pairs

| Position mode | Training offsets | Trailing pairs | Depth 2, offset 0 | Depth 2, offset +2 | Depth 4, offset 0 | Depth 4, offset +2 |
|---|---|---:|---:|---:|---:|---:|
| absolute | Fixed | 1 | 94/108 · 0.4024 · 41/54 | 24/108 · 4.2026 · 0/54 | 65/108 · 1.3698 · 21/54 | 27/108 · 4.6943 · 0/54 |
| absolute | Fixed | 2 | 95/108 · 0.3809 · 41/54 | 73/108 · 0.7284 · 24/54 | 85/108 · 0.4786 · 31/54 | 59/108 · 1.6530 · 13/54 |
| absolute | Random | 1 | 36/108 · 1.4425 · 0/54 | 36/108 · 1.5372 · 0/54 | 37/108 · 1.4578 · 0/54 | 36/108 · 1.5008 · 0/54 |
| absolute | Random | 2 | 36/108 · 1.4679 · 0/54 | 45/108 · 1.4517 · 4/54 | 36/108 · 1.4590 · 0/54 | 46/108 · 1.4320 · 4/54 |
| rope | Fixed | 1 | 40/108 · 1.2833 · 1/54 | 40/108 · 1.2833 · 1/54 | 36/108 · 1.2762 · 0/54 | 36/108 · 1.2762 · 0/54 |
| rope | Fixed | 2 | 38/108 · 1.2926 · 0/54 | 38/108 · 1.2926 · 0/54 | 37/108 · 1.2327 · 0/54 | 37/108 · 1.2327 · 0/54 |
| rope | Random | 1 | 40/108 · 1.2833 · 1/54 | 40/108 · 1.2833 · 1/54 | 36/108 · 1.2762 · 0/54 | 36/108 · 1.2762 · 0/54 |
| rope | Random | 2 | 38/108 · 1.2926 · 0/54 | 38/108 · 1.2926 · 0/54 | 37/108 · 1.2327 · 0/54 | 37/108 · 1.2327 · 0/54 |
| none | Fixed | 1 | 39/108 · 1.2410 · 0/54 | 39/108 · 1.2410 · 0/54 | 43/108 · 1.2144 · 0/54 | 43/108 · 1.2144 · 0/54 |
| none | Fixed | 2 | 39/108 · 1.2360 · 0/54 | 39/108 · 1.2360 · 0/54 | 48/108 · 1.1867 · 0/54 | 48/108 · 1.1867 · 0/54 |
| none | Random | 1 | 39/108 · 1.2410 · 0/54 | 39/108 · 1.2410 · 0/54 | 43/108 · 1.2144 · 0/54 | 43/108 · 1.2144 · 0/54 |
| none | Random | 2 | 39/108 · 1.2360 · 0/54 | 39/108 · 1.2360 · 0/54 | 48/108 · 1.1867 · 0/54 | 48/108 · 1.1867 · 0/54 |

## Interpretation

**Fixed absolute positions supported partial, order-sensitive transfer at offset 0.** Depth-2 accuracy was 189/216 (87.5%) and fell to 150/216 (69.4%) at depth 4. Both-correct contrast pairs fell from 82/108 to 52/108. Every seed answered both members of some depth-four pairs, which require different targets for the same token counts. This is evidence of order-sensitive selection at depth four on the measured templates. The depth-related loss remains after matching prompt length and top-opener distance and removing EOS timing from the metric.

**A common position shift had a separate effect.** In the fixed absolute model, the +2 shift reduced depth-2 accuracy by 92/216 and depth-4 accuracy by 64/216. The effect varied by suffix length. At depth 2, the shifted model solved zero of the 54 pairs with one trailing matched pair and 24 of the 54 with two. Augmented absolute training lowered +2 NLL at both depths (2.4655 to 1.4945 at depth 2 and 3.1736 to 1.4664 at depth 4). It also reduced next-closer accuracy and contrast-pair success at both offsets relative to fixed training. At offset 0, augmented accuracy was near the 1/3 reference, with zero both-correct pairs at either depth. The smaller offset gap came alongside weaker performance on the task.

**Shift invariance did not yield reliable next-closer selection.** The largest within-model shift difference for RoPE was 4.44e-16 NLL and zero for the model without explicit positions. Their exact and contrast-pair counts were identical across offsets. Fixed and augmented training also produced the same counts for these modes. RoPE solved 1/108 familiar-depth contrast pairs at each offset and 0/108 at depth four in each regime. The position-free model reached 91/216 at depth four but solved zero contrast pairs, as expected from its identical token counts at the delimiter. Its individual-prompt scores can reflect token counts without resolving opener order.

The single-token result and E02's full-completion result use different datasets and training strings. The diagnostic shows when a model can choose one closer at matched length. It cannot attribute E02's full-completion failures to EOS timing. In this probe a rule that detects the trailing pair count and selects the opener at the corresponding distance can solve every template. The depth contrast also changes the number of earlier matched pairs, and fixed training evaluated at +2 encounters the delimiter at an unseen index. The estimates describe these templates at one update budget and three seeds.

The run followed the committed protocol. The four-job execution completed in 5 minutes 54 seconds. Before comparing structural positional encodings under #6, a useful extension would hold out relative layouts that defeat the two-distance shortcut, such as varied-size or nested balanced distractors placed after the last unmatched opener. Keep the swapped-pair control and score the same one-token target.
