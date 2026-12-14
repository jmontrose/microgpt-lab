# E02 final diagnostic protocol — Relative bracket layouts

This experiment addresses [issue #2](https://github.com/jmontrose/microgpt-lab/issues/2). The [previous probe](E02-next-closer.md) allowed a rule that counted one or two trailing serial pairs and read an opener at a corresponding distance. This probe asks whether models can locate the most recent unmatched opener when that rule fails, using unseen nested tails at distances also represented by the training layouts.

## Prompts and splits

Every prompt consists of `b:`, eight bracket characters, and `=`. The body has zero to two serial balanced pairs, two unmatched openers, and a balanced tail. Depth at the delimiter is always two. The target is the closer for the second unmatched opener. Target distance is the number of positions from that opener to the delimiter, equal to one plus the tail length. The absolute delimiter index is 11 or 13 depending on the common position-ID shift. Compare layouts within distance and offset first. Peak depth within the tail necessarily changes between serial and nested layouts. The distance-7 nested layouts have the same peak depth as one another.

| Tail shape | Name | Target distance | Training support |
|---|---|---:|---|
| `()` | Serial one | 3 | Seen |
| `()()` | Serial two | 5 | Seen |
| `(())` | Nested two | 5 | Held out |
| `()()()` | Serial three | 7 | Seen |
| `()(())` | Serial then nested | 7 | Held out |
| `(())()` | Nested then serial | 7 | Held out |
| `(()())` | Nested siblings | 7 | Held out |

Use three bracket types. Enumerate all 27 type triples for the three balanced pairs, assigning the types in opening order. In each layout and triple, set the two unmatched opener types to 0 and 1, form a contrast pair by swapping them, and apply each of the three global cyclic relabelings to both members. This produces six unique prompts per layout and triple. Two members of a contrast pair have the same token multiset, target distance and distractors, but different correct closers. Within a distance, each layout uses the same distractor type triples, and across different distances each layout still uses the same inventory of balanced pair types.

Shuffle the 27 triples once with Python `random.Random(29)`. Use the first six triples for held-out evaluation in all seven layouts, the next three for descriptive calibration in the three serial layouts, and the remaining eighteen for training in those three layouts. The same partition of triples across layouts avoids reusing a held-out type assignment as a serial training example. This gives 324 training examples, 54 calibration examples and 36 held-out examples (18 contrast pairs) for each layout. Enumerate training examples by layout order from the table, then shuffled triple order, then rotation order 0, 1, 2, then original and swapped. This is a new split for a fresh run from initialization. Serial strings can overlap earlier experiments, whose weights and test scores play no role in choosing a model or checkpoint.

## Training and evaluation

Run the existing absolute, RoPE and position-free architectures with fixed or uniformly sampled training offsets 0–2, at initialization seeds 1, 2 and 3. Reuse the width-8, two-head, one-block, context-16 model and Adam at 0.01. Use 400 one-example updates and the same full-sequence training loss on prompt, one closer and EOS, for 5,200 scored training targets per run. Use the E02 RNG convention of `seed + 1` for sampling with replacement and `seed + 100` for offset sampling. Match shared initialization, example order and augmented offset order across modes within each seed.

Evaluate each held-out prompt at offsets 0 and 2. Score the full-vocabulary argmax and target NLL from the logits at the delimiter only. A correct result is a single closer, with no generation or EOS timing involved. Report accuracy, next-closer NLL and both-correct contrast pairs for every layout and distance by offset, architecture and training regime. Record per-seed metrics, parameters and token budgets, and summarize pooled counts and mean NLL by condition. Evaluate calibration at offset 0 for description only. Do not select checkpoints or tune against any measured score.

## Heuristics and interpretation

Use two deterministic comparison baselines. Starting immediately before the delimiter, skip adjacent matched opening and closing tokens backward. The capped heuristic skips at most two pairs and can therefore read at distances 1, 3 or 5. The serial heuristic repeats until the adjacent-pair test fails. Both read the immediately preceding character and, if it is an opener, assign probability 0.98 to its closer and 0.01 to each other closer. Otherwise they assign one third to each closer. Other vocabulary items have zero probability. Use the model's vocabulary order to break argmax ties. These probabilities give finite, reproducible heuristic NLLs, with no calibration fitting. Heuristics see only the prompt and ignore the offset.

The primary comparison is nested versus serial at the same distance and offset, with both-correct pairs distinguishing opener-order sensitivity from token-count cues. High nested performance would support transfer beyond scanning adjacent pairs on these layouts. It would still permit shortcuts specific to the tested shapes. Weak performance even on held-out serial prompts would limit conclusions about how a learned serial solution transfers. When interpreting results for #6, treat the whole nested family as held out and keep parameter count, input information and layout-specific metrics explicit.
