# E02 final diagnostic — Relative bracket layouts

## Reproduction

The [protocol](E02-relative-layout-protocol.md) was committed as `630e3f8d0aafccd4b2dad469d2ceec7bcef82909` before the experiment ran. Use Python 3.12.14 and run from the repository root.

```sh
python3 -m unittest discover -s tests -v
python3 relative_layout_experiment.py --steps 400 --seeds 1 2 3 --jobs 4 > results/E02-relative-layout.json
```

All 29 tests passed, including checks of the bracket targets, shape and distance controls, disjoint splits, matched token inventories, and the heuristic distributions. The driver reuses the training and one-token scoring functions from the previous next-closer probe.

The three architectures and the training budget match the previous next-closer probe. All 18 configurations use 400 updates and 5,200 training targets. The learned absolute model has 1,648 parameters and the other two each have 1,520. The evaluation scores a single closing token after the delimiter. EOS timing does not enter the metric.

The delimiter depth is two, prompts have 11 characters, and offsets place the delimiter at absolute index 11 or 13. Each nested layout is compared with a trained serial layout at the same target distance and offset. Layouts also share matched token inventories. Within each contrast pair, swapping the two unmatched openers changes the correct answer while retaining all other tokens and the target position.

## Test results

Each cell gives **correct / prompts · mean NLL · both-correct / contrast pairs**. Models pool exact counts and average NLL over three seeds using the same prompts. Heuristics use each prompt once and are invariant to offset. [Per-seed and calibration measurements](E02-relative-layout.json)

### Offset 0

| Tail | Distance | Absolute fixed | Absolute augmented | RoPE fixed | RoPE augmented | No position fixed | No position augmented |
|---|---:|---:|---:|---:|---:|---:|---:|
| `()` | 3 | 61/108 · 0.9439 · 18/54 | 38/108 · 1.1815 · 1/54 | 42/108 · 1.1893 · 0/54 | 42/108 · 1.1893 · 0/54 | 45/108 · 1.1063 · 0/54 | 45/108 · 1.1063 · 0/54 |
| `()()` | 5 | 60/108 · 0.7705 · 18/54 | 37/108 · 1.1809 · 0/54 | 44/108 · 1.1825 · 1/54 | 44/108 · 1.1825 · 1/54 | 45/108 · 1.1063 · 0/54 | 45/108 · 1.1063 · 0/54 |
| `(())` | 5 | 53/108 · 1.1652 · 7/54 | 37/108 · 1.1804 · 0/54 | 43/108 · 1.2050 · 0/54 | 43/108 · 1.2050 · 0/54 | 45/108 · 1.1063 · 0/54 | 45/108 · 1.1063 · 0/54 |
| `()()()` | 7 | 64/108 · 0.8254 · 20/54 | 36/108 · 1.1867 · 0/54 | 45/108 · 1.1694 · 1/54 | 45/108 · 1.1694 · 1/54 | 45/108 · 1.1063 · 0/54 | 45/108 · 1.1063 · 0/54 |
| `()(())` | 7 | 54/108 · 1.1473 · 11/54 | 36/108 · 1.1869 · 0/54 | 44/108 · 1.1908 · 0/54 | 44/108 · 1.1908 · 0/54 | 45/108 · 1.1063 · 0/54 | 45/108 · 1.1063 · 0/54 |
| `(())()` | 7 | 57/108 · 0.9709 · 13/54 | 36/108 · 1.1909 · 0/54 | 41/108 · 1.1683 · 0/54 | 41/108 · 1.1683 · 0/54 | 45/108 · 1.1063 · 0/54 | 45/108 · 1.1063 · 0/54 |
| `(()())` | 7 | 53/108 · 1.1944 · 9/54 | 36/108 · 1.1984 · 0/54 | 42/108 · 1.1853 · 0/54 | 42/108 · 1.1853 · 0/54 | 45/108 · 1.1063 · 0/54 | 45/108 · 1.1063 · 0/54 |

### Offset +2

| Tail | Distance | Absolute fixed | Absolute augmented | RoPE fixed | RoPE augmented | No position fixed | No position augmented |
|---|---:|---:|---:|---:|---:|---:|---:|
| `()` | 3 | 38/108 · 2.1067 · 2/54 | 37/108 · 1.1457 · 0/54 | 42/108 · 1.1893 · 0/54 | 42/108 · 1.1893 · 0/54 | 45/108 · 1.1063 · 0/54 | 45/108 · 1.1063 · 0/54 |
| `()()` | 5 | 60/108 · 1.1544 · 18/54 | 37/108 · 1.1318 · 0/54 | 44/108 · 1.1825 · 1/54 | 44/108 · 1.1825 · 1/54 | 45/108 · 1.1063 · 0/54 | 45/108 · 1.1063 · 0/54 |
| `(())` | 5 | 59/108 · 1.1572 · 17/54 | 42/108 · 1.1312 · 3/54 | 43/108 · 1.2050 · 0/54 | 43/108 · 1.2050 · 0/54 | 45/108 · 1.1063 · 0/54 | 45/108 · 1.1063 · 0/54 |
| `()()()` | 7 | 63/108 · 0.9580 · 20/54 | 37/108 · 1.1285 · 0/54 | 45/108 · 1.1694 · 1/54 | 45/108 · 1.1694 · 1/54 | 45/108 · 1.1063 · 0/54 | 45/108 · 1.1063 · 0/54 |
| `()(())` | 7 | 63/108 · 0.9644 · 19/54 | 40/108 · 1.1287 · 1/54 | 44/108 · 1.1908 · 0/54 | 44/108 · 1.1908 · 0/54 | 45/108 · 1.1063 · 0/54 | 45/108 · 1.1063 · 0/54 |
| `(())()` | 7 | 59/108 · 1.2093 · 15/54 | 39/108 · 1.1324 · 0/54 | 41/108 · 1.1683 · 0/54 | 41/108 · 1.1683 · 0/54 | 45/108 · 1.1063 · 0/54 | 45/108 · 1.1063 · 0/54 |
| `(()())` | 7 | 59/108 · 1.2381 · 16/54 | 40/108 · 1.1332 · 1/54 | 42/108 · 1.1853 · 0/54 | 42/108 · 1.1853 · 0/54 | 45/108 · 1.1063 · 0/54 | 45/108 · 1.1063 · 0/54 |

### Distance heuristics

| Tail | Distance | Capped at two adjacent pairs | Scan all adjacent pairs |
|---|---:|---:|---:|
| `()` | 3 | 36/36 · 0.0202 · 18/18 | 36/36 · 0.0202 · 18/18 |
| `()()` | 5 | 36/36 · 0.0202 · 18/18 | 36/36 · 0.0202 · 18/18 |
| `(())` | 5 | 12/36 · 1.0986 · 0/18 | 12/36 · 1.0986 · 0/18 |
| `()()()` | 7 | 12/36 · 1.0986 · 0/18 | 36/36 · 0.0202 · 18/18 |
| `()(())` | 7 | 12/36 · 1.0986 · 0/18 | 12/36 · 1.0986 · 0/18 |
| `(())()` | 7 | 12/36 · 1.0986 · 0/18 | 12/36 · 1.0986 · 0/18 |
| `(()())` | 7 | 12/36 · 1.0986 · 0/18 | 12/36 · 1.0986 · 0/18 |

## Findings

**Fixed absolute models sometimes selected the right opener on nested tails that defeated both distance heuristics.** The heuristics solved zero nested pairs and got 12/36 individual predictions per nested layout by falling back to uniform closer probabilities. By contrast, the fixed absolute models solved 40/216 nested pairs at offset 0 and 67/216 at +2, with successes in every nested layout. A correct contrast pair requires changing the prediction when the two unmatched openers swap. This establishes some order-sensitive selection beyond the particular adjacent-pair rules.

**Holding distance fixed exposes a layout effect, and the offset effect depends on the layout.** At offset 0 and distance 5, fixed absolute pair success fell from 18/54 on `()()` to 7/54 on `(())`, and NLL rose from 0.7705 to 1.1652. At distance 7 it fell from 20/54 on the serial tail to 9–13/54 across the three nested tails. At +2, pair success on those same distance-7 tails was 15–19/54 versus 20/54 on the serial tail. The apparent gain on nested tails under shift was concentrated in seed 2, which supplied 52 of 67 shifted nested successes. At offset 0 it supplied 22 of 40. The aggregate NLL across nested layouts was 1.1195 at offset 0 and 1.1422 at +2, both above the heuristics' uniform fallback of 1.0986. Exact predictions and probability quality tell different stories here.

**Augmentation and shift invariance did little for nested contrast pairs.** The augmented absolute models solved 0/216 nested pairs at offset 0 and 5/216 at +2. RoPE and the model without explicit positions solved zero at both offsets in either regime. Their per-layout NLL was invariant within 4.44e-16 under a common shift. The position-free model also returned the same aggregate measures for every layout, as expected from matching the token inventories at the delimiter.

## What this means for #6

The result rules out the tested two-distance and adjacent-pair scanning rules as complete explanations of the fixed absolute successes. The task still admits a different positional shortcut. Because the prefix is serial, the second character in the first adjacent run of opening brackets is always the target opener. That rule handles every tested nested tail without matching brackets. The behavioral scores neither identify which rule the model uses nor establish reliable stack-like selection. Nesting inside the tail also increases peak depth, and the matched experiment holds only delimiter depth fixed.

Carry forward both-correct contrast pairs and same-distance serial and nested comparisons as diagnostics for #6. Add nested balanced **leading** distractors so the first adjacent openers can be a decoy, vary the ordinal position of the target opener, and retain matched distance and absolute delimiter controls. Compare structural positions to a distance-only feature baseline and a control with structural relations shuffled. If parser-derived features expose the identity or index of the last unmatched opener, report that as a separate parser-assisted condition and include a parser-only baseline. Evaluate geometry transfer before extending to full completion.

The run followed the committed protocol and took 6 minutes 20 seconds with four workers.
