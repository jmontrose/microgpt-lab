# E06 declaration-binding protocol

This follow-up tests whether a causal scope relation helps a small transformer distinguish visible declarations from more recent declarations in a closed scope. It uses the E08 v1 grammar, parser and interpreter. A held-out contrast requires both answers to be correct when two braces exchange places and change the visibility of the nearer declaration.

## Data

Each prompt has 46 characters and includes three declarations of the queried name. The root and parent declarations are visible at the query in both members of a pair. The most recent declaration is visible in one member and belongs to a closed sibling in the other. Its single-digit value differs from both earlier declarations. The correct answers are the near and parent values, respectively. Five unrelated-name declarations add distractor digits. All eight literals are distinct in each prompt.

For each pair, match token counts, name and digit positions, declaration and query positions, query depth, length, and the nearer declaration's distance to the queried name. Swap two braces after the nearer declaration. The braces form an empty block in the visible member of the training layouts and a sibling boundary in the hidden member. Swap the most recent declaration with an unrelated-name binding to set lexical distance 15 or 19 independently of visibility. This axis measures distance to the nearest textual declaration, including when it is hidden. The actual target distance in the hidden member is the earlier parent distance.

- Train at query depth two. Place the adjacent brace boundary either between or after two equal-length filler declarations.
- Evaluate the first training layout on fresh assignments at query depth two. At depth three, replace a root empty block with a wrapper around the ancestor and query blocks. The wrapper keeps the total prompt length and delimiter position fixed and moves the query one position earlier.
- Evaluate a held-out layout at each depth. Separate the two exchanged braces with a filler declaration, so the adjacent training pattern is unavailable. The brace swap also changes the filler declaration's scope in this layout, without changing the queried name's candidate values or positions.
- Use 60 seeded assignments for training and six disjoint assignments for evaluation. Expand each assignment by cycling through ten digit relabelings. Use every assignment at both distances and every applicable layout and depth, keeping all its variants on one side of the split. Training contains 2,400 pairs and evaluation 60 pairs per cell. Match assignments across evaluation cells. Hold out all prompts from the earlier E08 v1 corpus.

Before training, require the E08 interpreter to reproduce every label, prompt and group isolation to pass, and all cells to be balanced for visibility and answer digits. Require first, middle and nearest textual declaration selection to complete zero contrast pairs and parser resolution to complete every pair. Report a uniform-digit baseline. For heuristic NLL, the deterministic controls give 0.91 probability to the selected digit and 0.01 to each other digit.

## Model and scoring

Use the same one-block, two-head, width-eight GPT and Adam defaults as the bracket pilot. Extend the absolute position table to fit 47 inputs per prompt including BOS. All four arms have 1,896 trainable parameters. Keep the original vocabulary and map the two otherwise unused vocabulary symbols `n` and `+` to E08's semicolon and query marker in this experiment. The programs contain neither `n` nor arithmetic. Score the next token at the final delimiter with full-vocabulary NLL and argmax. Train only that one target per update. Read scope ownership from all input braces, using the scope at the query marker for comparison. Use brace ownership after the current token and include only the input prefix.

| Arm | Fixed bias on delimiter attention |
| --- | --- |
| Ordinary | Zero, with learned absolute positions |
| Distance | Negative absolute distance to the queried name divided by eight |
| Scope | Zero for keys in the query scope, −1 in strict ancestors, −2 elsewhere |
| Shuffled scope | The same scope-bias multiset permuted over keys |

All arms keep learned absolute positions. Scope features ignore names, declarations and literal values. The query and ancestor scopes contain several declarations, including at least two of the queried name. A direct parser resolver receives the exact source and resolves names according to the language semantics. Its score describes the task when complete lexical binding is supplied. The shuffled control preserves the bias histogram, which can still change across the two visibility conditions.

Use seeds 1, 2 and 3 and matched training examples and nonce streams from the bracket pilot's sampling rule. Evaluate at 400 and 6,400 updates on the same trajectory. Use predetermined shuffle nonces per update and fixed paired nonces at evaluation across checkpoints and arms. The checkpoints score 400 or 6,400 target tokens over 18,800 or 300,800 input tokens per run. Context size changes the compute per update relative to the bracket pilot.

The primary comparison is pair success and mean NLL on the three novel layout/depth groups pooled with equal cell weight at 6,400 updates. Report 400-update results, per-seed results, and separately report next-digit accuracy by visibility, distance, layout and depth. Familiar evaluation is descriptive. Compare against all arms and the direct resolver. Keep layouts and hyperparameters fixed after measurement. The relocated boundary tests a specific layout shift. A system could still learn a brace-position rule, so a gain on these templates alone cannot establish general lexical binding.
