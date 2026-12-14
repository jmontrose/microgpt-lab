# E08 synthetic program corpus

[E08 issue #13](https://github.com/jmontrose/microgpt-lab/issues/13)

Generate the full corpus or inspect the manifest and reference baselines. Python 3.10 or later is sufficient. The corpus is generated on demand with the standard library.

```sh
python3 program_dataset.py --seed 17 --baselines > e08-corpus.json
python3 program_dataset.py --seed 17 --manifest-only --baselines
python3 -m unittest discover -s tests -v
```

## Language e08-v1

```text
prompt     = block "="
block      = "{" item* "}"
item       = block | name "=" expression ";" | "?" expression ";"
expression = atom [("+" | "-") atom]
atom       = literal | name
literal    = "0" | [1-9] [0-9]?
name       = "a" | "b" | "c" | "d" | "e" | "f"
```

Programs are whitespace-free and contain exactly one query. A block executes its items in order. A declaration evaluates its right-hand side before installing the new binding. Lookup searches the current block and then its lexical ancestors, starting at the innermost scope. A declaration can shadow an earlier binding in an ancestor block. Leaving a block discards its local bindings. Redeclaration within the same block and references to names without a visible binding are errors. A query records its value at that point. All items are checked through the end of the program.

Literals are canonical decimal integers from 0 to 99. Arithmetic uses exact signed integers with no overflow or wraparound. Answers use canonical decimal serialization, including a leading minus for negative values. The grammar allows one binary operation per expression. Dependency chains use bindings to compose operations. The parser permits up to 96 prompt tokens and block depth 4, with the root at depth 0. The interpreter evaluates an explicit AST with integer operations and scoped dictionaries.

The vocabulary order is `^$abcdef0123456789{}=;?+-`. A token is one character, including each digit in a multi-digit literal or answer. IDs 0 and 1 designate BOS and EOS. These sentinels occur only in encoded model sequences. The final prompt character `=` separates program text from the answer. Full training would predict each token in the prompt, answer and EOS from the BOS-prefixed sequence.

## Corpus and controls

The generator constructs ASTs, serializes them, and derives targets by parsing the result and running the reference interpreter. Tests also supply hand-checked programs that exercise shadowing, scope exit, initialization, signed arithmetic and multi-digit values.

| Task | Controlled comparison |
|---|---|
| Retrieval | Read a literal or retrieve a named literal, with compact statement layouts and a literal decoy. |
| Arithmetic | Evaluate addition or subtraction with literal or bound operands and an irrelevant binding. |
| Dependency | Follow a chain with two or three binding links, with an irrelevant binding before, inside or after the chain. Lengths four and five are held out. |
| Scope | Switch whether a closer same-name declaration remains in scope. Deeper scope layouts are held out. |
| Combination | Read a shadowed or restored binding whose value depends on a chain. A four-link chain is held out. |

Each pair requires different answers. Most pairs share the exact character inventory. Compact identifier retrieval changes the literal being retrieved. One scope layout moves the braces around the query while matching query index, query depth and both candidate declaration positions. In `{a=2;{a=5;}{?a;}}=`, the answer is `2`. In `{a=2;{a=5;{}?a;}}=`, it is `5`. The scope suite also includes a condition where the query index changes. Scope and combined pairs reverse which value is used by the inner binding, so a larger value does not reliably identify the inner binding.

Each family uses two deterministic global relabelings of the name alphabet, drawn from a seeded permutation. IDs and spelling distributions are recorded so results can be checked for name sensitivity. Each family has equal counts of targets 2, 3, 8, 9, 10 and 11. Negative results are covered by interpreter fixtures. The generated benchmark measures the specified nonnegative answer distribution. The manifest also records task, prompt length, training length, maximum and query depths, dependency hops, and binding distances. A dependency hop is one resolved name reference along the longest path from the query to a literal. Each direct binding distance is the character index of a query operand minus the character index of its binding's left-hand name. These descriptors support stratification, with only some combinations of length, depth and distance represented.

The split unit is a template family. Literal variants, both sides of each contrast, reversed shadow values and alpha-renamed variants stay together. The generator rejects any duplicate prompt or shared normalized skeleton across splits. The normalized skeleton replaces literals with a placeholder and maps names by first appearance, preserving repeated names, operators, and block structure. For each task, the seed shuffles six familiar template families into four training families, one calibration family and one familiar test family. The familiar test samples held-out families from the same template suite. The extrapolation test has reserved longer chain or deeper scope families. The seed belongs to the benchmark definition and should be fixed before model evaluation.

| Split, seed 17 | Families | Prompts | Contrast pairs | Prompt tokens | Training lengths ≤16 |
|---|---:|---:|---:|---:|---:|
| Train | 20 | 336 | 168 | 10–33 | 48 |
| Calibration | 5 | 84 | 42 | 10–31 | 24 |
| Familiar test | 5 | 84 | 42 | 12–30 | 12 |
| Structural extrapolation | 6 | 120 | 60 | 20–42 | 0 |

The training-length column counts rows whose prompt, answer and next-token EOS target fit a length-16 training sequence. The E08 character vocabulary includes syntax absent from the existing checkpoint vocabulary, so attaching a model also requires matching the vocabulary. The full corpus needs a longer context. Names and brackets continue to use their existing paths.

## Evaluation contract

The ordinary text model receives BOS and the serialized prompt only at prediction time. Corpus metadata, the normalized skeleton, AST, binding annotations and interpreter result are withheld from input. For exact accuracy, the scorer requires the canonical answer tokens followed immediately by EOS. The `complete(prefix_ids)` callback returns generated tokens including EOS, without the prefix. The evaluation harness must bound generation so missing EOS is scored as an incorrect answer.

The `next_logits(prefix_ids)` callback returns one finite logit per vocabulary token in manifest order. The scorer teacher-forces the preceding answer tokens and measures NLL in nats on the answer and EOS, excluding prompt tokens. It averages over scored target tokens, so two-digit answers contribute one more target than one-digit answers. Contrast-pair accuracy requires exact success on both rows. Report the two members together and retain layout and task breakdowns when aggregating. Alpha-renamed rows and contrast partners are related examples.

The reference baseline interprets lexical scopes. The textual lookup baseline uses the latest declaration of a name in textual execution order and ignores scope exit. Both perform the same integer operations. They return deterministic answers, so the baseline CLI reports exact and both-correct counts without assigning NLL. At seed 17 the reference baseline solves every contrast pair. Textual lookup solves 18/42 familiar pairs and 12/60 extrapolation pairs, with zero pairs solved in the scope-only and combined tasks. This checks the corpus design for #6 without training a transformer.
