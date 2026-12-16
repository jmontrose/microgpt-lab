# E06 bracket pilot protocol

This pilot asks whether a causal bracket-depth relation improves held-out next-closer prediction over ordinary positions and two attention-bias controls. It also tests how much of the task a supplied parser trace can already solve.

## Data and preflight

Every input is BOS, `b:`, a 12-character bracket prefix and `=`. The final delimiter is at zero-based position 15. Train at unmatched depth two. Evaluate fresh bracket assignments on familiar layouts, new layouts at depth two, and new layouts at depth four. Use two target distances from the delimiter, 3 and 5, equally often in every split. The distance is determined by one or two balanced pairs after the target opener.

- Familiar layouts have a nested two-pair leading decoy, enough serial balanced pairs between the first and second unmatched openers to fill the body, and a serial tail.
- Held-out depth-two layouts have a nested three-pair leading decoy and one middle pair at distance 3. At distance 5 they have the familiar leading decoy and middle pair with a nested two-pair tail.
- Depth-four layouts have the nested two-pair leading decoy, two unmatched openers, zero or one middle pair as needed to fill the body, two more unmatched openers and a nested tail.

For each layout, assign bracket types to free opener slots using a deterministic shuffle with seed 606. Use 96 type assignments per familiar layout for training and the next 12 for familiar evaluation. Use 12 assignments per held-out layout. Each assignment expands into three cyclic bracket relabelings and two contrast examples swapping the final two unmatched opener types. Each pair has identical token counts, length, depth trace, target distance and absolute delimiter position, with distinct correct answers. Keep every pair and its three relabelings together. Verify unique prompts, disjoint train/evaluation prompts, the target label with an independent stack parser, and identical per-split distance and answer counts.

Report a uniform closer baseline, the E09 first-adjacent-openers heuristic, a single delimiter-relative opener distance fitted by counting exact opener hits on the training set, breaking ties toward the nearer distance, a per-distance oracle that receives the correct distance, and lookup from the supplied depth trace. Before training, require the first-adjacent and fitted fixed-distance heuristics to complete at most 60% of pairs in each of the two held-out depth groups pooled across distances, and require the depth-trace lookup to complete every pair. The trace lookup takes the rightmost opener whose post-token depth equals the final prefix depth. Train and evaluate only after the checks pass. A non-opener at the fitted distance gives the uniform closer distribution. For other deterministic predictions assign probability 0.98 to the predicted closer and 0.01 each to the other closers for baseline NLL.

## Model and measurement

Use the E01 single-block GPT with learned absolute positions, two heads, width 8, context 16, the same initialization and Adam implementation and learning rate 0.01. All four variants have the same 1,648 trainable parameters. Add a fixed bias to each delimiter-query attention logit in each head, after scaling the dot product. Use the same attention operations across arms.

| Arm | Bias on a key |
| --- | --- |
| Ordinary | Zero |
| Distance | Negative delimiter-relative distance divided by four |
| Depth | Negative absolute difference between key depth and delimiter depth |
| Shuffled depth | The same depth biases permuted over keys with a separate RNG |

Depth is the number of cumulative opens minus closes after the current input token, with zero for the initial markers and the current depth at the delimiter. Derive it exclusively from the observed prefix. All arms receive ordinary absolute positions. The shuffled arm preserves each row's exact bias multiset while breaking the correspondence with key tokens. Draw an independent shuffle nonce per update and hold the evaluation nonce fixed across arms, checkpoints and both members of each contrast pair. The one fixed distance slope provides a comparison at a specified scale. It need not match the depth bias distribution.

Train the delimiter-only next-token loss over the full vocabulary, without feeding the target token or scoring EOS. Only the delimiter query contributes to loss, so compute it against keys and values from all 16 inputs and omit unused earlier queries. Sample with replacement using `Random(seed + 1)`, independently of `Random(seed + 100)` for shuffle nonces. Use identical training streams for seeds 1, 2 and 3 across arms. Save measurements at 400 and 6,400 updates along each trajectory. Each update processes 16 input tokens and scores one target. E09 used the same update counts with an autoregressive loss over multiple targets per example. The pilot changes the data and loss so cross-experiment comparisons are descriptive.

Report full-vocabulary argmax next-closer accuracy, NLL in nats and contrast-pair success for every seed, checkpoint, layout, depth and target distance. The primary comparison pools the two depths' novel layouts with equal cell weight at 6,400 updates. Report both depths separately and both checkpoint budgets even if the pooled result is negative. Treat the three seeds descriptively. Do not select a checkpoint, tune hyperparameters, or revise layouts based on held-out results.

The depth trace can identify the relevant opener when combined with token identity and causal order. Any gain measures the utility of parser-provided information in this attention setup. The parser-only control quantifies the extent to which this task can be solved directly with the same trace. A per-distance oracle also recovers the target on this corpus by construction.
