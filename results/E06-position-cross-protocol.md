# E06 diagnostic crossing scope depth and absolute position IDs

The declaration-binding experiment changed scope depth and position together. The depth-three wrapper moved the query and inner declarations one token earlier. This diagnostic crosses the two factors on the same trained models and programs.

## Intervention

Replay all 12 declaration-binding trajectories from E06 with the same 1,896 trainable parameters, data, training positions, optimizer, nonce streams and seeds. Evaluate the same visibility contrast pairs at 400 and 6,400 updates. Each update processes 47 input tokens and scores one digit. Verify the train stream hashes and all native-position cells against the archived results. The experiment fails if native measurements differ, including exact NLL sums.

Evaluate every prompt twice. In the early position condition, the query name uses position ID 40, counting BOS at zero. In the late condition it uses ID 41. In either condition use the corresponding early or late IDs for each character of the six non-root declarations and the query statement. The root declarations already align across depths. All punctuation outside those statements, including the braces and final delimiter, retains its native ID. The token stream, attention order, query scope, visibility, target, scope-bias distribution and lexical distances stay fixed for the two evaluations of a given prompt. Distance and shuffled scope use the existing lexical distances and paired nonces.

| Query depth | Early IDs | Late IDs |
| --- | --- | --- |
| Two | Move statement lookups one position earlier | Native |
| Three | Native | Move statement lookups one position later |

The intervention can reuse a position ID or leave an unused ID at a statement boundary. This lets the test change statement embeddings while holding brace embeddings fixed. It tests the positional table under a counterfactual lookup. It does not move source tokens or change the E08 grammar. Across depths, the wrapper and the associated brace positions still differ.

## Checks and measurement

Run the original interpreter and textual baselines through the unchanged corpus preflight. Verify that the two contrast members get the same position map. Within each boundary layout, distance and visibility condition, verify that the two depths use identical token and position-ID pairs for the changed statements at a given early or late setting. The root declarations, BOS and delimiter keep their native IDs, and all IDs stay in the 47-entry table.

Report accuracy, NLL and pair success by depth, position condition, boundary layout, nearest-declaration distance, checkpoint and seed. Include accuracy separated by visibility. The primary analysis at 6,400 updates compares the scope model across the four depth/position combinations, pooling the two layouts and two distances with equal weights. Report ordinary, distance and shuffled scope as controls, with separate breakdowns at both checkpoints.

Assess how much of the native depth gap remains at matched position IDs, how sensitive depth two is to the early IDs, and whether late IDs rescue depth three. A persistent gap can reflect the wrapper, brace positions or the changed scope features. A recovery with the late IDs supports dependence on the learned declaration and query positions. Neither outcome identifies a complete lexical-binding mechanism. Do not tune the remapping or training based on held-out results.
