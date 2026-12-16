import unittest

from baseline import BOS, GPT, VOCAB, encode
from scope_binding_experiment import (
    ARMS, CONTEXT, MARKERS, ScopeGPT, input_bias, preflight, scope_trace, splits,
)
from tiny_lang import DIGITS, NAMES, interpret, parse


class ScopeBindingTests(unittest.TestCase):
    def test_factorial_corpus_and_baselines(self):
        train, evaluation = splits()
        self.assertEqual(len(train), 2400)
        self.assertEqual(len(evaluation), 8)
        self.assertTrue(all(len(pairs) == 60 for pairs in evaluation.values()))
        rows = preflight(train, evaluation)['cells']
        self.assertEqual(len(rows), 40)
        for row in rows:
            if row['baseline'] == 'nearest_declaration':
                self.assertEqual((row['hidden_correct'], row['visible_correct']), (0, 60))

    def test_scope_bias_is_independent_of_names_and_literals(self):
        _, evaluation = splits()
        pair = evaluation[0, 2, 15][0]
        permutation = str.maketrans(NAMES + DIGITS, NAMES[::-1] + DIGITS[::-1])
        for prompt, _ in pair:
            self.assertEqual(scope_trace(prompt), scope_trace(prompt.translate(permutation)))
            self.assertEqual(input_bias('scope', prompt, 0),
                             input_bias('scope', prompt.translate(permutation), 0))
            self.assertCountEqual(input_bias('scope', prompt, 0),
                                  input_bias('shuffled_scope', prompt, 51))
        self.assertNotEqual(input_bias('scope', pair[0][0], 0),
                            input_bias('scope', pair[1][0], 0))

    def test_two_active_same_name_declarations_even_when_nearest_hidden(self):
        _, evaluation = splits()
        for (boundary_slot, depth, distance), pairs in evaluation.items():
            for visible, (prompt, answer) in enumerate(pairs[0]):
                owners, active, query = scope_trace(prompt)
                name = prompt[query - 1]
                declarations = [i for i in range(1, len(prompt))
                                if prompt[i - 1:i + 1] == name + '=']
                related = [i for i in declarations if owners[i] == active[:len(owners[i])]]
                self.assertEqual(len(related), 2 + visible)
                self.assertEqual(query - declarations[-1], distance)
                result = interpret(parse(prompt))
                self.assertEqual((result.query_depth, str(result.value)), (depth, answer))

    def test_shared_model_and_reference_logits(self):
        _, evaluation = splits()
        prompt, _ = evaluation[0, 3, 19][0][0]
        reference = GPT(seed=2, context=CONTEXT)
        params = [p.data for p in reference.parameters]
        for arm in ARMS:
            model = ScopeGPT(2, arm)
            self.assertEqual([p.data for p in model.parameters], params)
        keys, values = [], []
        for pos, token in enumerate([BOS] + encode(prompt.translate(MARKERS))):
            logits = reference.forward(token, pos, keys, values)
        self.assertEqual(len(logits), len(VOCAB))
        self.assertEqual([v.data for v in logits],
                         [v.data for v in ScopeGPT(2, 'ordinary').answer_logits(prompt, 5)])

    def test_scope_loss_has_one_target_and_correct_gradient(self):
        _, evaluation = splits()
        example = evaluation[0, 2, 15][0][0], 0
        model = ScopeGPT(1, 'scope')
        loss, count = model.loss(example)
        self.assertEqual(count, 1)
        loss.backward()
        param = max(model.w['k'][0], key=lambda p: abs(p.grad))
        self.assertGreater(abs(param.grad), 1e-6)
        original, delta = param.data, 1e-5
        param.data = original + delta
        high, _ = model.loss(example)
        param.data = original - delta
        low, _ = model.loss(example)
        param.data = original
        self.assertAlmostEqual(param.grad, (high.data - low.data) / (2 * delta), places=7)
