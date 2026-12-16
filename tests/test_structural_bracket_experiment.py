import unittest

from baseline import BOS, GPT, encode
from next_closer_experiment import delimiter_logits
from structural_bracket_experiment import (
    ARMS, StructuralGPT, biases, preflight, splits, training_stream,
)


class StructuralBracketTests(unittest.TestCase):
    def test_disjoint_balanced_contrasts_and_preflight(self):
        train, evaluation = splits()
        self.assertEqual(len(train), 1152 // 2)
        self.assertEqual(len(evaluation), 6)
        self.assertTrue(all(len(pairs) == 36 for pairs in evaluation.values()))
        checks = preflight(train, evaluation)
        self.assertIn(checks['fitted_distance'], (3, 5))

    def test_ordinary_matches_reference_and_all_parameters_are_matched(self):
        _, evaluation = splits()
        prompt, _ = next(iter(evaluation.values()))[0][0]
        baseline = GPT(seed=2)
        reference = [v.data for v in baseline.parameters]
        for arm in ARMS:
            model = StructuralGPT(2, arm)
            self.assertEqual([v.data for v in model.parameters], reference)
        ordinary = StructuralGPT(2, 'ordinary')
        self.assertEqual([v.data for v in ordinary.answer_logits(prompt, 0)],
                         delimiter_logits(baseline, prompt))
        with self.assertRaises(ValueError):
            ordinary.answer_logits(prompt + '=', 0)

    def test_depth_trace_is_identical_in_pair_and_shuffle_preserves_multiset(self):
        _, evaluation = splits()
        for pairs in evaluation.values():
            for (first, _), (second, _) in pairs:
                a, b = [BOS] + encode(first), [BOS] + encode(second)
                depth = biases('depth', a, 0)
                shuffled = biases('shuffled_depth', a, 42)
                self.assertEqual(depth, biases('depth', b, 0))
                self.assertEqual(shuffled, biases('shuffled_depth', b, 42))
                self.assertCountEqual(shuffled, depth)
        self.assertNotEqual(depth, shuffled)

    def test_depth_loss_gradient_and_target_budget(self):
        train, _ = splits()
        model = StructuralGPT(1, 'depth')
        example = train[0][0], 0
        loss, count = model.loss(example)
        self.assertEqual(count, 1)
        loss.backward()
        param = max(model.w['k'][0], key=lambda p: abs(p.grad))
        self.assertGreater(abs(param.grad), 1e-6)
        start, eps = param.data, 1e-5
        param.data = start + eps
        high, _ = model.loss(example)
        param.data = start - eps
        low, _ = model.loss(example)
        param.data = start
        self.assertAlmostEqual(param.grad, (high.data - low.data) / (2 * eps), places=7)

    def test_training_stream_prefix_and_seed(self):
        self.assertEqual(training_stream(100, 3, 8), training_stream(100, 3, 12)[:8])
        self.assertNotEqual(training_stream(100, 3, 8), training_stream(100, 2, 8))
