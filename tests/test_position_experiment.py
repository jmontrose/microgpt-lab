import itertools
import math
import random
import unittest
from unittest.mock import patch

from baseline import BOS, GPT, VOCAB, Value, encode
from bracket_calibration import examples, measure, splits
from position_experiment import MODES, PositionGPT, rotate, run


class PositionTests(unittest.TestCase):
    def test_absolute_matches_baseline(self):
        baseline, absolute = GPT(2), PositionGPT(2, 'absolute')
        for example in splits()[0][:5]:
            self.assertEqual(baseline.train(example), absolute.train(example))
        self.assertEqual([p.data for p in baseline.parameters],
                         [p.data for p in absolute.parameters])
        self.assertEqual(measure(baseline, splits()[2]),
                         measure(absolute, splits()[2]))

    def test_common_shift_preserves_logits_and_completion(self):
        prompt, answer = examples(3)[13]
        ids = [BOS] + encode(prompt + answer)
        for mode in ('rope', 'none'):
            model = PositionGPT(2, mode)
            model.generation_limit = model.context - 2
            outputs = []
            for offset in (0, 2):
                model.offset = offset
                keys, values = [], []
                logits = [v.data for pos, token in enumerate(ids)
                          for v in model.forward(token, pos, keys, values)]
                outputs.append((logits, model.complete(prompt)))
            for left, right in zip(outputs[0][0], outputs[1][0]):
                self.assertAlmostEqual(left, right, delta=1e-12)
            self.assertEqual(outputs[0][1], outputs[1][1])

    def test_rotation_axes(self):
        actual = rotate([1.0, 0.0, 0.0, 1.0], 1)
        expected = [math.cos(1), math.sin(1), -math.sin(.01), math.cos(.01)]
        for value, target in zip(actual, expected):
            self.assertAlmostEqual(value, target, delta=1e-12)

    def test_rope_gradient_through_query_and_cached_key(self):
        model = PositionGPT(1, 'rope', offset=2)
        example = examples(2)[4]
        loss, _ = model.loss(example)
        loss.backward()
        for matrix in ('q', 'k'):
            for head in range(model.heads):
                row = head * (model.width // model.heads)
                p = model.w[matrix][row][0]
                original, gradient = p.data, p.grad
                epsilon = 1e-5
                p.data = original + epsilon
                plus = model.loss(example)[0].data
                p.data = original - epsilon
                minus = model.loss(example)[0].data
                p.data = original
                self.assertGreater(abs(gradient), 1e-6)
                self.assertAlmostEqual(gradient, (plus - minus) / (2 * epsilon),
                                       delta=1e-8)

    def test_shared_initialization(self):
        for seed in (1, 2, 3):
            absolute = PositionGPT(seed, 'absolute')
            for mode in ('rope', 'none'):
                model = PositionGPT(seed, mode)
                self.assertEqual(model.w.keys(), absolute.w.keys() - {'position'})
                for name, matrix in model.w.items():
                    self.assertEqual([[p.data for p in row] for row in matrix],
                                     [[p.data for p in row] for row in absolute.w[name]])
                self.assertEqual(len(model.parameters), 1520)

    def test_training_stream_matched_across_configurations(self):
        calls = []

        def record(model, example):
            calls.append((model, example, model.offset))
            return 0.0, len(''.join(example)) + 1

        steps = 12
        train = splits()[0]
        for seed in (1, 2, 3):
            calls.clear()
            with patch.object(PositionGPT, 'train', record), patch(
                    'position_experiment.measure', return_value={}):
                run(steps, [seed])
            rng = random.Random(seed + 1)
            expected = [rng.choice(train) for _ in range(steps)]
            shift_rng = random.Random(seed + 100)
            shifts = [shift_rng.randrange(3) for _ in range(steps)]
            self.assertEqual(len(calls), steps * 6)
            for index, (mode, shifted) in enumerate(itertools.product(MODES, (False, True))):
                batch = calls[index * steps:(index + 1) * steps]
                self.assertEqual([model.mode for model, _, _ in batch], [mode] * steps)
                self.assertEqual([example for _, example, _ in batch], expected)
                self.assertEqual([shift for _, _, shift in batch],
                                 shifts if shifted else [0] * steps)

    def test_position_and_generation_bounds(self):
        for mode in MODES:
            model = PositionGPT(1, mode, offset=2)
            keys, values = [], []
            limit = model.context - 2
            for pos in range(limit):
                model.forward(BOS, pos, keys, values)
            with self.assertRaisesRegex(ValueError, 'shifted position'):
                model.forward(BOS, limit, keys, values)
            self.assertEqual((len(keys), len(values)), (limit, limit))
            with self.assertRaisesRegex(ValueError, 'prompt exceeds'):
                model.complete('b' * limit)
            with self.assertRaisesRegex(ValueError, 'causal cache'):
                model.forward(BOS, 1, [], [])
            model.offset = -1
            with self.assertRaisesRegex(ValueError, 'shifted position'):
                model.forward(BOS, 0, [], [])

            # Force a non-EOS prediction and count the available forward steps.
            for offset in (0, 2):
                model.offset = offset
                model.generation_limit = limit
                original = model.forward

                def non_eos(token, pos, keys, values):
                    original(token, pos, keys, values)
                    return [Value(-i) for i in range(len(VOCAB))]

                with patch.object(model, 'forward', side_effect=non_eos) as forward:
                    self.assertIsNone(model.complete('b:('))
                    self.assertEqual(forward.call_count, limit)

    def test_dataset_isolation_and_fit(self):
        train, calibration, familiar, depth4 = splits()
        for left, right in itertools.combinations(splits(), 2):
            self.assertTrue({p for p, _ in left}.isdisjoint(p for p, _ in right))
        self.assertEqual(depth4, examples(4))
        context = PositionGPT(1, 'absolute').context
        for rows, max_shift in ((train, 2), (calibration, 0),
                                (familiar, 2), (depth4, 0)):
            self.assertTrue(all(len(prompt + answer) + 1 + max_shift <= context
                                for prompt, answer in rows))


if __name__ == '__main__':
    unittest.main()
