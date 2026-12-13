from collections import Counter
from itertools import chain, combinations
import math
import unittest
from unittest.mock import patch

from baseline import EOS, VOCAB, Value, encode
from bracket_calibration import CLOSE
from next_closer_experiment import (delimiter_logits, measure, splits,
                                    train_configuration)
from position_experiment import MODES, PositionGPT


class NextCloserTests(unittest.TestCase):
    def test_split_isolation_and_matching(self):
        train, calibration, tests = splits()
        partitions = [train] + [list(chain.from_iterable(pairs))
                                for pairs in chain(calibration.values(), tests.values())]
        self.assertEqual(list(map(len, partitions)), [216, 18, 18, 36, 36, 36, 36])
        for rows in partitions:
            self.assertEqual(len({p for p, _ in rows}), len(rows))
            self.assertEqual(Counter(a for _, a in rows),
                             dict.fromkeys(CLOSE.values(), len(rows) // 3))
        for left, right in combinations(partitions, 2):
            self.assertTrue({p for p, _ in left}.isdisjoint(p for p, _ in right))
        for (depth, suffix), pairs in tests.items():
            for ((left, a), (right, b)) in pairs:
                self.assertEqual(Counter(left), Counter(right))
                self.assertEqual(left[-2 * suffix - 1:], right[-2 * suffix - 1:])
                self.assertNotEqual(a, b)
                self.assertEqual(a, CLOSE[left[-2 * suffix - 2]])
                for prompt, answer in ((left, a), (right, b)):
                    self.assertEqual(self.parse(prompt, answer), depth)
        for prompt, answer in chain.from_iterable(partitions[:3]):
            self.assertEqual(self.parse(prompt, answer), 2)

    def parse(self, prompt, answer):
        self.assertEqual(len(prompt), 11)
        self.assertTrue(prompt.startswith('b:') and prompt.endswith('='))
        stack = []
        for token in prompt[2:-1]:
            if token in CLOSE:
                stack.append(token)
            else:
                self.assertEqual(token, CLOSE[stack.pop()])
        self.assertEqual(answer, CLOSE[stack[-1]])
        return len(stack)

    def test_measure_uses_only_delimiter_logits_and_full_vocab(self):
        _, _, tests = splits()
        pairs = tests[2, 1][:1]
        model = PositionGPT(1, 'absolute', offset=2)
        positions = []

        def scripted(token, pos, keys, values):
            positions.append((VOCAB[token], pos + model.offset))
            logits = [Value(0)] * len(VOCAB)
            logits[EOS] = Value(5)
            return logits

        with patch.object(model, 'forward', scripted):
            scores = measure(model, pairs)
        self.assertEqual(positions[11::12], [('=', 13)] * 2)
        self.assertEqual(len(positions), 24)
        self.assertEqual(scores['correct'], 0)
        self.assertEqual(scores['both_correct'], 0)
        self.assertAlmostEqual(scores['next_closer_nll_sum'] / 2,
                               math.log(math.exp(5) + len(VOCAB) - 1))

    def test_no_position_has_same_logits_on_swapped_prompts(self):
        _, _, tests = splits()
        (left, _), (right, _) = tests[4, 2][0]
        model = PositionGPT(2, 'none')
        for a, b in zip(delimiter_logits(model, left), delimiter_logits(model, right)):
            self.assertAlmostEqual(a, b, delta=1e-12)

    def test_training_stream_matches_and_targets_fit(self):
        calls = []

        def record(model, example):
            prompt, answer = example
            last_position = len(prompt + answer) + model.offset
            self.assertLess(last_position, model.context)
            calls.append((example, model.offset))
            return 0.0, len(encode(prompt + answer)) + 1

        streams = []
        for mode in MODES:
            for shifted in (False, True):
                calls.clear()
                with patch.object(PositionGPT, 'train', record), patch(
                        'next_closer_experiment.measure_suffixes', return_value={}):
                    row = train_configuration((12, 3, mode, shifted))
                self.assertEqual(row['training_tokens'], 12 * 13)
                streams.append(calls[:])
        self.assertTrue(all([ex for ex, _ in s] == [ex for ex, _ in streams[0]]
                            for s in streams))
        self.assertEqual(streams[1], streams[3])
        self.assertEqual(streams[1], streams[5])
        self.assertTrue(all(offset == 0 for s in streams[::2] for _, offset in s))
        self.assertEqual({offset for _, offset in streams[1]}, {0, 1, 2})
