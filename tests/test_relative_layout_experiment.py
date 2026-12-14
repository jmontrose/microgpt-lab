from collections import Counter
from itertools import chain
import math
import unittest

from baseline import VOCAB
from bracket_calibration import CLOSE
from next_closer_experiment import score_pairs
from relative_layout_experiment import LAYOUTS, heuristic_logits, splits


class RelativeLayoutTests(unittest.TestCase):
    def test_layouts_match_depth_length_and_distance(self):
        train, calibration, test = splits()
        self.assertEqual(len(train), 324)
        self.assertEqual(sum(2 * len(rows) for rows in calibration.values()), 54)
        self.assertEqual({layout for layout, (_, seen) in LAYOUTS.items() if seen},
                         set(calibration))
        partitions = [train]
        for cells in (calibration, test):
            partitions.append(list(chain.from_iterable(pair for rows in cells.values()
                                                      for pair in rows)))
        prompts = [prompt for rows in partitions for prompt, _ in rows]
        self.assertEqual(len(prompts), len(set(prompts)))
        self.assertTrue(all(len(prompt) == 11 for prompt in prompts))
        for layout, pairs in test.items():
            self.assertEqual(len(pairs), 18)
            tail, _ = LAYOUTS[layout]
            for (left, a), (right, b) in pairs:
                self.assertEqual(Counter(left), Counter(right))
                self.assertNotEqual(a, b)
                for prompt, answer in ((left, a), (right, b)):
                    stack = []
                    for index, token in enumerate(prompt[2:-1], 2):
                        if token in CLOSE:
                            stack.append((index, CLOSE[token]))
                        else:
                            self.assertEqual(token, stack.pop()[1])
                    self.assertEqual(len(stack), 2)
                    self.assertEqual(stack[-1], (len(prompt) - len(tail) - 2, answer))
                    actual_tail = prompt[-len(tail)-1:-1]
                    self.assertEqual(''.join('(' if token in CLOSE else ')'
                                             for token in actual_tail), tail)

    def test_same_distractor_types_cross_layouts(self):
        _, _, test = splits()
        reference = [Counter(left[0]) for left, _ in test['serial_one']]
        for pairs in test.values():
            self.assertEqual([Counter(left[0]) for left, _ in pairs], reference)

    def test_heuristic_accuracy_and_probability(self):
        _, _, test = splits()
        for layout, pairs in test.items():
            for limit in (2, None):
                scores = score_pairs(pairs, lambda prompt: heuristic_logits(prompt, limit))
                supported = layout in ('serial_one', 'serial_two') or (
                    layout == 'serial_three' and limit is None)
                self.assertEqual(scores['both_correct'], 18 if supported else 0)
                self.assertTrue(math.isfinite(scores['next_closer_nll_sum']))
                for prompt, _ in pairs[0]:
                    logits = heuristic_logits(prompt, limit)
                    self.assertEqual(len(logits), len(VOCAB))
                    self.assertAlmostEqual(sum(map(math.exp, logits)), 1.0)
