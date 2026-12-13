import math
import unittest
from baseline import GPT, VOCAB
from bracket_calibration import examples, measure, select_budget, splits, train_curve


class BracketTests(unittest.TestCase):
    def test_split_isolation_and_depth(self):
        groups = splits()
        self.assertEqual(groups, splits())
        self.assertEqual([len(g) for g in groups], [27, 5, 7, 81])
        for i, group in enumerate(groups):
            self.assertEqual(len(set(group)), len(group))
            for other in groups[i+1:]:
                self.assertFalse(set(group) & set(other))
        self.assertTrue(all(len(answer) <= 3 for _, answer in groups[0]))
        self.assertTrue(all(len(answer) == 4 for _, answer in groups[3]))
        self.assertIn(('b:([{=', '}])'), examples(3))

    def test_answer_loss_includes_eos_not_prompt(self):
        model = GPT(width=4, heads=2)
        for p in model.parameters:
            p.data = 0
        result = measure(model, [('b:([=', '])')])
        self.assertEqual(result['answer_tokens'], 3)
        self.assertAlmostEqual(result['answer_nll'], math.log(len(VOCAB)))
        self.assertEqual(result['correct'], 0)

    def test_calibration_budget_selection(self):
        curves = [[{'steps': 100, 'correct': 1, 'answer_nll': 0.1},
                   {'steps': 200, 'correct': 2, 'answer_nll': 0.4},
                   {'steps': 400, 'correct': 2, 'answer_nll': 0.4}]]
        self.assertEqual(select_budget(curves), 200)
        curves[0][2]['answer_nll'] = 0.3
        self.assertEqual(select_budget(curves), 400)

    def test_deterministic_smoke(self):
        a, b = train_curve(1, (1, 2)), train_curve(1, (1, 2))
        self.assertEqual(a, b)
        self.assertGreater(a[0][1]['training_tokens'], a[0][0]['training_tokens'])


if __name__ == '__main__':
    unittest.main()
