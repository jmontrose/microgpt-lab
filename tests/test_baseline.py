import unittest
from baseline import BOS, GPT, Value, datasets, encode, evaluate


class BaselineTests(unittest.TestCase):
    def test_shared_ancestor(self):
        a, b = Value(2), Value(3)
        (a*b+a).backward()
        self.assertEqual((a.grad, b.grad), (4, 2))

    def test_gradient_check(self):
        model = GPT(seed=3, width=4, heads=2)
        example = ('a:1+2=', '3')
        loss, _ = model.loss(example)
        loss.backward()
        eps = 1e-5
        for name, matrix in model.w.items():
            p = max((p for row in matrix for p in row), key=lambda p: abs(p.grad))
            self.assertGreater(abs(p.grad), 1e-9, name)
            original, analytical = p.data, p.grad
            p.data = original + eps
            plus = model.loss(example)[0].data
            p.data = original - eps
            minus = model.loss(example)[0].data
            p.data = original
            self.assertAlmostEqual(analytical, (plus-minus)/(2*eps), places=5, msg=name)

    def test_splits(self):
        data = datasets(17)
        self.assertEqual(data, datasets(17))
        for task in data['train']:
            a, b, c = (set(data[s][task]) for s in data)
            self.assertFalse(a & b or b & c or a & c)
            self.assertTrue(a and b and c)

    def test_causal_prefix(self):
        model = GPT(width=4, heads=2)
        def prefix_logits(s):
            keys, values = [], []
            outputs = []
            for i, t in enumerate([BOS]+encode(s)):
                outputs.append([v.data for v in model.forward(t, i, keys, values)])
            return outputs
        self.assertEqual(prefix_logits('a:1'), prefix_logits('a:1+2=3')[:4])

    def test_repeatable_training_and_loss_reduction(self):
        a, b = GPT(width=4, heads=2), GPT(width=4, heads=2)
        example = ('b:([=', '])')
        initial = a.loss(example)[0].data
        for _ in range(12):
            self.assertEqual(a.train(example), b.train(example))
        self.assertEqual([p.data for p in a.parameters], [p.data for p in b.parameters])
        self.assertLess(a.loss(example)[0].data, initial)

    def test_evaluation_does_not_change_weights(self):
        model = GPT(width=4, heads=2)
        initial = [p.data for p in model.parameters]
        results = evaluate(model, {'brackets': [('b:([=', '])')]})
        self.assertEqual(results['brackets']['examples'], 1)
        self.assertEqual(initial, [p.data for p in model.parameters])


if __name__ == '__main__':
    unittest.main()
