import unittest
from attention_probe import attention, cache_elements, dot, kv_head, rope


class AttentionTests(unittest.TestCase):
    def test_rope_relative_shift(self):
        q = [0.8, 0.2, -0.3, 0.6]
        k = [0.9, 0.4, -0.2, 0.5]
        score = dot(rope(q, 3), rope(k, 1))
        self.assertAlmostEqual(score, dot(rope(q, 103), rope(k, 101)), places=12)
        self.assertNotAlmostEqual(score, dot(rope(q, 4), rope(k, 1)))

    def test_rotation_preserves_norm(self):
        q = [1, 2, 3, 4]
        self.assertAlmostEqual(dot(q, q), dot(rope(q, 42), rope(q, 42)))

    def test_attention_weighted_sum(self):
        output, weights = attention([1, 0], [[1, 0], [0, 1]], [[2, 0], [0, 3]])
        self.assertAlmostEqual(sum(weights), 1)
        self.assertGreater(weights[0], weights[1])
        self.assertAlmostEqual(output[0], 2 * weights[0])
        self.assertAlmostEqual(output[1], 3 * weights[1])

    def test_grouped_mapping(self):
        self.assertEqual([kv_head(i, 4, 2) for i in range(4)], [0, 0, 1, 1])
        self.assertEqual([kv_head(i, 4, 1) for i in range(4)], [0] * 4)
        self.assertEqual(cache_elements(1, 1, 4, 4), 32)
        self.assertEqual(cache_elements(1, 1, 1, 4), 8)
        with self.assertRaises(ValueError):
            kv_head(0, 4, 3)


if __name__ == '__main__':
    unittest.main()
