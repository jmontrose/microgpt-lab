import unittest

from scope_binding_experiment import ARMS, ScopeGPT, splits
from scope_position_experiment import (
    NATIVE, QUERY_SLOTS, geometry_checks, position_ids, statement_positions,
)


class ScopePositionTests(unittest.TestCase):
    def test_position_sets_cross_depth_for_every_assignment(self):
        _, evaluation = splits()
        geometry_checks(evaluation)
        self.assertEqual(QUERY_SLOTS, {'early': 40, 'late': 41})

    def test_native_positions_preserve_logits_in_every_arm(self):
        _, evaluation = splits()
        for (_, depth, _), pairs in evaluation.items():
            prompt, _ = pairs[0][0]
            for arm in ARMS:
                model = ScopeGPT(1, arm)
                implicit = model.answer_logits(prompt, 612)
                explicit = model.answer_logits(prompt, 612, position_ids(prompt, NATIVE[depth]))
                self.assertEqual([v.data for v in implicit], [v.data for v in explicit])

    def test_shift_changes_only_statement_position_lookups(self):
        _, evaluation = splits()
        prompt, _ = evaluation[0, 3, 19][0][0]
        early = position_ids(prompt, 'early')
        late = position_ids(prompt, 'late')
        shifted = statement_positions(prompt)
        self.assertEqual([i for i, (a, b) in enumerate(zip(early, late)) if a != b], shifted)
        self.assertTrue(all(late[i] == early[i] + 1 for i in shifted))
        self.assertTrue(all(prompt[i - 1] not in '{}' for i in shifted))
        self.assertEqual(early[-1], late[-1])
        model = ScopeGPT(1, 'scope')
        before = [v.data for v in model.answer_logits(prompt, 0, early)]
        after = [v.data for v in model.answer_logits(prompt, 0, late)]
        self.assertNotEqual(before, after)
        with self.assertRaises(ValueError):
            model.answer_logits(prompt, 0, late[:-1])
