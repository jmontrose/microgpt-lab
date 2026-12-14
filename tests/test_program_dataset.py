from collections import Counter
import itertools
import json
import math
import subprocess
import sys
import unittest

from program_dataset import baselines, generate, manifest, measure
from tiny_lang import BOS, EOS, VOCAB, encode, interpret, parse, serialize, skeleton


class TinyLanguageTests(unittest.TestCase):
    def test_hand_checked_programs(self):
        fixtures = {
            '{?0;}=': 0,
            '{a=2;?a;}=': 2,
            '{a=12;b=a-3;?b+2;}=': 11,
            '{?1-99;}=': -98,
            '{a=99;b=a+a;?b+b;}=': 396,
            '{a=2;{a=5;?a;}}=': 5,
            '{a=2;{a=5;}?a;}=': 2,
            '{a=2;{a=a+5;?a;}}=': 7,
            '{a=2;{a=5;b=a;}?a;}=': 2,
            '{a=2;?a;{a=5;}}=': 2,
        }
        for prompt, answer in fixtures.items():
            with self.subTest(prompt=prompt):
                parsed = parse(prompt)
                self.assertEqual(serialize(parsed), prompt)
                self.assertEqual(interpret(parsed).value, answer)

    def test_scope_and_textual_lookup_disagree_on_matched_contrast(self):
        outside = '{a=2;{a=5;}{?a;}}='
        inside = '{a=2;{a=5;{}?a;}}='
        self.assertEqual(Counter(outside), Counter(inside))
        self.assertEqual(outside.index('?'), inside.index('?'))
        self.assertEqual(interpret(parse(outside)).query_depth,
                         interpret(parse(inside)).query_depth)
        self.assertEqual([interpret(parse(p)).value for p in (outside, inside)], [2, 5])
        self.assertEqual([interpret(parse(p), textual=True).value
                          for p in (outside, inside)], [5, 5])

    def test_invalid_syntax_and_programs(self):
        syntax = ('{?01;}=', '{?100;}=', '{?1+2+3;}=', '{?1;}=x',
                  '{ ?1;}=', '{?x;}=', '{{{{{{?1;}}}}}}=', '{' + '{}' * 48 + '?1;}=')
        for prompt in syntax:
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                parse(prompt)
        semantics = ('{?a;}=', '{{b=2;}?b;}=', '{a=1;a=2;?a;}=', '{}=', '{?1;?2;}=')
        for prompt in semantics:
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                interpret(parse(prompt))

    def test_normalization_and_dependency_metadata(self):
        self.assertEqual(skeleton('{a=2;b=a+1;?b;}='),
                         skeleton('{e=12;c=e+7;?c;}='))
        self.assertNotEqual(skeleton('{a=2;b=a+1;?b;}='),
                            skeleton('{a=2;b=a+1;?a;}='))
        result = interpret(parse('{a=2;b=a+1;?b;}='))
        self.assertEqual((result.dependency_hops, result.binding_distances), (2, (7,)))


class ProgramDatasetTests(unittest.TestCase):
    def test_splits_are_deterministic_balanced_and_disjoint(self):
        corpus = generate()
        self.assertEqual(corpus, generate())
        self.assertNotEqual(corpus, generate(18))
        self.assertEqual([len(rows) for rows in corpus.values()], [336, 84, 84, 120])
        for rows in corpus.values():
            self.assertEqual(set(Counter(r['answer'] for r in rows).values()), {len(rows) // 6})
            pairs = {}
            for row in rows:
                pairs.setdefault(row['pair'], []).append(row)
                self.assertEqual(str(interpret(parse(row['prompt'])).value), row['answer'])
            for left, right in pairs.values():
                self.assertNotEqual(left['answer'], right['answer'])
                self.assertEqual(left['family'], right['family'])
                if left['task'] != 'retrieval':
                    self.assertEqual(Counter(left['prompt']), Counter(right['prompt']))
            alpha = Counter((r['family'], r['skeleton'], r['answer'], r['alpha_variant'])
                            for r in rows)
            self.assertTrue(all(alpha[family, shape, answer, 1 - rotation] == count
                                for (family, shape, answer, rotation), count in alpha.items()))
        for left, right in itertools.combinations(corpus.values(), 2):
            for key in ('prompt', 'skeleton', 'family', 'pair'):
                self.assertTrue({r[key] for r in left}.isdisjoint(r[key] for r in right))
        self.assertLessEqual(max(r['max_depth'] for r in corpus['train']), 2)
        for split in ('train', 'calibration', 'familiar'):
            self.assertTrue(any(r['training_tokens'] <= 16 for r in corpus[split]))
        for row in corpus['extrapolation']:
            if row['task'] == 'scope':
                self.assertGreaterEqual(row['max_depth'], 3)
            else:
                self.assertGreaterEqual(row['dependency_hops'], 4)

    def test_fixed_query_scope_pairs_and_baseline(self):
        corpus = generate()
        fixed = 0
        for rows in corpus.values():
            pairs = {}
            for row in rows:
                if row['task'] == 'scope':
                    pairs.setdefault(row['pair'], []).append(row)
            for left, right in pairs.values():
                self.assertEqual(Counter(left['prompt']), Counter(right['prompt']))
                if left['query_index'] == right['query_index']:
                    self.assertEqual(left['query_depth'], right['query_depth'])
                    fixed += 1
        self.assertGreater(fixed, 0)
        scores = baselines(corpus)
        for split, result in scores.items():
            self.assertEqual(result['interpreter']['correct'], len(corpus[split]))
            for task in ('scope', 'combination'):
                self.assertEqual(result['textual_lookup']['by_task'][task]['both_correct'], 0)

    def test_scoring_includes_eos_and_multitoken_answers(self):
        rows = [{'prompt': '{?2;}=', 'answer': '2', 'pair': 'p'},
                {'prompt': '{?10;}=', 'answer': '10', 'pair': 'p'}]
        prompts = {tuple([BOS] + encode(r['prompt'])): encode(r['answer']) for r in rows}
        calls = []

        def complete(tokens):
            answer = prompts[tuple(tokens)]
            return answer + [EOS] if len(answer) == 1 else answer

        def logits(tokens):
            calls.append(tokens)
            return [0.0] * len(VOCAB)

        actual = measure(rows, complete, logits)
        self.assertEqual((actual['correct'], actual['both_correct']), (1, 0))
        self.assertEqual(actual['answer_tokens'], 5)
        self.assertAlmostEqual(actual['answer_nll'], math.log(len(VOCAB)))
        self.assertEqual(calls[-1], [BOS] + encode('{?10;}=10'))

    def test_cli_manifest_and_baselines(self):
        output = subprocess.check_output(
            [sys.executable, 'program_dataset.py', '--manifest-only', '--baselines'], text=True)
        data = json.loads(output)
        self.assertEqual(data['manifest'], manifest(generate(), 17))
        self.assertNotIn('splits', data)
        self.assertEqual(data['baselines'], baselines(generate()))
