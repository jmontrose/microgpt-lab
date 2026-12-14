"""E02 next-closer probe with held-out balanced tail layouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import math
import random
import sys

from baseline import VOCAB
from bracket_calibration import CLOSE
from next_closer_experiment import BRACKETS, OFFSETS, measure, score_pairs, train_model
from position_experiment import MODES

DATA_SEED = 29
LAYOUTS = {
    'serial_one': ('()', True),
    'serial_two': ('()()', True),
    'nested_two': ('(())', False),
    'serial_three': ('()()()', True),
    'serial_then_nested': ('()(())', False),
    'nested_then_serial': ('(())()', False),
    'nested_siblings': ('(()())', False),
}


def contrast_group(tail, types):
    prefix = '()' * (3 - len(tail) // 2)

    def render(top_two, rotation):
        brackets = iter(BRACKETS[(kind + rotation) % len(BRACKETS)] for kind in types)

        def balanced(shape):
            body, stack = [], []
            for symbol in shape:
                if symbol == '(':
                    opener, closer = next(brackets)
                    body.append(opener)
                    stack.append(closer)
                else:
                    body.append(stack.pop())
            return ''.join(body)

        before = balanced(prefix)
        stack = [BRACKETS[(kind + rotation) % len(BRACKETS)] for kind in top_two]
        prompt = 'b:' + before + ''.join(opener for opener, _ in stack) + balanced(tail) + '='
        return prompt, stack[-1][1]

    return [(render((0, 1), rotation), render((1, 0), rotation))
            for rotation in range(len(BRACKETS))]


def splits():
    triples = list(product(range(len(BRACKETS)), repeat=3))
    random.Random(DATA_SEED).shuffle(triples)
    train, calibration, test = [], {}, {}
    for layout, (tail, seen) in LAYOUTS.items():
        test[layout] = [pair for types in triples[:6] for pair in contrast_group(tail, types)]
        if seen:
            calibration[layout] = [pair for types in triples[6:9]
                                   for pair in contrast_group(tail, types)]
            train.extend(example for types in triples[9:]
                         for pair in contrast_group(tail, types) for example in pair)
    return train, calibration, test


def heuristic_logits(prompt, max_pairs=None):
    index, skipped = len(prompt) - 2, 0
    while index > 2 and (max_pairs is None or skipped < max_pairs):
        if CLOSE.get(prompt[index - 1]) != prompt[index]:
            break
        skipped += 1
        index -= 2
    guess = CLOSE.get(prompt[index])
    logits = [-math.inf] * len(VOCAB)
    for closer in CLOSE.values():
        probability = 1 / 3 if guess is None else (0.98 if closer == guess else 0.01)
        logits[VOCAB.index(closer)] = math.log(probability)
    return logits


def layout_scores(layout, offset, metrics):
    tail, seen = LAYOUTS[layout]
    nll = metrics.pop('next_closer_nll_sum') / metrics['examples']
    return {'layout': layout, 'tail': tail, 'target_distance': len(tail) + 1,
            'seen_layout': seen, 'offset': offset, **metrics, 'next_closer_nll': nll}


def train_configuration(config):
    _, seed, mode, shifted = config
    train, calibration, test = splits()
    model, tokens = train_model(config, train)
    model.offset = 0
    validation = [layout_scores(layout, 0, measure(model, pairs))
                  for layout, pairs in calibration.items()]
    cells = []
    for offset in OFFSETS:
        model.offset = offset
        cells.extend(layout_scores(layout, offset, measure(model, pairs))
                     for layout, pairs in test.items())
    return {'seed': seed, 'mode': mode, 'shift_training': shifted,
            'parameters': len(model.parameters), 'training_tokens': tokens,
            'calibration': validation, 'test': cells}


def run(steps=400, seeds=(1, 2, 3), jobs=1):
    if steps < 0 or jobs < 1:
        raise ValueError('steps must be nonnegative and jobs must be positive')
    configs = product((steps,), seeds, MODES, (False, True))
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as executor:
        for row in executor.map(train_configuration, configs):
            rows.append(row)
            print(f"Finished seed {row['seed']}, {row['mode']}, "
                  f"shift training={row['shift_training']}", file=sys.stderr, flush=True)
    _, _, test = splits()
    heuristics = {}
    for name, limit in [('capped_two', 2), ('serial', None)]:
        heuristics[name] = [layout_scores(
            layout, None, score_pairs(pairs, lambda prompt: heuristic_logits(prompt, limit)))
            for layout, pairs in test.items()]
    return {'steps': steps, 'data_seed': DATA_SEED, 'heuristics': heuristics, 'results': rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=400)
    parser.add_argument('--seeds', type=int, nargs='+', default=(1, 2, 3))
    parser.add_argument('--jobs', type=int, default=1)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
