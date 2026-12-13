"""Length-matched E02 bracket probe scored only at the delimiter."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import chain, product
import json
import math
import random
import sys

from baseline import BOS, encode
from bracket_calibration import CLOSE
from position_experiment import MODES, PositionGPT

BRACKETS = tuple(CLOSE.items())
DEPTHS = (2, 4)
SUFFIX_PAIRS = (1, 2)
OFFSETS = (0, 2)
DATA_SEED = 17


def prompt_group(depth, suffix_pairs, types):
    """Return three contrast pairs, related by cyclic bracket relabeling."""
    prefix_pairs = (8 - depth) // 2 - suffix_pairs

    def example(top_two, rotation):
        prefix = types[:prefix_pairs]
        stack = types[prefix_pairs:-suffix_pairs] + top_two
        suffix = types[-suffix_pairs:]

        def bracket(kind):
            return BRACKETS[(kind + rotation) % len(BRACKETS)]

        body = (''.join(''.join(bracket(kind)) for kind in prefix)
                + ''.join(bracket(kind)[0] for kind in stack)
                + ''.join(''.join(bracket(kind)) for kind in suffix))
        return f'b:{body}=', bracket(stack[-1])[1]

    return [(example((0, 1), rotation), example((1, 0), rotation))
            for rotation in range(len(BRACKETS))]


def splits():
    rng = random.Random(DATA_SEED)
    train = []
    calibration, tests = {}, {}
    for depth in DEPTHS:
        for suffix in SUFFIX_PAIRS:
            free_types = (8 - depth) // 2 + depth - 2
            groups = [prompt_group(depth, suffix, types)
                      for types in product(range(len(BRACKETS)), repeat=free_types)]
            rng.shuffle(groups)
            tests[depth, suffix] = list(chain.from_iterable(groups[:6]))
            if depth == 2:
                calibration[suffix] = list(chain.from_iterable(groups[6:9]))
                train.extend(example for group in groups[9:]
                             for pair in group for example in pair)
    return train, calibration, tests


def delimiter_logits(model, prompt):
    keys, values = [], []
    for position, token in enumerate([BOS] + encode(prompt)):
        logits = model.forward(token, position, keys, values)
    return [value.data for value in logits]


def measure(model, pairs):
    return score_pairs(pairs, lambda prompt: delimiter_logits(model, prompt))


def score_pairs(pairs, logits_for):
    correct = both_correct = 0
    nll = 0.0
    for pair in pairs:
        hits = 0
        for prompt, answer in pair:
            target, = encode(answer)
            logits = logits_for(prompt)
            hits += max(range(len(logits)), key=logits.__getitem__) == target
            shift = max(logits)
            nll += math.log(sum(math.exp(value - shift) for value in logits))
            nll += shift - logits[target]
        correct += hits
        both_correct += hits == 2
    return {'correct': correct, 'examples': 2 * len(pairs),
            'next_closer_nll_sum': nll, 'both_correct': both_correct, 'pairs': len(pairs)}


def measure_suffixes(model, by_suffix):
    details = {str(suffix): measure(model, pairs) for suffix, pairs in by_suffix.items()}
    total = {key: sum(row[key] for row in details.values())
             for key in next(iter(details.values()))}
    for row in [total, *details.values()]:
        row['next_closer_nll'] = row.pop('next_closer_nll_sum') / row['examples']
    return {**total, 'by_suffix_pairs': details}


def train_model(config, train):
    steps, seed, mode, shifted = config
    model = PositionGPT(seed, mode)
    sampling = random.Random(seed + 1)
    augmentation = random.Random(seed + 100)
    training_tokens = 0
    for _ in range(steps):
        example = sampling.choice(train)
        shift = augmentation.randrange(3)
        model.offset = shift if shifted else 0
        _, tokens = model.train(example)
        training_tokens += tokens
    return model, training_tokens


def train_configuration(config):
    _, seed, mode, shifted = config
    train, calibration, tests = splits()
    model, training_tokens = train_model(config, train)
    model.offset = 0
    calibration_metrics = measure_suffixes(model, calibration)
    cells = []
    for depth, offset in product(DEPTHS, OFFSETS):
        model.offset = offset
        metrics = measure_suffixes(model, {s: tests[depth, s] for s in SUFFIX_PAIRS})
        cells.append({'depth': depth, 'offset': offset, **metrics})
    return {'seed': seed, 'mode': mode, 'shift_training': shifted,
            'parameters': len(model.parameters), 'training_tokens': training_tokens,
            'calibration': calibration_metrics, 'test': cells}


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
    return {'steps': steps, 'data_seed': DATA_SEED, 'results': rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=400)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3])
    parser.add_argument('--jobs', type=int, default=1)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
