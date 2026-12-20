"""E06 causal depth-bias pilot on length-matched bracket contrast pairs."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import product
import json
import math
import random
import sys
import time

from baseline import BOS, VOCAB, GPT, encode, linear, normalize, softmax
from bracket_calibration import CLOSE
from next_closer_experiment import score_pairs
from training_budget_experiment import adjacent_openers_logits, summarize

ARMS = ('ordinary', 'distance', 'depth', 'shuffled_depth')
CHECKPOINTS = (400, 6400)
SEEDS = (1, 2, 3)
DATA_SEED = 606
BRACKETS = tuple(CLOSE.items())
OPEN_IDS = {VOCAB.index(opener) for opener in CLOSE}
CLOSE_IDS = {VOCAB.index(closer) for closer in CLOSE.values()}


def layout(group, tail_pairs):
    if group == 'familiar':
        return '(())' + '(' + '()' * (3 - tail_pairs) + '(' + '()' * tail_pairs
    nested_tail = '(' * tail_pairs + ')' * tail_pairs
    if group == 'new_layout':
        leading_pairs = 4 - tail_pairs
        return '(' * leading_pairs + ')' * leading_pairs + '(' + '()' + '(' + nested_tail
    if group == 'new_depth':
        return '(())' + '((' + '()' * (2 - tail_pairs) + '((' + nested_tail
    raise ValueError(group)


def shape_slots(shape):
    unmatched, slots = [], []
    for char in shape:
        if char == '(':
            # Number of previous opens is half the consumed length plus depth.
            slot = (len(slots) + len(unmatched)) // 2
            unmatched.append(slot)
            slots.append(slot)
        else:
            slots.append(unmatched.pop())
    return slots, unmatched


def contrast_pairs(shape, assignments):
    slots, unmatched = shape_slots(shape)
    for assignment in assignments:
        for rotation in range(len(BRACKETS)):
            pair = []
            for last_two in ((0, 1), (1, 0)):
                free = iter(assignment)
                fixed = dict(zip(unmatched[-2:], last_two))
                types = [fixed[i] if i in fixed else next(free)
                         for i in range(shape.count('('))]
                body = ''.join(BRACKETS[(types[slot] + rotation) % len(BRACKETS)][char == ')']
                               for slot, char in zip(slots, shape))
                pair.append((f'b:{body}=', BRACKETS[(last_two[-1] + rotation) % len(BRACKETS)][1]))
            yield tuple(pair)


def splits():
    rng = random.Random(DATA_SEED)
    train, evaluation = [], {}
    for group, tail_pairs in product(('familiar', 'new_layout', 'new_depth'), (1, 2)):
        shape = layout(group, tail_pairs)
        assignments = list(product(range(len(BRACKETS)), repeat=shape.count('(') - 2))
        rng.shuffle(assignments)
        if group == 'familiar':
            train.extend(contrast_pairs(shape, assignments[:96]))
            assignments = assignments[96:]
        evaluation[group, 2 * tail_pairs + 1] = list(contrast_pairs(shape, assignments[:12]))
    return train, evaluation


def stack_indices(prompt):
    """Independent reference parser used in preflight, outside the model."""
    stack = []
    for index, char in enumerate(prompt):
        if char in CLOSE:
            stack.append(index)
        elif char in CLOSE.values():
            if not stack or CLOSE[prompt[stack.pop()]] != char:
                raise ValueError(f'invalid bracket prefix {prompt}')
    return stack


def depths(ids):
    depth = 0
    trace = []
    for token in ids:
        depth += (token in OPEN_IDS) - (token in CLOSE_IDS)
        trace.append(depth)
    return trace


def biases(arm, ids, nonce):
    if arm == 'ordinary':
        return [0.0] * len(ids)
    if arm == 'distance':
        return [(i - len(ids) + 1) / 4 for i in range(len(ids))]
    if arm not in ('depth', 'shuffled_depth'):
        raise ValueError(arm)
    trace = depths(ids)
    row = [-abs(depth - trace[-1]) for depth in trace]
    if arm == 'shuffled_depth':
        random.Random(nonce).shuffle(row)
    return row


class StructuralGPT(GPT):
    def __init__(self, seed, arm, context=16):
        super().__init__(seed=seed, context=context)
        self.arm = arm

    def answer_logits(self, prompt, nonce):
        ids = [BOS] + encode(prompt)
        return self.logits_with_bias(ids, biases(self.arm, ids, nonce))

    def logits_with_bias(self, ids, bias, positions=None):
        if len(ids) > self.context:
            raise ValueError('prompt exceeds context')
        w, d = self.w, self.width // self.heads
        if positions is None:
            positions = range(len(ids))
        if len(positions) != len(ids) or any(not 0 <= pos < self.context for pos in positions):
            raise ValueError('invalid absolute position IDs')
        inputs = [[a + b for a, b in zip(w['token'][token], w['position'][pos])]
                  for token, pos in zip(ids, positions)]
        x = [normalize(row) for row in inputs]
        q = linear(x[-1], w['q'])
        keys = [linear(row, w['k']) for row in x]
        values = [linear(row, w['v']) for row in x]
        attended = []
        for h in range(self.heads):
            sl = slice(h * d, (h + 1) * d)
            scores = [sum(a * b for a, b in zip(q[sl], key[sl])) * (d ** -0.5) + extra
                      for key, extra in zip(keys, bias)]
            weights = softmax(scores)
            attended.extend(sum(a * val[j] for a, val in zip(weights, values))
                            for j in range(h * d, (h + 1) * d))
        x = [a + b for a, b in zip(inputs[-1], linear(attended, w['o']))]
        hidden = [v.relu() for v in linear(normalize(x), w['up'])]
        x = [a + b for a, b in zip(x, linear(hidden, w['down']))]
        return linear(x, w['out'])

    def loss(self, example):
        (prompt, answer), nonce = example
        logits = self.answer_logits(prompt, nonce)
        target, = encode(answer)
        shift = max(v.data for v in logits)
        return sum((v + -shift).exp() for v in logits).log() + shift + logits[target] * -1, 1


def corpus_checks(train, evaluation):
    seen = set()
    for (group, distance), pairs in [(('train', None), train), *evaluation.items()]:
        counts = Counter()
        for pair in pairs:
            (first, answer), (second, other) = pair
            if Counter(first) != Counter(second) or answer == other:
                raise ValueError('unmatched contrast pair')
            if depths(encode(first)) != depths(encode(second)):
                raise ValueError('contrast pair changed the depth trace')
            for prompt, target in pair:
                stack = stack_indices(prompt)
                target_distance = len(prompt) - 1 - stack[-1]
                expected_depth = 4 if group == 'new_depth' else 2
                if (prompt in seen or len(prompt) != 15 or len(stack) != expected_depth
                        or CLOSE[prompt[stack[-1]]] != target
                        or target_distance not in (3, 5)
                        or (group != 'train' and target_distance != distance)):
                    raise ValueError(f'invalid or repeated example {prompt}')
                counts[target_distance, target] += 1
                seen.add(prompt)
        if len(set(counts.values())) != 1 or len(counts) != (6 if group == 'train' else 3):
            raise ValueError('unbalanced distances or answers')


def distance_answer(prompt, distance):
    return CLOSE.get(prompt[-1 - distance])


def depth_answer(prompt):
    ids = [BOS] + encode(prompt)
    trace = depths(ids)
    return next(CLOSE[VOCAB[token]] for token, depth in reversed(list(zip(ids, trace)))
                if token in OPEN_IDS and depth == trace[-1])


def first_adjacent_answer(prompt):
    logits = adjacent_openers_logits(prompt)
    return VOCAB[max(range(len(logits)), key=logits.__getitem__)]


def closer_logits(answer, confidence=0.98):
    return [float('-inf') if token not in CLOSE.values() else
            math.log(1 / 3 if answer is None else confidence if token == answer
                     else (1 - confidence) / 2)
            for token in VOCAB]


def preflight(train, evaluation):
    corpus_checks(train, evaluation)
    examples = [example for pair in train for example in pair]
    accuracy = {distance: sum(distance_answer(p, distance) == a for p, a in examples)
                for distance in range(1, 13)}
    fitted = max(accuracy, key=accuracy.__getitem__)
    cells = []
    for (group, distance), pairs in evaluation.items():
        predictors = {
            'uniform': lambda p: closer_logits(None),
            'first_adjacent': lambda p: closer_logits(first_adjacent_answer(p)),
            'fitted_distance': lambda p: closer_logits(distance_answer(p, fitted)),
            'oracle_distance': lambda p: closer_logits(distance_answer(p, distance)),
            'depth_lookup': lambda p: closer_logits(depth_answer(p)),
        }
        for name, predict in predictors.items():
            cells.append({'group': group, 'distance': distance, 'baseline': name,
                          **summarize([score_pairs(pairs, predict)])})
    for group in ('new_layout', 'new_depth'):
        for name in ('first_adjacent', 'fitted_distance', 'depth_lookup', 'oracle_distance'):
            result = summarize([row for row in cells if row['group'] == group
                                and row['baseline'] == name])
            passed = (result['pair_accuracy'] == 1 if name in ('depth_lookup', 'oracle_distance')
                      else result['pair_accuracy'] <= 0.60)
            if not passed:
                raise ValueError(f'preflight failed for {group} / {name}')
    return {'training_pairs': len(train), 'fitted_distance': fitted,
            'distance_training_correct': accuracy, 'cells': cells}


def training_stream(size, seed, steps):
    sample, shuffle = random.Random(seed + 1), random.Random(seed + 100)
    return [(sample.randrange(size), shuffle.getrandbits(64)) for _ in range(steps)]


def measure(model, evaluation):
    cells = []
    for (group, distance), pairs in evaluation.items():
        def score(pair, nonce):
            def predict(prompt):
                return [v.data for v in model.answer_logits(prompt, nonce)]
            return score_pairs([pair], predict)
        # Stable by cell and pair, with the same permutation for both prompts.
        rng = random.Random(DATA_SEED + 1000)
        cells.append({'group': group, 'depth': 4 if group == 'new_depth' else 2,
                      'distance': distance, **summarize([
                          score(pair, rng.getrandbits(64)) for pair in pairs])})
    return cells


def train_configuration(config):
    seed, arm, checkpoints = config
    train, evaluation = splits()
    examples = [example for pair in train for example in pair]
    stream = training_stream(len(examples), seed, checkpoints[-1])
    model = StructuralGPT(seed, arm)
    rows = []
    start = time.monotonic()
    for step, (index, nonce) in enumerate(stream, 1):
        model.train((examples[index], nonce))
        if step in checkpoints:
            rows.append({'steps': step, 'training_inputs': 16 * step,
                         'training_targets': step, 'cells': measure(model, evaluation)})
            print(f'Seed {seed} {arm}: {step} updates', file=sys.stderr, flush=True)
    return {'seed': seed, 'arm': arm, 'parameters': len(model.parameters),
            'stream_sha256': hashlib.sha256(json.dumps(stream).encode()).hexdigest(),
            'wall_seconds_including_evaluation': time.monotonic() - start, 'checkpoints': rows}


def run(checkpoints, jobs):
    train, evaluation = splits()
    checks = preflight(train, evaluation)
    with ProcessPoolExecutor(max_workers=jobs) as executor:
        rows = list(executor.map(train_configuration, product(SEEDS, ARMS, (checkpoints,))))
    return {'data_seed': DATA_SEED, 'preflight': checks, 'results': rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', nargs='+', type=int, default=CHECKPOINTS)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    if (args.jobs < 1 or min(args.checkpoints) < 1
            or sorted(set(args.checkpoints)) != list(args.checkpoints)):
        parser.error('jobs must be positive and checkpoints must be positive and increasing')
    result = preflight(*splits()) if args.preflight_only else run(args.checkpoints, args.jobs)
    print(json.dumps(result, indent=2, allow_nan=False))
