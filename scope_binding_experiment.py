"""E06 matched declaration-binding pilot using the E08 prefix grammar."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import product
import json
import math
import random
import re
import sys
import time

from baseline import BOS, VOCAB, encode
from next_closer_experiment import score_pairs
from program_dataset import generate
from structural_bracket_experiment import StructuralGPT, training_stream
from tiny_lang import DIGITS, NAMES, interpret, parse, skeleton
from training_budget_experiment import summarize

ARMS = ('ordinary', 'distance', 'scope', 'shuffled_scope')
CHECKPOINTS = (400, 6400)
SEEDS = (1, 2, 3)
DATA_SEED = 607
DISTANCES = (15, 19)
DEPTHS = (2, 3)
CONTEXT = 47
# The reference GPT vocabulary already has two symbols unused by these programs.
MARKERS = str.maketrans(';?', 'n+')


def program(names, digits, boundary_slot, depth, distance, visible):
    q, b, c, d, e, f = names
    root, parent, near, *other = digits
    def bind(name, digit):
        return f'{name}={digit};'

    root_padding, extra_end = ('{}', '') if depth == 2 else ('{', '}')
    prefix = ('{' + bind(q, root) + bind(b, other[0]) + root_padding
              + '{' + bind(q, parent) + bind(c, other[1]) + '{')
    slots = (bind(d, other[2]), bind(q, near))
    if distance == 19:
        slots = slots[::-1]
    tail = (bind(e, other[3]), bind(f, other[4]))
    boundary = '{}' if visible else '}{'
    if boundary_slot == 0:
        decorated = boundary[0] + tail[0] + boundary[1] + tail[1]
    else:
        decorated = ''.join(tail[:boundary_slot]) + boundary + ''.join(tail[boundary_slot:])
    prompt = prefix + ''.join(slots) + decorated + f'?{q};' + '}}' + extra_end + '}='
    return prompt, str(near if visible else parent)


def groups():
    rng = random.Random(DATA_SEED)
    used = set()
    while len(used) < 66:
        names = ''.join(rng.sample(NAMES, len(NAMES)))
        digits = rng.sample(range(1, 10), 7)
        digits.insert(1, 0)
        row = names, tuple(digits)
        if row not in used:
            yield row
            used.add(row)


def pairs(assignments, boundary_slot, depth, distance):
    return [tuple(program(names, tuple((digit + rotation) % 10 for digit in digits),
                          boundary_slot, depth, distance, visible) for visible in (False, True))
            for names, digits in assignments for rotation in range(10)]


def splits():
    assignments = list(groups())
    train = [pair for boundary_slot, distance in product((1, 2), DISTANCES)
             for pair in pairs(assignments[:60], boundary_slot, 2, distance)]
    evaluation = {(boundary_slot, depth, distance): pairs(assignments[60:], boundary_slot, depth, distance)
                  for boundary_slot, depth, distance in product((0, 1), DEPTHS, DISTANCES)}
    return train, evaluation


def scope_trace(prompt):
    """Track brace ownership only. This function never inspects names or values."""
    active = []
    owners = [()]
    query_scope = query_position = None
    for index, token in enumerate(prompt, 1):
        if token == '{':
            active.append(index)
        elif token == '}':
            active.pop()
        elif token == '?':
            query_scope, query_position = tuple(active), index + 1
        owners.append(tuple(active))
    return owners, query_scope, query_position


def input_bias(arm, prompt, nonce):
    owners, query, query_position = scope_trace(prompt)
    if arm == 'ordinary':
        return [0.0] * len(owners)
    if arm == 'distance':
        return [-abs(i - query_position) / 8 for i in range(len(owners))]
    if arm not in ('scope', 'shuffled_scope'):
        raise ValueError(arm)
    row = [0 if owner == query else -1 if owner and owner == query[:len(owner)] else -2
           for owner in owners]
    if arm == 'shuffled_scope':
        random.Random(nonce).shuffle(row)
    return row


class ScopeGPT(StructuralGPT):
    def __init__(self, seed, arm):
        super().__init__(seed, arm, context=CONTEXT)

    def answer_logits(self, prompt, nonce, positions=None):
        ids = [BOS] + encode(prompt.translate(MARKERS))
        return self.logits_with_bias(ids, input_bias(self.arm, prompt, nonce), positions)


def declaration_digits(prompt):
    name = prompt[prompt.index('?') + 1]
    return re.findall(f'{name}=([0-9]);', prompt)


def corpus_checks(train, evaluation):
    seen = {r['prompt'] for rows in generate().values() for r in rows}
    for cell, cell_pairs in [(None, train), *evaluation.items()]:
        counts = Counter()
        for hidden, visible in cell_pairs:
            first, a = hidden
            second, b = visible
            differences = [i for i, (x, y) in enumerate(zip(first, second, strict=True))
                           if x != y]
            if (Counter(first) != Counter(second) or a == b or len(differences) != 2
                    or ''.join(first[i] for i in differences) != '}{'
                    or ''.join(second[i] for i in differences) != '{}'):
                raise ValueError('invalid visibility contrast')
            for visible_flag, (prompt, answer) in enumerate((hidden, visible)):
                ast = parse(prompt)
                reference = interpret(ast)
                distance, = interpret(ast, textual=True).binding_distances
                if (prompt in seen or len(prompt) + 1 != CONTEXT
                        or str(reference.value) != answer
                        or distance not in DISTANCES or len(set(declaration_digits(prompt))) != 3
                        or (cell is not None and (reference.query_depth, distance) != cell[1:])):
                    raise ValueError(f'invalid or repeated scope example {prompt}')
                counts[distance, visible_flag, answer] += 1
                seen.add(prompt)
        expected = 40 if cell is None else 20
        if len(counts) != expected or len(set(counts.values())) != 1:
            raise ValueError('unbalanced distance, visibility or label counts')
    train_shapes = {skeleton(p) for pair in train for p, _ in pair}
    for (boundary_slot, depth, _), cell_pairs in evaluation.items():
        for pair in cell_pairs:
            for prompt, _ in pair:
                if (skeleton(prompt) in train_shapes) != (boundary_slot == 1 and depth == 2):
                    raise ValueError('unexpected skeleton ownership')


def metrics(cell_pairs, predict):
    rows, visibility_hits = [], [0, 0]
    rng = random.Random(DATA_SEED + 1000)
    for pair in cell_pairs:
        nonce = rng.getrandbits(64)
        logits = {p: predict(p, nonce) for p, _ in pair}
        rows.append(score_pairs([pair], logits.__getitem__))
        for visible, (prompt, answer) in enumerate(pair):
            row = logits[prompt]
            visibility_hits[visible] += VOCAB[max(range(len(row)), key=row.__getitem__)] == answer
    row = summarize(rows)
    row['nll_sum'] = row.pop('next_closer_nll_sum')
    row['nll'] = row.pop('next_closer_nll')
    return {**row, 'hidden_correct': visibility_hits[0], 'visible_correct': visibility_hits[1]}


def digit_logits(answer):
    return [float('-inf') if token not in DIGITS else
            math.log(0.1 if answer is None else 0.91 if token == answer else 0.01)
            for token in VOCAB]


def preflight(train, evaluation):
    corpus_checks(train, evaluation)
    baselines = {
        'uniform': lambda p: None,
        'first_declaration': lambda p: declaration_digits(p)[0],
        'middle_declaration': lambda p: declaration_digits(p)[1],
        'nearest_declaration': lambda p: str(interpret(parse(p), textual=True).value),
        'parser_resolver': lambda p: str(interpret(parse(p)).value),
    }
    cells = []
    for (boundary_slot, depth, distance), cell_pairs in evaluation.items():
        for name, select in baselines.items():
            row = metrics(cell_pairs, lambda p, _: digit_logits(select(p)))
            if row['pair_accuracy'] != (1 if name == 'parser_resolver' else 0):
                raise ValueError(f'preflight failed for {name}')
            cells.append({'boundary_slot': boundary_slot, 'depth': depth, 'distance': distance,
                          'baseline': name, **row})
    return {'training_pairs': len(train), 'cells': cells}


def train_configuration(config):
    seed, arm, checkpoints = config
    train, evaluation = splits()
    examples = [example for pair in train for example in pair]
    stream = training_stream(len(examples), seed, checkpoints[-1])
    model = ScopeGPT(seed, arm)
    rows = []
    start = time.monotonic()
    for step, (index, nonce) in enumerate(stream, 1):
        model.train((examples[index], nonce))
        if step in checkpoints:
            def predict(prompt, nonce):
                return [v.data for v in model.answer_logits(prompt, nonce)]
            cells = [{'boundary_slot': boundary_slot, 'depth': depth, 'distance': distance,
                      **metrics(cell_pairs, predict)}
                     for (boundary_slot, depth, distance), cell_pairs in evaluation.items()]
            rows.append({'steps': step, 'training_inputs': CONTEXT * step,
                         'training_targets': step, 'cells': cells})
            print(f'Seed {seed} {arm}: {step} updates', file=sys.stderr, flush=True)
    return {'seed': seed, 'arm': arm, 'parameters': len(model.parameters),
            'stream_sha256': hashlib.sha256(json.dumps(stream).encode()).hexdigest(),
            'wall_seconds_including_evaluation': time.monotonic() - start, 'checkpoints': rows}


def run(checkpoints, jobs):
    checks = preflight(*splits())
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
