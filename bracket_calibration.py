"""Bracket-only calibration on the unchanged E01 GPT."""
import itertools
import json
import math
import random
from baseline import BOS, EOS, GPT, encode

CLOSE = {'(': ')', '[': ']', '{': '}'}
BUDGETS = (100, 200, 400)
SEEDS = (1, 2, 3)


def examples(depth):
    return [('b:' + ''.join(s) + '=', ''.join(CLOSE[c] for c in reversed(s)))
            for s in itertools.product(CLOSE, repeat=depth)]


def splits(seed=17):
    rng = random.Random(seed)
    train, calibration, heldout = examples(1), [], []
    for depth in (2, 3):
        rows = examples(depth)
        rng.shuffle(rows)
        a, b = len(rows)*2//3, len(rows)*5//6
        train.extend(rows[:a])
        calibration.extend(rows[a:b])
        heldout.extend(rows[b:])
    return train, calibration, heldout, examples(4)


def measure(model, rows):
    correct, nll, targets = 0, 0.0, 0
    for prompt, answer in rows:
        correct += model.complete(prompt) == answer
        ids = [BOS] + encode(prompt + answer) + [EOS]
        keys, values = [], []
        for pos, (token, target) in enumerate(zip(ids, ids[1:])):
            logits = [v.data for v in model.forward(token, pos, keys, values)]
            if pos >= len(prompt):
                shift = max(logits)
                nll += math.log(sum(math.exp(v-shift) for v in logits)) + shift - logits[target]
                targets += 1
    return {'correct': correct, 'examples': len(rows), 'answer_nll': nll/targets,
            'answer_tokens': targets}


def train_curve(seed, budgets=BUDGETS):
    train, cal, _, _ = splits()
    model, rng = GPT(seed), random.Random(seed+1)
    tokens, curve, snapshots = 0, [], {}
    for step in range(1, max(budgets)+1):
        _, count = model.train(rng.choice(train))
        tokens += count
        if step in budgets:
            curve.append({'steps': step, 'training_tokens': tokens, **measure(model, cal)})
            snapshots[step] = [p.data for p in model.parameters]
    return curve, snapshots


def select_budget(curves):
    # Maximize pooled calibration exact matches, then minimize answer NLL,
    # then choose the smaller budget. Never consult held-out examples.
    return min((r['steps'] for r in curves[0]), key=lambda step: (
        -sum(r['correct'] for curve in curves for r in curve if r['steps'] == step),
        sum(r['answer_nll'] for curve in curves for r in curve if r['steps'] == step), step))


def run():
    curves, snapshots = zip(*(train_curve(seed) for seed in SEEDS))
    budget = select_budget(curves)
    _, _, test, depth4 = splits()
    results = []
    for seed, snapshot in zip(SEEDS, snapshots):
        model = GPT(seed)
        for p, data in zip(model.parameters, snapshot[budget]):
            p.data = data
        results.append({'seed': seed, 'heldout': measure(model, test),
                        'depth4': measure(model, depth4)})
    return {'seeds': SEEDS, 'budgets': BUDGETS, 'parameters': len(model.parameters),
            'split_sizes': [len(s) for s in splits()], 'data_seed': 17,
            'calibration': curves, 'selected_budget': budget, 'results': results}


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
