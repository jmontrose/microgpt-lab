"""One-block, character-level GPT experiment; standard library only."""
import argparse
import itertools
import json
import math
import random
import time


class Value:
    __slots__ = ('data', 'grad', 'parents')

    def __init__(self, data, parents=()):
        self.data, self.grad, self.parents = float(data), 0.0, parents

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, ((self, 1), (other, 1)))

    __radd__ = __add__

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, ((self, other.data), (other, self.data)))

    __rmul__ = __mul__

    def __pow__(self, power):
        return Value(self.data ** power, ((self, power * self.data ** (power - 1)),))

    def exp(self):
        y = math.exp(self.data)
        return Value(y, ((self, y),))

    def log(self):
        return Value(math.log(self.data), ((self, 1 / self.data),))

    def relu(self):
        return Value(max(0, self.data), ((self, float(self.data > 0)),))

    def backward(self):
        # Iterative postorder: a shared ancestor is differentiated only after
        # all of its downstream contributions have accumulated.
        order, seen, stack = [], set(), [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
            elif node not in seen:
                seen.add(node)
                stack.append((node, True))
                stack.extend((parent, False) for parent, _ in node.parents)
        for node in order:
            node.grad = 0.0
        self.grad = 1.0
        for node in reversed(order):
            for parent, derivative in node.parents:
                parent.grad += node.grad * derivative


VOCAB = '^$n:a b0123456789+=[({])}cdefghijkl mopqrstuvwxyz'.replace(' ', '')
# Fixed vocabulary, independent of the evaluation corpus.
assert len(set(VOCAB)) == len(VOCAB)
BOS, EOS = VOCAB.index('^'), VOCAB.index('$')


def encode(s):
    return [VOCAB.index(c) for c in s]


def datasets(seed):
    """Examples are (prompt, completion); split independently by task."""
    names = [(f'n:{a}', b + c) for a, b, c in itertools.product(
        ('al', 'be', 'ca', 'da', 'el', 'fa'), ('ri', 'lo', 'na', 've'), ('n', 's', 'a', 'o'))]
    arithmetic = [(f'a:{a}+{b}=', str(a+b)) for a in range(10) for b in range(10)]
    close = {'(': ')', '[': ']', '{': '}'}
    brackets = [('b:' + ''.join(s) + '=', ''.join(close[c] for c in reversed(s)))
                for depth in (2, 3) for s in itertools.product(close, repeat=depth)]
    rng = random.Random(seed)
    splits = {s: {} for s in ('train', 'calibration', 'eval')}
    for task, examples in [('names', names), ('arithmetic', arithmetic), ('brackets', brackets)]:
        rng.shuffle(examples)
        a, b = len(examples)*7//10, len(examples)*85//100
        for split, rows in zip(splits.values(), (examples[:a], examples[a:b], examples[b:])):
            split[task] = rows
    return splits


def linear(x, matrix):
    return [sum(a*b for a, b in zip(row, x)) for row in matrix]


def normalize(x):
    scale = (sum(v*v for v in x)*(1/len(x)) + 1e-5)**-0.5
    return [v*scale for v in x]


def softmax(x):
    shift = max(v.data for v in x)
    exps = [(v + -shift).exp() for v in x]
    inv = sum(exps)**-1
    return [v*inv for v in exps]


class GPT:
    def __init__(self, seed=1, width=8, heads=2, context=16):
        if width < 1 or heads < 1 or width % heads or context < 1:
            raise ValueError('invalid model shape')
        self.width, self.heads, self.context = width, heads, context
        rng = random.Random(seed)
        def matrix(rows, cols):
            return [[Value(rng.gauss(0, 0.1)) for _ in range(cols)] for _ in range(rows)]
        self.w = {name: matrix(rows, cols) for name, rows, cols in [
            ('token', len(VOCAB), width), ('position', context, width),
            ('q', width, width), ('k', width, width), ('v', width, width),
            ('o', width, width), ('up', 4*width, width),
            ('down', width, 4*width), ('out', len(VOCAB), width)]}
        self.parameters = [v for m in self.w.values() for row in m for v in row]
        self.m = [0.0]*len(self.parameters)
        self.s = [0.0]*len(self.parameters)
        self.steps = 0

    def forward(self, token, position, keys, values):
        if position != len(keys) or position != len(values) or not 0 <= position < self.context:
            raise ValueError('invalid causal cache position')
        w, d = self.w, self.width//self.heads
        x = [a+b for a, b in zip(w['token'][token], w['position'][position])]
        residual = x
        x = normalize(x)
        q, k, v = (linear(x, w[name]) for name in ('q', 'k', 'v'))
        keys.append(k)
        values.append(v)
        attended = []
        for h in range(self.heads):
            sl = slice(h*d, (h+1)*d)
            scores = [sum(a*b for a, b in zip(q[sl], key[sl]))*(d**-0.5) for key in keys]
            weights = softmax(scores)
            attended.extend(sum(a*val[j] for a, val in zip(weights, values))
                            for j in range(h*d, (h+1)*d))
        x = [a+b for a, b in zip(residual, linear(attended, w['o']))]
        hidden = [v.relu() for v in linear(normalize(x), w['up'])]
        x = [a+b for a, b in zip(x, linear(hidden, w['down']))]
        return linear(x, w['out'])

    def loss(self, example):
        prompt, completion = example
        ids = [BOS] + encode(prompt + completion) + [EOS]
        keys, values, losses = [], [], []
        for pos, (token, target) in enumerate(zip(ids, ids[1:])):
            logits = self.forward(token, pos, keys, values)
            # Stable cross entropy without taking log of an underflowed probability.
            shift = max(v.data for v in logits)
            losses.append(sum((v + -shift).exp() for v in logits).log() + shift + logits[target]*-1)
        return sum(losses)*(1/len(losses)), len(losses)

    def train(self, example, lr=0.01):
        loss, count = self.loss(example)
        loss.backward()
        self.steps += 1
        for i, p in enumerate(self.parameters):
            g = p.grad
            self.m[i] = 0.9*self.m[i] + 0.1*g
            self.s[i] = 0.999*self.s[i] + 0.001*g*g
            p.data -= lr*(self.m[i]/(1-0.9**self.steps))/(math.sqrt(self.s[i]/(1-0.999**self.steps))+1e-8)
            p.grad = 0.0
        return loss.data, count

    def complete(self, prompt):
        keys, values = [], []
        ids = [BOS] + encode(prompt)
        if len(ids) > self.context:
            raise ValueError('prompt exceeds context')
        for pos, token in enumerate(ids):
            logits = self.forward(token, pos, keys, values)
        generated = ''
        while True:
            token = max(range(len(VOCAB)), key=lambda i: logits[i].data)
            if token == EOS:
                return generated
            generated += VOCAB[token]
            if len(keys) == self.context:
                return None  # no EOS within the available context
            logits = self.forward(token, len(keys), keys, values)


def evaluate(model, split):
    result = {}
    for task, examples in split.items():
        nll, tokens, correct = 0.0, 0, 0
        for example in examples:
            loss, count = model.loss(example)
            nll += loss.data*count
            tokens += count
            correct += model.complete(example[0]) == example[1]
        result[task] = {'examples': len(examples), 'tokens': tokens,
                        'loss': nll/tokens, 'exact': correct/len(examples)}
    return result


def run(seed, steps, width=8, heads=2):
    if steps < 0:
        raise ValueError('steps cannot be negative')
    data = datasets(seed=17)  # fixed splits across initialization seeds
    rng = random.Random(seed+1)
    model = GPT(seed, width, heads)
    before = evaluate(model, data['eval'])
    tokens = 0
    start = time.perf_counter()
    for _ in range(steps):
        examples = rng.choice(list(data['train'].values()))
        _, count = model.train(rng.choice(examples))
        tokens += count
    seconds = time.perf_counter()-start
    return {'seed': seed, 'data_seed': 17, 'steps': steps, 'width': width, 'heads': heads,
            'layers': 1, 'context': model.context, 'learning_rate': 0.01,
            'parameters': len(model.parameters), 'training_tokens': tokens,
            'training_seconds': seconds, 'before': before, 'after': evaluate(model, data['eval'])}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--width', type=int, default=8)
    parser.add_argument('--heads', type=int, default=2)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
