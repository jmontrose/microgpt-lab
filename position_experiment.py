"""Matched E02 position experiment, using E01's scalar autodiff."""
import json
import math
import random
from baseline import GPT, BOS, EOS, VOCAB, encode, linear, normalize, softmax
from bracket_calibration import splits, measure

MODES = ('absolute', 'rope', 'none')


def rotate(x, position):
    out = []
    for i in range(0, len(x), 2):
        angle = position * 10000 ** (-i / len(x))
        c, s = math.cos(angle), math.sin(angle)
        out.extend((x[i]*c + x[i+1]*(-s), x[i]*s + x[i+1]*c))
    return out


class PositionGPT(GPT):
    def __init__(self, seed, mode, offset=0):
        super().__init__(seed=seed)
        if mode not in MODES:
            raise ValueError(mode)
        self.mode, self.offset = mode, offset
        self.generation_limit = self.context
        if mode != 'absolute':
            del self.w['position']
            self.parameters = [v for m in self.w.values() for row in m for v in row]
            self.m = [0.0]*len(self.parameters)
            self.s = [0.0]*len(self.parameters)

    def forward(self, token, position, keys, values):
        if position != len(keys) or position != len(values) or not 0 <= position < self.context:
            raise ValueError('invalid causal cache position')
        w, d = self.w, self.width//self.heads
        x = w['token'][token]
        p = position + self.offset
        if not 0 <= p < self.context:
            raise ValueError('shifted position outside context')
        if self.mode == 'absolute':
            x = [a+b for a,b in zip(x,w['position'][p])]
        residual = x
        x = normalize(x)
        q,k,v = (linear(x,w[name]) for name in ('q','k','v'))
        if self.mode == 'rope':
            q = [v for h in range(self.heads) for v in rotate(q[h*d:(h+1)*d],p)]
            k = [v for h in range(self.heads) for v in rotate(k[h*d:(h+1)*d],p)]
        keys.append(k)
        values.append(v)
        attended = []
        for h in range(self.heads):
            sl = slice(h*d,(h+1)*d)
            scores = [sum(a*b for a,b in zip(q[sl],key[sl]))*(d**-0.5) for key in keys]
            weights = softmax(scores)
            attended.extend(sum(a*val[j] for a,val in zip(weights,values))
                            for j in range(h*d,(h+1)*d))
        x = [a+b for a,b in zip(residual,linear(attended,w['o']))]
        hidden = [v.relu() for v in linear(normalize(x),w['up'])]
        x = [a+b for a,b in zip(x,linear(hidden,w['down']))]
        return linear(x,w['out'])

    def complete(self, prompt):
        # Bound generation by the available positional table for all modes.
        keys, values = [], []
        ids = [BOS]+encode(prompt)
        limit = min(self.generation_limit, self.context - self.offset)
        if len(ids)>limit:
            raise ValueError('prompt exceeds shifted context')
        for pos, token in enumerate(ids):
            logits = self.forward(token,pos,keys,values)
        generated = ''
        while True:
            token = max(range(len(VOCAB)),key=lambda i:logits[i].data)
            if token == EOS:
                return generated
            generated += VOCAB[token]
            if len(keys)==limit:
                return None
            logits = self.forward(token,len(keys),keys,values)


def run(steps=400, seeds=(1,2,3)):
    if steps < 0:
        raise ValueError("steps cannot be negative")
    train, cal, test, depth4 = splits()
    results = []
    for seed in seeds:
        # Separate RNGs make token streams identical even when offsets vary.
        rng = random.Random(seed+1)
        stream = [rng.choice(train) for _ in range(steps)]
        offsets = random.Random(seed+100)
        shifts = [offsets.randrange(3) for _ in stream]
        for mode in MODES:
            for shifted in (False,True):
                model = PositionGPT(seed,mode)
                tokens = 0
                for example,shift in zip(stream,shifts):
                    model.offset = shift if shifted else 0
                    _,count = model.train(example)
                    tokens += count
                model.offset = 0
                row = {'seed':seed,'mode':mode,'shift_training':shifted,
                       'parameters':len(model.parameters),'training_tokens':tokens,
                       'calibration':measure(model,cal),'depth4':measure(model,depth4)}
                # Both familiar evaluations get the same number of prediction steps.
                model.generation_limit = model.context - 2
                row['familiar'] = measure(model,test)
                model.offset = 2
                row['familiar_shift2'] = measure(model,test)
                results.append(row)
    return {'steps':steps,'results':results}


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=400)
    p.add_argument('--seeds',type=int,nargs='+',default=[1,2,3])
    a = p.parse_args()
    print(json.dumps(run(a.steps,a.seeds),indent=2))
