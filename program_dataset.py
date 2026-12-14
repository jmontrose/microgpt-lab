"""Generate and score the E08 synthetic program corpus."""
import argparse
from collections import Counter
from functools import partial
import json
import math
import random

from tiny_lang import (BOS, EOS, GRAMMAR_VERSION, MAX_BLOCK_DEPTH, MAX_PROMPT_TOKENS,
                       NAMES, VOCAB, Bind, Binary, Block, Literal, Name, Query, encode,
                       interpret, parse, serialize, skeleton)

TARGET_PAIRS = ((2, 3), (8, 9), (10, 11))
SPLITS = ('train', 'calibration', 'familiar', 'extrapolation')
BASELINE_CONTEXT = 16


def bind(name, value):
    return Bind(name, Literal(value))


def decorate(items, variant):
    if variant == 1:
        return (Block(()), *items)
    if variant == 2:
        return (*items, bind('e', 7))
    return items


def retrieval(variant, a, b):
    kind, decoration = divmod(variant, 3)
    if kind:
        items = (bind('a', a), Query(Name('a')))
    else:
        items = (bind('b', b), Query(Literal(a)))
    if decoration == 1:
        items = (Block(()), *items)
    elif decoration == 2:
        items = (*items, Block(()))
    return Block(items)


def arithmetic(variant, a, b):
    operation, operands = divmod(variant, 3)
    operator = '-' if operation else '+'
    delta = 2 if operation else -2
    inputs = (bind('b', b + delta),)
    left, right = Literal(a + delta), Literal(2)
    if operands > 0:
        inputs += (bind('a', a + delta),)
        left = Name('a')
    if operands == 2:
        inputs += (bind('c', 2),)
        right = Name('c')
    return Block((*inputs, Query(Binary(left, operator, right))))


def chain_bindings(target, length):
    names = NAMES[:length]
    start = bind(names[0], target + 2 * len(names))
    rest = tuple(Bind(current, Binary(Name(previous), '-', Literal(2)))
                 for previous, current in zip(names, names[1:]))
    return (start, *rest), Binary(Name(names[-1]), '-', Literal(2))


def dependency(variant, a, b, *, extrapolate=False):
    depth, decoy_position = divmod(variant, 3)
    items, expression = chain_bindings(a, depth + (4 if extrapolate else 2))
    index = (0, 1, len(items))[decoy_position]
    decoy = bind('f', b + 2 * len(items))
    return Block((*items[:index], decoy, *items[index:], Query(expression)))


def scope_items(local, query, inside, matched):
    if matched:
        if inside:
            return (Block((local, Block(()), query)),)
        return Block((local,)), Block((query,))
    if inside:
        return (Block((local, query)),)
    return Block((local,)), query


def scope(variant, a, b, *, extrapolate=False, reverse_roles=False):
    style, decoration = divmod(variant, 3)
    inside = (a > b) != reverse_roles
    outer, inner = (b, a) if inside else (a, b)
    # In the matched layout, moving braces keeps both declarations and the query fixed.
    nested = scope_items(bind('a', inner), Query(Name('a')), inside, style == 0)
    if extrapolate:
        nested = (Block((Block(nested),)),)
    return Block(decorate((bind('a', outer), *nested), decoration))


def combination(variant, a, b, *, extrapolate=False, reverse_roles=False):
    style, decoration = divmod(variant, 3)
    inside = (a > b) != reverse_roles
    outer, inner = (b, a) if inside else (a, b)
    # Both targets depend on the same chain, with a different final local binding.
    items, expression = chain_bindings(outer, 4 if extrapolate else 2)
    target = expression.left.name
    previous = Name(items[-2].name)
    local = Bind(target, Binary(previous, '-', Literal(outer - inner + 2)))
    nested = scope_items(local, Query(expression), inside, style == 0)
    return Block(decorate((*items, *nested), decoration))


FAMILIES = {
    'retrieval': retrieval,
    'arithmetic': arithmetic,
    'dependency': dependency,
    'scope': scope,
    'combination': combination,
}


def group_rows(task, variant, recipe, rng, *, extrapolate=False):
    family = f'{task}-{variant}' + ('-extrapolation' if extrapolate else '')
    alphabet = rng.sample(NAMES, len(NAMES))
    rows = []
    roles = (False, True) if task in ('scope', 'combination') else (False,)
    for reverse_roles in roles:
        factory = partial(recipe, reverse_roles=reverse_roles) if len(roles) == 2 else recipe
        for label, (first, second) in enumerate(TARGET_PAIRS):
            prompts = [serialize(factory(variant, first, second)),
                       serialize(factory(variant, second, first))]
            for rotation in range(2):
                renamed = alphabet[rotation:] + alphabet[:rotation]
                rename = str.maketrans(NAMES, ''.join(renamed))
                pair = f'{family}-{int(reverse_roles)}-{label}-{rotation}'
                for prompt, expected in zip(prompts, (first, second)):
                    prompt = prompt.translate(rename)
                    parsed = parse(prompt)
                    result = interpret(parsed)
                    if result.value != expected:
                        raise ValueError(f'generator target mismatch for {prompt!r}')
                    answer = str(result.value)
                    rows.append({
                        'prompt': prompt, 'answer': answer, 'task': task, 'family': family,
                        'pair': pair, 'alpha_variant': rotation, 'skeleton': skeleton(prompt),
                        'query_depth': result.query_depth, 'query_index': result.query_index,
                        'max_depth': max_depth(parsed), 'dependency_hops': result.dependency_hops,
                        'binding_distances': list(result.binding_distances),
                        'training_tokens': len(prompt) + len(answer) + 1,
                    })
    return rows


def max_depth(block):
    return max((1 + max_depth(item) for item in block.items if isinstance(item, Block)),
               default=0)


def generate(seed=17):
    rng = random.Random(seed)
    corpus = {name: [] for name in SPLITS}
    for task, recipe in FAMILIES.items():
        variants = list(range(6))
        rng.shuffle(variants)
        for index, variant in enumerate(variants):
            split = 'train' if index < 4 else ('calibration' if index == 4 else 'familiar')
            corpus[split].extend(group_rows(task, variant, recipe, rng))
    for task in ('scope', 'dependency', 'combination'):
        recipe = partial(FAMILIES[task], extrapolate=True)
        for variant in (0, 3):
            corpus['extrapolation'].extend(group_rows(
                task, variant, recipe, rng, extrapolate=True))
    check_isolation(corpus)
    return corpus


def check_isolation(corpus):
    prompts = set()
    owners = {key: {} for key in ('skeleton', 'family', 'pair')}
    for split, rows in corpus.items():
        for row in rows:
            if row['prompt'] in prompts:
                raise ValueError(f"duplicate prompt {row['prompt']!r}")
            prompts.add(row['prompt'])
            for key, index in owners.items():
                if index.setdefault(row[key], split) != split:
                    raise ValueError(f'{key} leaks across splits: {row[key]!r}')


def histogram(values):
    return {str(value): count for value, count in sorted(Counter(values).items())}


def manifest(corpus, seed):
    splits = {}
    for split, rows in corpus.items():
        splits[split] = {
            'examples': len(rows), 'families': len({r['family'] for r in rows}),
            'contrast_pairs': len({r['pair'] for r in rows}),
            'tasks': histogram(r['task'] for r in rows),
            'answers': histogram(r['answer'] for r in rows),
            'prompt_tokens': histogram(len(r['prompt']) for r in rows),
            'training_tokens': histogram(r['training_tokens'] for r in rows),
            'at_most_16_training_tokens': sum(
                r['training_tokens'] <= BASELINE_CONTEXT for r in rows),
            'query_depth': histogram(r['query_depth'] for r in rows),
            'max_depth': histogram(r['max_depth'] for r in rows),
            'dependency_hops': histogram(r['dependency_hops'] for r in rows),
            'binding_distance': histogram(d for r in rows for d in r['binding_distances']),
            'names': histogram(c for r in rows for c in r['prompt'] if c in NAMES),
        }
    return {'version': GRAMMAR_VERSION, 'seed': seed, 'vocabulary': list(VOCAB),
            'bos': BOS, 'eos': EOS, 'max_prompt_tokens': MAX_PROMPT_TOKENS,
            'max_block_depth': MAX_BLOCK_DEPTH, 'splits': splits}


def accuracy(rows, is_correct):
    pairs = {}
    hits = 0
    for row in rows:
        hit = bool(is_correct(row))
        hits += hit
        pairs.setdefault(row['pair'], []).append(hit)
    if any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError('each contrast pair needs exactly two examples')
    return {'correct': hits, 'examples': len(rows),
            'both_correct': sum(all(pair) for pair in pairs.values()), 'pairs': len(pairs)}


def measure(rows, complete, next_logits):
    """Score EOS-terminated completion IDs and teacher-forced full-vocabulary logits."""
    exact = accuracy(rows, lambda row: list(complete([BOS] + encode(row['prompt']))) ==
                     encode(row['answer']) + [EOS])
    losses = []
    for row in rows:
        prefix = [BOS] + encode(row['prompt'])
        for target in encode(row['answer']) + [EOS]:
            logits = next_logits(prefix[:])
            if len(logits) != len(VOCAB) or not all(math.isfinite(x) for x in logits):
                raise ValueError('expected one finite logit per vocabulary token')
            shift = max(logits)
            losses.append(math.log(math.fsum(math.exp(x - shift) for x in logits))
                          + (shift - logits[target]))
            prefix.append(target)
    return {**exact, 'answer_tokens': len(losses),
            'answer_nll': math.fsum(losses) / len(losses) if losses else None}


def baselines(corpus):
    def scores(rows, textual):
        def correct(row):
            return str(interpret(parse(row['prompt']), textual=textual).value) == row['answer']

        return {**accuracy(rows, correct), 'by_task': {
            task: accuracy([row for row in rows if row['task'] == task], correct)
            for task in FAMILIES if any(row['task'] == task for row in rows)
        }}

    return {split: {'interpreter': scores(rows, False),
                    'textual_lookup': scores(rows, True)}
            for split, rows in corpus.items()}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--manifest-only', action='store_true')
    parser.add_argument('--baselines', action='store_true', help='include lookup/oracle scores')
    args = parser.parse_args()
    corpus = generate(args.seed)
    output = {'manifest': manifest(corpus, args.seed)}
    if not args.manifest_only:
        output['splits'] = corpus
    if args.baselines:
        output['baselines'] = baselines(corpus)
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
