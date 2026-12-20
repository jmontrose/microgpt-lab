"""Cross scope depth with declaration and query position IDs on the E06 corpus."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import product
import json
from pathlib import Path
import re
import sys
import time

from scope_binding_experiment import (
    ARMS, CHECKPOINTS, CONTEXT, DATA_SEED, SEEDS, ScopeGPT, metrics, preflight, splits,
)
from structural_bracket_experiment import training_stream

QUERY_SLOTS = {'early': 40, 'late': 41}  # query name ID, counting BOS at zero
NATIVE = {2: 'late', 3: 'early'}
STATEMENTS = re.compile(r'[a-f]=[0-9];|\?[a-f];')


def statement_positions(prompt):
    """Token indices, including BOS, for the non-root declarations and query."""
    return [index for match in list(STATEMENTS.finditer(prompt))[2:]
            for index in range(match.start() + 1, match.end() + 1)]


def position_ids(prompt, slot):
    query_name = prompt.index('?') + 2
    shift = QUERY_SLOTS[slot] - query_name
    positions = list(range(len(prompt) + 1))
    for index in statement_positions(prompt):
        positions[index] += shift
    return positions


def geometry_checks(evaluation):
    for (_, depth, _), pairs in evaluation.items():
        for pair in pairs:
            first, second = (prompt for prompt, _ in pair)
            changed = statement_positions(first)
            if changed != statement_positions(second) or len(changed) != 27:
                raise ValueError('inconsistent statement positions')
            for slot, query_slot in QUERY_SLOTS.items():
                positions = position_ids(first, slot)
                actual_changes = [i for i, position in enumerate(positions) if position != i]
                if (positions != position_ids(second, slot)
                        or positions[first.index('?') + 2] != query_slot
                        or len(positions) != CONTEXT
                        or not all(0 <= p < CONTEXT for p in positions)
                        or actual_changes != ([] if slot == NATIVE[depth] else changed)):
                    raise ValueError('unexpected position change')

    for boundary, distance, slot in product((0, 1), (15, 19), QUERY_SLOTS):
        shallow, deep = (evaluation[boundary, depth, distance] for depth in (2, 3))
        for pair_a, pair_b in zip(shallow, deep, strict=True):
            for (a, answer_a), (b, answer_b) in zip(pair_a, pair_b, strict=True):
                ids_a, ids_b = position_ids(a, slot), position_ids(b, slot)
                statements_a, statements_b = statement_positions(a), statement_positions(b)
                if (answer_a != answer_b
                        or [(a[i - 1], ids_a[i]) for i in statements_a]
                        != [(b[i - 1], ids_b[i]) for i in statements_b]):
                    raise ValueError('depth contrast changed statement embeddings')


def measure(model, evaluation):
    rows = []
    for (boundary, depth, distance), pairs in evaluation.items():
        for slot in QUERY_SLOTS:
            def predict(prompt, nonce):
                positions = position_ids(prompt, slot)
                return [v.data for v in model.answer_logits(prompt, nonce, positions)]
            rows.append({'boundary_slot': boundary, 'depth': depth, 'distance': distance,
                         'slot': slot, **metrics(pairs, predict)})
    return rows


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
            cells = measure(model, evaluation)
            rows.append({'steps': step, 'training_inputs': CONTEXT * step,
                         'training_targets': step, 'cells': cells})
            print(f'Seed {seed} {arm}: {step} updates', file=sys.stderr, flush=True)
    return {'seed': seed, 'arm': arm, 'parameters': len(model.parameters),
            'stream_sha256': hashlib.sha256(json.dumps(stream).encode()).hexdigest(),
            'wall_seconds_including_evaluation': time.monotonic() - start, 'checkpoints': rows}


def verify_archive(rows, archive):
    originals = {(row['seed'], row['arm']): row for row in archive['results']}
    matched = 0
    for row in rows:
        original = originals[row['seed'], row['arm']]
        if (row['parameters'] != original['parameters']
                or (row['checkpoints'][-1]['steps'] == original['checkpoints'][-1]['steps']
                    and row['stream_sha256'] != original['stream_sha256'])):
            raise ValueError('training metadata does not match E06')
        archived = {cp['steps']: cp for cp in original['checkpoints']}
        for checkpoint in row['checkpoints']:
            prior = archived[checkpoint['steps']]
            native = [{key: value for key, value in cell.items() if key != 'slot'}
                      for cell in checkpoint['cells'] if cell['slot'] == NATIVE[cell['depth']]]
            if {**checkpoint, 'cells': native} != prior:
                raise ValueError(f"E06 replay mismatch for seed {row['seed']} {row['arm']}")
            matched += len(native)
    return matched


def run(checkpoints, jobs, archive):
    train, evaluation = splits()
    geometry_checks(evaluation)
    checks = preflight(train, evaluation)
    if checks != archive['preflight']:
        raise ValueError('scope corpus controls do not match E06')
    with ProcessPoolExecutor(max_workers=jobs) as executor:
        rows = list(executor.map(train_configuration, product(SEEDS, ARMS, (checkpoints,))))
    matched = verify_archive(rows, archive)
    return {'data_seed': DATA_SEED, 'archive_cells_matched': matched, 'results': rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', nargs='+', type=int, choices=CHECKPOINTS,
                        default=CHECKPOINTS)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--archive', type=Path, default=Path('results/E06-scope.json'))
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    if args.jobs < 1 or sorted(set(args.checkpoints)) != list(args.checkpoints):
        parser.error('jobs must be positive and checkpoints must be increasing')
    if args.preflight_only:
        train, evaluation = splits()
        geometry_checks(evaluation)
        result = preflight(train, evaluation)
    else:
        result = run(args.checkpoints, args.jobs, json.loads(args.archive.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
