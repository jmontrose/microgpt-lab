"""E09 nested training-budget checkpoints on the frozen E02 bracket task."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
from itertools import product
import json
import os
from pathlib import Path
import platform
import random
import struct
import sys
from time import perf_counter, process_time

import bracket_calibration as completion
import next_closer_experiment as closer
import relative_layout_experiment as relative
from baseline import VOCAB
from position_experiment import MODES, PositionGPT

BUDGETS = (400, 1600, 6400)
SEEDS = (1, 2, 3)
FRESH_TAIL = '((()))'


def pairs_from_flat(rows):
    return list(zip(rows[::2], rows[1::2], strict=True))


def summarize(cells):
    totals = {key: sum(cell[key] for cell in cells) for key in
              ('correct', 'examples', 'both_correct', 'pairs', 'next_closer_nll_sum')}
    return {**totals, 'accuracy': totals['correct'] / totals['examples'],
            'pair_accuracy': totals['both_correct'] / totals['pairs'],
            'next_closer_nll': totals['next_closer_nll_sum'] / totals['examples']}


def score_at_offset(model, pairs, offset):
    model.offset = offset
    return closer.measure(model, pairs)


def historical_probes(model, depth_tests, completions):
    familiar, depth4 = completions
    cells = []
    for (depth, suffix), pairs in depth_tests.items():
        for offset in closer.OFFSETS:
            cells.append({'depth': depth, 'suffix_pairs': suffix, 'offset': offset,
                          **summarize([score_at_offset(model, pairs, offset)])})
    model.offset = 0
    model.generation_limit = model.context
    deep = completion.measure(model, depth4)
    model.generation_limit = model.context - 2
    familiarity = []
    for offset in closer.OFFSETS:
        model.offset = offset
        familiarity.append({'offset': offset, **completion.measure(model, familiar)})
    return {'matched_length': cells, 'completion_familiar': familiarity,
            'completion_depth4': deep}


def clocks():
    return perf_counter(), process_time()


def elapsed(start):
    wall, cpu = clocks()
    return {'wall_seconds': wall - start[0], 'cpu_seconds': cpu - start[1]}


def config_run(config, budgets):
    seed, mode, shifted = config
    model = PositionGPT(seed, mode)
    sample = random.Random(seed + 1)
    shifts = random.Random(seed + 100)
    start = clocks()
    train, calibration, relative_tests = relative.splits()
    train_pairs = pairs_from_flat(train)
    _, _, depth_tests = closer.splits()
    _, _, familiar, depth4 = completion.splits()
    setup = elapsed(start)
    previous = tokens = 0
    seen = set()
    checkpoints, snapshots = [], {}
    for budget in budgets:
        start = clocks()
        interval_loss = interval_tokens = 0
        for _ in range(previous, budget):
            example = sample.choice(train)
            shift = shifts.randrange(3)
            model.offset = shift if shifted else 0
            loss, count = model.train(example)
            interval_loss += loss * count
            interval_tokens += count
            seen.add(example)
        training = elapsed(start)
        tokens += interval_tokens
        start = clocks()
        fit = summarize([score_at_offset(model, train_pairs, 0)])
        cal = [{'layout': layout, **summarize([score_at_offset(model, pairs, 0)])}
               for layout, pairs in calibration.items()]
        diagnostic = []
        for layout, pairs in relative_tests.items():
            tail, seen_layout = relative.LAYOUTS[layout]
            for offset in closer.OFFSETS:
                diagnostic.append({'layout': layout, 'offset': offset, 'tail': tail,
                                   'target_distance': len(tail) + 1, 'seen_layout': seen_layout,
                                   **summarize([score_at_offset(model, pairs, offset)])})
        historical = historical_probes(model, depth_tests, (familiar, depth4))
        evaluation = elapsed(start)
        snapshots[budget] = [parameter.data for parameter in model.parameters]
        checkpoints.append({
            'updates': budget, 'scored_training_tokens': tokens,
            'distinct_training_examples': len(seen), 'interval_updates': budget - previous,
            'interval_scored_tokens': interval_tokens, 'online_train_nll': interval_loss / interval_tokens,
            'training_fit': fit, 'calibration': summarize(cal), 'calibration_by_layout': cal,
            'relative_layout': diagnostic, 'earlier_probes': historical,
            'train_timing': {**training, 'examples_per_second': (budget - previous) / training['wall_seconds'],
                             'tokens_per_second': interval_tokens / training['wall_seconds']},
            'evaluation_timing': evaluation,
        })
        print(f'{seed=} {mode=} {shifted=} {budget=} train={training["wall_seconds"]:.1f}s '
              f'eval={evaluation["wall_seconds"]:.1f}s', file=sys.stderr, flush=True)
        previous = budget
    scalar_bytes = struct.calcsize('d')
    return ({
        'seed': seed, 'mode': mode, 'shift_training': shifted,
        'parameters': len(model.parameters), 'raw_weight_bytes_binary64': len(model.parameters) * scalar_bytes,
        'adam_moment_bytes_binary64': (len(model.m) + len(model.s)) * scalar_bytes,
        'data_build_timing': setup, 'checkpoints': checkpoints,
    }, snapshots)


def fresh_pairs():
    pairs = [pair for kinds in product(range(3), repeat=3)
             for pair in relative.contrast_group(FRESH_TAIL, kinds)]
    train, cal, test = relative.splits()
    fresh = {prompt for pair in pairs for prompt, _ in pair}
    historical = {prompt for cells in (cal, test) for rows in cells.values()
                  for pair in rows for prompt, _ in pair}
    historical.update(prompt for prompt, _ in train)
    if len(fresh) != 2 * len(pairs) or fresh & historical:
        raise ValueError('fresh layout is not isolated')
    return pairs


def adjacent_openers_logits(prompt):
    for first, second in zip(prompt, prompt[1:]):
        if first in completion.CLOSE and second in completion.CLOSE:
            target = completion.CLOSE[second]
            return [0.0 if token == target else float('-inf') for token in VOCAB]
    raise ValueError('no adjacent openers')


def evaluate_fresh(task):
    seed, mode, snapshot = task
    model = PositionGPT(seed, mode)
    for parameter, data in zip(model.parameters, snapshot, strict=True):
        parameter.data = data
    start = clocks()
    pairs = fresh_pairs()
    data_build = elapsed(start)
    start = clocks()
    metrics = [{'offset': offset, **summarize([score_at_offset(model, pairs, offset)])}
               for offset in closer.OFFSETS]
    return {'cells': metrics, 'data_build_timing': data_build, 'evaluation_timing': elapsed(start)}


def select_budget(calibration):
    def rank(row):
        return -row['pair_accuracy'], row['next_closer_nll'], row['updates']

    best = min(calibration, key=rank)
    close = [row for row in calibration if
             row['pair_accuracy'] >= best['pair_accuracy'] - 0.02 and
             row['next_closer_nll'] <= best['next_closer_nll'] + 0.02]
    return min(row['updates'] for row in close)


def extension_gate(rows, budgets, training_elapsed):
    if tuple(budgets) != BUDGETS or {row['seed'] for row in rows} != set(SEEDS):
        return None
    changes = []
    for mode, shifted in product(MODES, (False, True)):
        configs = [row for row in rows if row['mode'] == mode and row['shift_training'] == shifted]
        earlier, later = [summarize([r['checkpoints'][i]['calibration'] for r in configs])
                          for i in (1, 2)]
        changes.append({'mode': mode, 'shift_training': shifted,
                        'nll_improvement': earlier['next_closer_nll'] - later['next_closer_nll'],
                        'pair_accuracy_improvement': later['pair_accuracy'] - earlier['pair_accuracy']})
    # Live per-worker training walls include contention. Project using
    # measured aggregate wall rate, discounting non-training worker time.
    total_train = sum(c['train_timing']['wall_seconds'] for r in rows for c in r['checkpoints'])
    total_other = sum(r['data_build_timing']['wall_seconds'] +
                      sum(c['evaluation_timing']['wall_seconds'] for c in r['checkpoints'])
                      for r in rows)
    extension_seconds = training_elapsed * total_train / (total_train + total_other) * 3
    improving = any(c['nll_improvement'] >= 0.02 or c['pair_accuracy_improvement'] >= 0.02
                    for c in changes)
    return {'changes': changes, 'improving': improving, 'projected_additional_seconds': extension_seconds,
            'cost_limit_seconds': 1800, 'eligible': improving and extension_seconds <= 1800}


def run(budgets, seeds, jobs, output):
    configs = list(product(seeds, MODES, (False, True)))
    start = perf_counter()
    # Value graphs are acyclic and reclaimed by reference counting.
    with ProcessPoolExecutor(max_workers=jobs, initializer=gc.disable) as executor:
        pending = {executor.submit(config_run, config, budgets): config for config in configs}
        finished = {pending[future]: future.result() for future in as_completed(pending)}
        matrix_seconds = perf_counter() - start
        rows = [finished[config][0] for config in configs]
        calibration = [{'updates': budget, **summarize(
            [row['checkpoints'][i]['calibration'] for row in rows])} for i, budget in enumerate(budgets)]
        selected = select_budget(calibration)
        gate = extension_gate(rows, budgets, matrix_seconds)
        tasks = [(seed, mode, finished[seed, mode, shifted][1][selected])
                 for seed, mode, shifted in configs]
        for row, fresh in zip(rows, executor.map(evaluate_fresh, tasks), strict=True):
            row['fresh_layout_selected_checkpoint'] = fresh

    pairs = fresh_pairs()
    heuristics = {name: summarize([closer.score_pairs(pairs, predict)]) for name, predict in (
        ('capped_two', lambda prompt: relative.heuristic_logits(prompt, 2)),
        ('serial', relative.heuristic_logits), ('first_adjacent_openers', adjacent_openers_logits))}
    cpu_info = Path('/proc/cpuinfo')
    cpu = next((line.split(':', 1)[1].strip() for line in cpu_info.read_text().splitlines()
                if line.startswith('model name')), platform.processor()) if cpu_info.exists() else platform.processor()
    cpu_quota = Path('/sys/fs/cgroup/cpu.max')
    payload = {
        'budgets': budgets, 'seeds': seeds, 'workers': jobs,
        'hardware': {'cpu': cpu, 'visible_logical_cpus': os.cpu_count(),
                     'python': platform.python_version(), 'platform': platform.platform(),
                     'linux_cgroup_cpu_max': cpu_quota.read_text().strip() if cpu_quota.exists() else None,
                     'worker_cycle_collection': False},
        'matrix_wall_seconds': matrix_seconds, 'total_wall_seconds': perf_counter() - start,
        'relative_data_seed': relative.DATA_SEED, 'calibration_curve': calibration,
        'selected_budget': selected, 'extension_gate': gate,
        'fresh_layout': {'tail': FRESH_TAIL, 'target_distance': len(FRESH_TAIL) + 1,
                         'heuristics': heuristics},
        'results': rows,
    }
    output.write_text(json.dumps(payload, separators=(',', ':'), allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budgets', type=int, nargs='+', default=BUDGETS)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--output', type=Path, default=Path('results/E09.json'))
    args = parser.parse_args()
    if (args.budgets[0] < 1 or list(args.budgets) != sorted(set(args.budgets)) or
            args.jobs < 1 or len(args.seeds) != len(set(args.seeds))):
        parser.error('use increasing positive budgets, distinct seeds, and a positive worker count')
    run(**vars(args))
