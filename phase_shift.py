"""Phase-shifting workload: request shares are (nearly) equal, so only the order is informative.

  python phase_shift.py run      --out results/phase_shift
  python phase_shift.py validate --out results/phase_shift

Each 500-request episode is a chain of 10-request phases. A phase requests one model pair
only (five requests each, random order inside the phase). The pair cycles AB -> BC -> CA from
a random start, so every model appears in two of three phases. The shuffled twin keeps the
request multiset and destroys the phases. Environment, policies, Q-learning settings, split
sizes and statistics are those of the main experiment; seeds 20-29 are new.
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from cache_rl import (NAMES, LRU, Frequency, Predictor, QLearning, mean_ci, optimum, read_csv, run,
                      write_csv)
from followup import CostOnly, Planner, TrainFreq, load_q, save_q, source_sha256

PAIRS = ((0, 1), (1, 2), (2, 0))
CONFIG = dict(seed_start=20, seeds=10, length=500, phase=10, train_episodes=160, validation_episodes=12,
              test_episodes=30, costs={'equal': [100, 100, 100], 'weighted': [50, 150, 300], 'reversed': [300, 150, 50]})
OFFSET = {'train': 500_000_000, 'validation': 600_000_000, 'test': 700_000_000}
EXPLORATION = 800_000_000
POLICIES = ['LRU', 'Frequency', 'CostOnly', 'TrainFreq', 'Predictor', 'Plan3_d2', 'Q', 'Q_no_history', 'Oracle']
BASELINES = ['LRU', 'Frequency', 'CostOnly', 'TrainFreq', 'Predictor', 'Plan3_d2', 'Q_no_history']


def phase_workload(seed, length=500, phase=10):
    rng = random.Random(seed)
    k = rng.randrange(3)
    sequence = []
    while len(sequence) < length:
        block = list(PAIRS[k % 3]) * (phase // 2)
        rng.shuffle(block)
        sequence.extend(block)
        k += 1
    sequence = sequence[:length]
    shuffled = sequence.copy()
    rng.shuffle(shuffled)
    return sequence, shuffled


def dataset(split, seed, count, config=CONFIG):
    return [phase_workload(OFFSET[split] + seed * 100_000 + i, config['length'], config['phase']) for i in range(count)]


def splits(seed, config=CONFIG):
    return {s: dataset(s, seed, config[f'{s}_episodes'], config) for s in ('train', 'validation', 'test')}


def text(sequence):
    return ''.join(NAMES[x] for x in sequence)


def experiment(out):
    out = Path(out)
    if (out / 'metrics.csv').exists():
        raise SystemExit('Refusing to overwrite existing experiment; choose a new --out directory')
    out.mkdir(parents=True, exist_ok=True)
    config = CONFIG
    start, cpu_start = time.perf_counter(), time.process_time()
    rows, selections, workloads, shares = [], [], [], []
    for seed in range(config['seed_start'], config['seed_start'] + config['seeds']):
        data = splits(seed)
        for split, pairs in data.items():
            workloads += [dict(seed=seed, split=split, episode=i, ordered=text(a), shuffled=text(b)) for i, (a, b) in enumerate(pairs)]
        counts = Counter(x for a, _ in data['train'] for x in a)
        shares.append(dict(seed=seed, **{f'train_share_{NAMES[m]}': counts[m] / sum(counts.values()) for m in range(3)}))
        for cost_name, costs in config['costs'].items():
            for order_index, order in enumerate(['ordered', 'shuffled']):
                condition = f'{order}_{cost_name}'
                tick = time.perf_counter()
                train, validation, test = [[p[order_index] for p in data[s]] for s in ('train', 'validation', 'test')]
                scores = {w: statistics.mean(run(Frequency(w), seq, costs)[0]['mean_cost'] for seq in validation) for w in (5, 10, 20)}
                window = min(scores, key=lambda w: (scores[w], w))
                selections += [dict(seed=seed, condition=condition, family='Frequency', parameter='window', value=w,
                                    validation_cost=s, selected=w == window) for w, s in scores.items()]
                policies = {'LRU': LRU(), 'Frequency': Frequency(window), 'CostOnly': CostOnly(), 'TrainFreq': TrainFreq(train),
                            'Predictor': Predictor(train), 'Plan3_d2': Planner(train, 2)}
                for label, history in (('Q', True), ('Q_no_history', False)):
                    candidates = {}
                    for gamma in (0., .9, .99):
                        model = QLearning(gamma, history)
                        score = model.train(train, costs, EXPLORATION + seed, [len(train)], validation)[-1][1]
                        candidates[gamma] = (score, model)
                        policies[f'{label}_gamma{gamma:g}'] = model
                    best = min(candidates, key=lambda g: (candidates[g][0], g))
                    policies[label] = candidates[best][1]
                    save_q(candidates[best][1], out / 'q_tables' / f'{condition}_{label}_seed{seed}.json')
                    selections += [dict(seed=seed, condition=condition, family=label, parameter='gamma', value=g,
                                        validation_cost=s, selected=g == best) for g, (s, _) in candidates.items()]
                # Hyperparameters are locked here; test episodes never feed selection or training.
                for episode, sequence in enumerate(test):
                    optimal = optimum(sequence, costs)
                    for name, policy in policies.items():
                        m = run(policy, sequence, costs)[0]
                        assert m['total_cost'] >= optimal
                        rows.append(dict(seed=seed, condition=condition, episode=episode, policy=name, **m,
                                         optimal_cost=optimal / config['length'], gap=(m['total_cost'] - optimal) / config['length']))
                    rows.append(dict(seed=seed, condition=condition, episode=episode, policy='Oracle', total_cost=optimal,
                                     mean_cost=optimal / config['length'], hit_rate='', misses_A='', cost_A='', misses_B='',
                                     cost_B='', misses_C='', cost_C='', optimal_cost=optimal / config['length'], gap=0.))
                print(f'seed={seed} {condition} done ({time.perf_counter() - tick:.2f}s)', flush=True)
    write_csv(out / 'metrics.csv', rows)
    write_csv(out / 'selection.csv', selections)
    write_csv(out / 'workloads.csv', workloads)
    write_csv(out / 'train_shares.csv', shares)
    meta = dict(created='2026-12-08', note='Designed after the main results; design fixed in PROTOCOL.md before this run.',
                config=config, seed_offsets=OFFSET, exploration_seed_offset=EXPLORATION,
                elapsed_seconds=time.perf_counter() - start, cpu_seconds=time.process_time() - cpu_start,
                python=platform.python_version(), platform=platform.platform(), cpu=platform.processor(),
                source_sha256={f: source_sha256(f) for f in ('cache_rl.py', 'followup.py', 'phase_shift.py')})
    (out / 'metadata.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
    summarize(out)


def summarize(out):
    out = Path(out)
    groups = defaultdict(list)
    for r in read_csv(out / 'metrics.csv'):
        groups[r['condition'], r['policy'], int(r['seed'])].append(r)
    seeds = {k: {m: statistics.mean(float(x[m]) for x in g) for m in ('mean_cost', 'gap', 'hit_rate') if g[0][m] != ''}
             for k, g in groups.items()}
    seed_ids = sorted({s for _, _, s in seeds})
    conditions = [f'{o}_{c}' for c in CONFIG['costs'] for o in ('ordered', 'shuffled')]
    policies = POLICIES + sorted({p for _, p, _ in seeds} - set(POLICIES))
    summary, paired = [], []
    for c in conditions:
        for p in policies:
            avg, lo, hi = mean_ci([seeds[c, p, s]['mean_cost'] for s in seed_ids])
            hits = [seeds[c, p, s]['hit_rate'] for s in seed_ids if 'hit_rate' in seeds[c, p, s]]
            summary.append(dict(condition=c, policy=p, n=len(seed_ids), mean_cost=avg, ci_low=lo, ci_high=hi,
                                gap=statistics.mean(seeds[c, p, s]['gap'] for s in seed_ids),
                                hit_rate=statistics.mean(hits) if hits else ''))
        for b in BASELINES:
            avg, lo, hi = mean_ci([seeds[c, 'Q', s]['mean_cost'] - seeds[c, b, s]['mean_cost'] for s in seed_ids])
            paired.append(dict(condition=c, contrast=f'Q - {b}', n=len(seed_ids), difference=avg, ci_low=lo, ci_high=hi,
                               conclusion='unclear' if lo <= 0 <= hi else ('Q_lower' if hi < 0 else 'Q_higher')))
    write_csv(out / 'summary.csv', summary)
    write_csv(out / 'paired_comparisons.csv', paired)
    write_csv(out / 'seed_means.csv', [dict(condition=c, policy=p, seed=s, **v) for (c, p, s), v in sorted(seeds.items())])


def boundary_decisions(out, config=CONFIG):
    """Ordered, equal costs: how often a full-cache miss evicts the model absent from the new pair."""
    outside = {2: 0, 0: 1, 1: 2}  # a miss on C opens phase BC, on A phase CA, on B phase AB
    counts = Counter()
    costs = config['costs']['equal']
    for seed in range(config['seed_start'], config['seed_start'] + config['seeds']):
        data = splits(seed, config)
        train = [a for a, _ in data['train']]
        policies = {'LRU': LRU(), 'Predictor': Predictor(train), 'Plan3_d2': Planner(train, 2),
                    'Q': load_q(Path(out) / 'q_tables' / f'ordered_equal_Q_seed{seed}.json')}
        for sequence, _ in data['test']:
            for name, policy in policies.items():
                for row in run(policy, sequence, costs, True)[1]:
                    if row['evicted']:
                        counts[name, 'decisions'] += 1
                        counts[name, 'keeps_new_pair'] += row['evicted'] == NAMES[outside[NAMES.index(row['request'])]]
    return [dict(condition='ordered_equal', policy=p, full_miss_decisions=counts[p, 'decisions'],
                 keeps_new_pair=counts[p, 'keeps_new_pair'], rate=counts[p, 'keeps_new_pair'] / counts[p, 'decisions'])
            for p in ('LRU', 'Predictor', 'Plan3_d2', 'Q')]


def validate(out):
    """Regenerate the workloads, recompute Oracle and replay every saved Q table."""
    out = Path(out)
    config = json.loads((out / 'metadata.json').read_text(encoding='utf-8'))['config']
    stored = {(int(r['seed']), r['split'], int(r['episode'])): (r['ordered'], r['shuffled']) for r in read_csv(out / 'workloads.csv')}
    rows = {(int(r['seed']), r['condition'], int(r['episode']), r['policy']): r for r in read_csv(out / 'metrics.csv')}
    overlap = replayed = below = mismatch = 0
    for seed in range(config['seed_start'], config['seed_start'] + config['seeds']):
        data = splits(seed, config)
        seen = defaultdict(set)
        for split, pairs in data.items():
            for i, (a, b) in enumerate(pairs):
                assert stored[seed, split, i] == (text(a), text(b)), (seed, split, i)
                assert Counter(a) == Counter(b)
                seen[split] |= {text(a), text(b)}
        overlap += len(seen['train'] & seen['test']) + len(seen['train'] & seen['validation']) + len(seen['validation'] & seen['test'])
        for cost_name, costs in config['costs'].items():
            for order_index, order in enumerate(['ordered', 'shuffled']):
                condition = f'{order}_{cost_name}'
                tables = {label: load_q(out / 'q_tables' / f'{condition}_{label}_seed{seed}.json') for label in ('Q', 'Q_no_history')}
                for episode, pair in enumerate(data['test']):
                    sequence = pair[order_index]
                    optimal = optimum(sequence, costs)
                    assert optimal == int(rows[seed, condition, episode, 'Oracle']['total_cost'])
                    for label, table in tables.items():
                        assert run(table, sequence, costs)[0]['total_cost'] == int(rows[seed, condition, episode, label]['total_cost'])
                        replayed += 1
    boundary = boundary_decisions(out, config)
    write_csv(out / 'boundary_decisions.csv', boundary)
    for (seed, condition, episode, policy), r in rows.items():
        if policy == 'Oracle':
            continue
        costs = config['costs'][condition.split('_', 1)[1]]
        below += float(r['total_cost']) < float(r['optimal_cost']) * config['length'] - 1e-9
        mismatch += int(r['total_cost']) != sum(int(r['misses_' + x]) * costs[i] for i, x in enumerate(NAMES))
    result = dict(status='PASS' if overlap == below == mismatch == 0 else 'FAIL', metric_rows=len(rows),
                  workloads_regenerated=len(stored), split_overlaps=overlap, q_table_replays=replayed,
                  online_below_oracle_rows=below, miss_cost_sum_mismatches=mismatch)
    (out / 'validation.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    assert result['status'] == 'PASS'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['run', 'summarize', 'validate'])
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    {'run': experiment, 'summarize': summarize, 'validate': validate}[args.command](args.out)
