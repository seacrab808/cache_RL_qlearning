"""Additional experiments on the saved evaluation workloads of results/main and results/sensitivity.

  python followup.py run      --out results/followup [--main results/main --sensitivity results/sensitivity]
  python followup.py validate --out results/followup

CostOnly        on a full-cache miss, evict the cheapest resident model (ties -> LRU)
TrainFreq       evict the resident with the smallest (request count over all training
                workloads) x cost; ties -> smallest model ID, as in Frequency
Plan3_d1..d3    same request context as Q (current + two previous requests); next-request
                probabilities from the training workloads; depth-d expected-cost lookahead
Q_gamma0        gamma=0 table rebuilt with the same seed and data for the behaviour analysis;
                its costs must match the stored Q_gamma0 rows
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from cache_rl import (AUTO, MODELS, NAMES, LRU, Predictor, QLearning, dataset, legal, mean_ci,
                      optimum, read_csv, run, state, write_csv)

DEFAULT_SOURCES = {'main': 'results/main', 'sensitivity': 'results/sensitivity'}
POLICY_ORDER = ['LRU', 'Frequency', 'TrainFreq', 'Predictor', 'CostOnly', 'Q', 'Q_gamma0',
                'Plan3_d1', 'Plan3_d2', 'Plan3_d3', 'Oracle']


class CostOnly:
    """Evict the cheapest resident; equal costs fall back to LRU (cache[0] is least recent)."""
    def choose(self, cache, request, history, costs):
        actions = legal(cache, request)
        if actions == (AUTO,):
            return AUTO
        return min(cache, key=lambda m: (costs[m], cache.index(m)))


class TrainFreq:
    """Evict the resident with the smallest training-wide request count x cost (ties -> smallest ID)."""
    def __init__(self, sequences):
        self.counts = Counter(x for sequence in sequences for x in sequence)

    def choose(self, cache, request, history, costs):
        actions = legal(cache, request)
        if actions == (AUTO,):
            return AUTO
        return min(actions, key=lambda a: (self.counts[a] * costs[a], a))


class Planner:
    """Expected-cost lookahead with the same request context as Q.

    context = current request + up to `context_length - 1` previous requests (Q sees 3).
    Back-off drops the oldest request until the context was seen in training.
    Depth 1 minimises P(evicted model is next) * cost, i.e. the Predictor rule.
    Ties -> smallest model ID, matching Predictor.
    """
    def __init__(self, sequences, depth, context_length=3):
        self.depth, self.k = depth, context_length
        self.counts = defaultdict(Counter)
        for sequence in sequences:
            for i, request in enumerate(sequence):
                for k in range(min(i, self.k) + 1):
                    self.counts[tuple(sequence[i-k:i])][request] += 1
        self.memo = {}

    def distribution(self, context):
        context = tuple(context[-self.k:])
        while context not in self.counts and context:
            context = context[1:]
        counts = self.counts[context]
        total = sum(counts.values())
        return [(x, Fraction(n, total)) for x, n in sorted(counts.items())]

    def value(self, resident, context, depth, costs):
        """Minimum expected cost of the next `depth` requests from a resident set."""
        if depth == 0:
            return Fraction(0)
        key = (resident, tuple(context[-self.k:]), depth, tuple(costs))
        if key not in self.memo:
            total = Fraction(0)
            for x, p in self.distribution(context):
                nxt = tuple(context[-self.k:]) + (x,)
                if x in resident:
                    v = self.value(resident, nxt, depth - 1, costs)
                elif len(resident) < 2:
                    v = costs[x] + self.value(resident | {x}, nxt, depth - 1, costs)
                else:
                    v = costs[x] + min(self.value((resident - {b}) | {x}, nxt, depth - 1, costs) for b in resident)
                total += p * v
            self.memo[key] = total
        return self.memo[key]

    def choose(self, cache, request, history, costs):
        actions = legal(cache, request)
        if actions == (AUTO,):
            return AUTO
        context = tuple((history + [request])[-self.k:])
        return min(actions, key=lambda a: (self.value((frozenset(cache) - {a}) | {request}, context, self.depth, costs), a))


def source_sha256(path):
    """LF-normalised hash (git autocrlf may check files out with CRLF on Windows)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def file_hashes(path):
    """Raw and LF-normalised hashes; a stored hash written on either platform matches one of them."""
    data = Path(path).read_bytes()
    return {hashlib.sha256(data).hexdigest(), hashlib.sha256(data.replace(b'\r\n', b'\n')).hexdigest()}


def source_dirs(out):
    """Source result folders recorded by `run` (stored as POSIX paths)."""
    meta = json.loads((Path(out) / 'metadata.json').read_text(encoding='utf-8'))
    return {name: Path(info['path'].replace('\\', '/')) for name, info in meta['sources'].items()}


def load_q(path):
    def tree(v):
        return tuple(tree(x) for x in v) if isinstance(v, list) else v
    table = json.loads(Path(path).read_text(encoding='utf-8'))
    q = QLearning(table['gamma'], table['with_history'])
    for e in table['entries']:
        key = (tree(e['state']), e['action'])
        q.q[key] = e['value']
        q.visits[key] = e['visits']
    return q


def save_q(q, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(dict(gamma=q.gamma, with_history=q.with_history, tie_break='smallest model ID',
                                          entries=[dict(state=s, action=a, value=v, visits=q.visits[s, a])
                                                   for (s, a), v in sorted(q.q.items())]), indent=1), encoding='utf-8')


def load_workloads(src, config):
    """Stored workloads, checked against regeneration from the seed."""
    data = defaultdict(dict)
    for row in read_csv(src / 'workloads.csv'):
        seq = ([NAMES.index(c) for c in row['ordered']], [NAMES.index(c) for c in row['shuffled']])
        data[int(row['seed']), row['split']][int(row['episode'])] = seq
    out = {}
    for (seed, split), episodes in data.items():
        pairs = [episodes[i] for i in range(len(episodes))]
        regenerated = dataset(split, seed, len(pairs), config['length'])
        assert [tuple(map(list, p)) for p in regenerated] == [tuple(p) for p in pairs], (seed, split)
        out[seed, split] = pairs
    return out


def decision_trace(q, sequence, costs):
    """Every full-cache miss of `q` along its own trajectory, with both rules on the same state."""
    cache, history, rows = (), [], []
    for i, request in enumerate(sequence):
        actions = legal(cache, request)
        action = q.choose(cache, request, history, costs)
        if actions != (AUTO,):
            s = state(cache, request, history, q.with_history)
            visited = [q.visits[(s, a)] > 0 for a in actions]
            rows.append(dict(step=i, cache=''.join(NAMES[x] for x in cache), request=NAMES[request],
                             chosen=NAMES[action], smallest_id=NAMES[min(actions)],
                             cheapest=NAMES[CostOnly().choose(cache, request, history, costs)],
                             q_values='|'.join(f"{q.q.get((s, a), 0.):.6g}" for a in actions),
                             visited='|'.join('1' if v else '0' for v in visited)))
        after = list(cache)
        if request in after:
            after.remove(request)
        elif action != AUTO:
            after.remove(action)
        cache = tuple(after + [request])
        history.append(request)
    return rows


def visit_class(visited):
    return {'1|1': 'both_visited', '0|0': 'none_visited'}.get(visited, 'one_visited')


def experiment(out, source_paths=None):
    out = Path(out)
    source_paths = {name: Path(p) for name, p in (source_paths or DEFAULT_SOURCES).items()}
    if (out / 'metrics.csv').exists():
        raise SystemExit('Refusing to overwrite existing follow-up; choose a new --out directory')
    out.mkdir(parents=True, exist_ok=True)
    start, cpu_start = time.perf_counter(), time.process_time()
    rows, lru_checks, freq_checks, timings = [], [], [], []
    decisions = Counter()
    sources = {}
    for name, src in source_paths.items():
        meta = json.loads((src / 'metadata.json').read_text(encoding='utf-8'))
        config = meta['config']
        sources[name] = dict(path=src.as_posix(), metrics_sha256=source_sha256(src / 'metrics.csv'), config=config)
        stored = {(int(r['seed']), r['condition'], int(r['episode']), r['policy']): r for r in read_csv(src / 'metrics.csv')}
        workloads = load_workloads(src, config)
        first = config.get('seed_start', 0)
        for seed in range(first, first + config['seeds']):
            for cost_name, costs in config['costs'].items():
                for order_index, order in enumerate(['ordered', 'shuffled']):
                    condition = f'{order}_{cost_name}'
                    tick, cpu_tick = time.perf_counter(), time.process_time()
                    train, test = [[p[order_index] for p in workloads[seed, split]] for split in ('train', 'test')]
                    # Same seed and data as the main run; checkpoints do not use the RNG.
                    q0 = QLearning(0., True)
                    q0.train(train, costs, 400_000_000 + seed, [], [])
                    save_q(q0, out / 'q_tables_gamma0' / f'{condition}_Q_gamma0_seed{seed}.json')
                    q_sel = load_q(src / 'q_tables' / f'{condition}_Q_seed{seed}.json')
                    new = {'CostOnly': CostOnly(), 'TrainFreq': TrainFreq(train), 'Q_gamma0_replay': q0, 'Q_replay': q_sel,
                           'Predictor2_d1_check': Planner(train, 1, context_length=2),
                           'Plan3_d1': Planner(train, 1), 'Plan3_d2': Planner(train, 2), 'Plan3_d3': Planner(train, 3)}
                    for episode, sequence in enumerate(test):
                        optimal = optimum(sequence, costs)
                        detailed = {}
                        assert optimal == int(stored[seed, condition, episode, 'Oracle']['total_cost'])
                        for policy_name, policy in new.items():
                            m, logs = run(policy, sequence, costs, detailed=policy_name in ('CostOnly', 'TrainFreq', 'Plan3_d2'))
                            detailed[policy_name] = logs
                            assert m['total_cost'] >= optimal
                            assert m['total_cost'] == sum(m['cost_' + x] for x in NAMES)
                            target = {'Q_gamma0_replay': 'Q_gamma0', 'Q_replay': 'Q', 'Predictor2_d1_check': 'Predictor'}.get(policy_name)
                            if target:
                                assert m['total_cost'] == int(stored[seed, condition, episode, target]['total_cost']), (policy_name, seed, condition, episode)
                                continue
                            rows.append(dict(experiment=name, seed=seed, condition=condition, episode=episode, policy=policy_name,
                                             **m, optimal_cost=optimal / config['length'], gap=(m['total_cost'] - optimal) / config['length']))
                            if policy_name == 'CostOnly' and cost_name == 'equal':
                                lru_logs = run(LRU(), sequence, costs, True)[1]
                                same = sum(a['action'] == b['action'] and a['cache_after'] == b['cache_after'] for a, b in zip(logs, lru_logs))
                                lru_checks.append(dict(seed=seed, condition=condition, episode=episode, requests=len(logs), identical_requests=same))
                        a, b = detailed['TrainFreq'], detailed['Plan3_d2']
                        freq_checks.append(dict(seed=seed, condition=condition, episode=episode, requests=len(a),
                                                identical_requests=sum(x['action'] == y['action'] and x['cache_after'] == y['cache_after'] for x, y in zip(a, b))))
                        for label, q in [('Q_gamma0', q0), ('Q', q_sel)]:
                            for d in decision_trace(q, sequence, costs):
                                decisions[name, seed, condition, label, q.gamma, d['cache'], d['request'], d['chosen'],
                                          d['smallest_id'], d['cheapest'], visit_class(d['visited'])] += 1
                    timings.append(dict(experiment=name, seed=seed, condition=condition,
                                        seconds=time.perf_counter() - tick, cpu_seconds=time.process_time() - cpu_tick))
                    print(f'{name} seed={seed} {condition} done ({timings[-1]["seconds"]:.2f}s)', flush=True)
    write_csv(out / 'metrics.csv', rows)
    fields = ['experiment', 'seed', 'condition', 'policy', 'gamma', 'cache_lru_to_mru', 'request', 'chosen',
              'smallest_id', 'cheapest', 'visit_class']
    write_csv(out / 'decisions.csv', [dict(zip(fields, k), count=n) for k, n in sorted(decisions.items())])
    write_csv(out / 'costonly_vs_lru_equal.csv', lru_checks)
    write_csv(out / 'trainfreq_vs_plan3_d2.csv', freq_checks)
    write_csv(out / 'timing.csv', timings)
    meta = dict(created='2026-12-04', note='Additional experiments designed after the main results.',
                sources=sources, elapsed_seconds=time.perf_counter() - start, cpu_seconds=time.process_time() - cpu_start,
                source_sha256={f: source_sha256(f) for f in ['cache_rl.py', 'followup.py']})
    import platform
    meta.update(python=platform.python_version(), platform=platform.platform(), cpu=platform.processor())
    (out / 'metadata.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
    summarize(out)


def combined_seed_means(out):
    """Seed means keyed by (condition, policy, seed); stored policies + new ones, matched by keys."""
    out = Path(out)
    metrics = ['mean_cost', 'gap', 'optimal_cost', 'hit_rate', 'misses_A', 'misses_B', 'misses_C', 'cost_A', 'cost_B', 'cost_C']
    groups = defaultdict(list)
    keys = defaultdict(set)
    for name, src in source_dirs(out).items():
        for r in read_csv(src / 'metrics.csv'):
            if r['policy'] in ('LRU', 'Frequency', 'Predictor', 'Q', 'Q_gamma0', 'Oracle'):
                groups[r['condition'], r['policy'], int(r['seed'])].append(r)
                keys[r['condition'], r['policy']].add((int(r['seed']), int(r['episode'])))
    for r in read_csv(out / 'metrics.csv'):
        groups[r['condition'], r['policy'], int(r['seed'])].append(r)
        keys[r['condition'], r['policy']].add((int(r['seed']), int(r['episode'])))
    # Every policy must cover exactly the same (seed, episode) keys within a condition.
    for condition in {c for c, _ in keys}:
        ref = keys[condition, 'LRU']
        for (c, p), k in keys.items():
            if c == condition:
                assert k == ref, (condition, p)
    seeds = {}
    for key, group in groups.items():
        seeds[key] = {m: statistics.mean(float(x[m]) for x in group) for m in metrics if group[0][m] != ''}
    return seeds


def summarize(out):
    out = Path(out)
    seeds = combined_seed_means(out)
    conditions = ['ordered_equal', 'shuffled_equal', 'ordered_weighted', 'shuffled_weighted', 'ordered_reversed', 'shuffled_reversed']
    seed_ids = sorted({s for (_, _, s) in seeds})
    summary, paired = [], []
    for c in conditions:
        for p in POLICY_ORDER:
            row = dict(condition=c, policy=p, n=len(seed_ids))
            for m in ['mean_cost', 'gap', 'hit_rate', 'misses_A', 'misses_B', 'misses_C', 'cost_A', 'cost_B', 'cost_C']:
                vals = [seeds[c, p, s][m] for s in seed_ids if m in seeds[c, p, s]]
                if vals:
                    avg, lo, hi = mean_ci(vals)
                    row[m] = avg
                    if m in ('mean_cost', 'gap'):
                        row[m + '_ci_low'], row[m + '_ci_high'] = lo, hi
                else:
                    row[m] = ''
                    if m in ('mean_cost', 'gap'):
                        row[m + '_ci_low'] = row[m + '_ci_high'] = ''
            summary.append(row)
        contrasts = [('Q', 'TrainFreq'), ('TrainFreq', 'CostOnly'), ('TrainFreq', 'LRU'), ('TrainFreq', 'Predictor'),
                     ('Plan3_d2', 'TrainFreq'), ('Q', 'CostOnly'), ('Q_gamma0', 'CostOnly'), ('Q', 'Q_gamma0'),
                     ('Q', 'LRU'), ('Q', 'Frequency'), ('Q', 'Predictor'),
                     ('CostOnly', 'LRU'), ('CostOnly', 'Frequency'), ('CostOnly', 'Predictor'),
                     ('Plan3_d1', 'Predictor'), ('Plan3_d2', 'Plan3_d1'), ('Plan3_d3', 'Plan3_d1'), ('Plan3_d3', 'Plan3_d2'),
                     ('Q', 'Plan3_d1'), ('Q', 'Plan3_d2'), ('Q', 'Plan3_d3')]
        for a, b in contrasts:
            for metric in ['mean_cost', 'cost_A', 'cost_B', 'cost_C', 'misses_A', 'misses_B', 'misses_C']:
                if metric != 'mean_cost' and (a, b) not in [('Q', 'CostOnly'), ('Q_gamma0', 'CostOnly'), ('Q', 'Predictor'), ('CostOnly', 'Predictor')]:
                    continue
                vals = [seeds[c, a, s][metric] - seeds[c, b, s][metric] for s in seed_ids]
                avg, lo, hi = mean_ci(vals)
                paired.append(dict(condition=c, contrast=f'{a} - {b}', metric=metric, n=len(vals), difference=avg, ci_low=lo, ci_high=hi,
                                   conclusion='unclear' if lo <= 0 <= hi else ('first_lower' if hi < 0 else 'first_higher')))
    write_csv(out / 'summary.csv', summary)
    write_csv(out / 'paired_comparisons.csv', paired)
    write_csv(out / 'seed_means.csv', [dict(condition=c, policy=p, seed=s, **v) for (c, p, s), v in sorted(seeds.items())])

    # Agreement of each policy with both rules on the same full-miss states.
    decisions = read_csv(out / 'decisions.csv')
    for d in decisions:
        d['count'] = int(d['count'])
    agree = []
    for c in conditions:
        for policy in ['Q_gamma0', 'Q']:
            subset = [d for d in decisions if d['condition'] == c and d['policy'] == policy]
            n = sum(d['count'] for d in subset)
            per_seed = defaultdict(list)
            for d in subset:
                per_seed[int(d['seed'])].append(d)
            row = dict(condition=c, policy=policy, decisions=n)
            for rule in ['smallest_id', 'cheapest']:
                row[f'agree_{rule}'] = sum(d['count'] for d in subset if d['chosen'] == d[rule])
                row[f'agree_{rule}_rate'] = row[f'agree_{rule}'] / n
                rates = [sum(d['count'] for d in g if d['chosen'] == d[rule]) / sum(d['count'] for d in g) for g in per_seed.values()]
                row[f'agree_{rule}_seed_min'] = min(rates)
                row[f'agree_{rule}_seed_max'] = max(rates)
            row['rules_pick_same'] = sum(d['count'] for d in subset if d['smallest_id'] == d['cheapest'])
            for cls in ['both_visited', 'one_visited', 'none_visited']:
                group = [d for d in subset if d['visit_class'] == cls]
                row[cls] = sum(d['count'] for d in group)
                row[f'{cls}_agree_smallest_id'] = sum(d['count'] for d in group if d['chosen'] == d['smallest_id'])
            agree.append(row)
    write_csv(out / 'decision_agreement.csv', agree)
    by_state = Counter()
    for d in decisions:
        by_state[d['condition'], d['policy'], d['cache_lru_to_mru'], d['request'], d['chosen'], d['smallest_id'], d['cheapest'], d['visit_class']] += d['count']
    write_csv(out / 'decision_states.csv', [dict(condition=k[0], policy=k[1], cache_lru_to_mru=k[2], request=k[3], chosen=k[4],
                                                 smallest_id_rule=k[5], cheapest_rule=k[6], visit_class=k[7], count=n)
                                            for k, n in sorted(by_state.items())])
    print(json.dumps(dict(summary_rows=len(summary), paired_rows=len(paired), decision_count=sum(d['count'] for d in decisions)), indent=2))


def validate(out):
    out = Path(out)
    rows = read_csv(out / 'metrics.csv')
    meta = json.loads((out / 'metadata.json').read_text(encoding='utf-8'))
    for name, src in source_dirs(out).items():
        assert meta['sources'][name]['metrics_sha256'] in file_hashes(src / 'metrics.csv'), name
        source_meta = json.loads((src / 'metadata.json').read_text(encoding='utf-8'))
        assert source_meta['source_sha256'] in file_hashes('cache_rl.py'), 'cache_rl.py changed'
    below_oracle = sum(float(r['total_cost']) < float(r['optimal_cost']) * 500 - 1e-9 for r in rows)
    sum_mismatch = 0
    for r in rows:
        c = r['condition'].split('_', 1)[1]
        costs = {'equal': (100, 100, 100), 'weighted': (50, 150, 300), 'reversed': (300, 150, 50)}[c]
        sum_mismatch += int(r['total_cost']) != sum(int(r['misses_' + x]) * costs[i] for i, x in enumerate(NAMES)) or \
            int(r['total_cost']) != sum(int(r['cost_' + x]) for x in NAMES)
    lru = read_csv(out / 'costonly_vs_lru_equal.csv')
    lru_mismatch = sum(int(r['requests']) - int(r['identical_requests']) for r in lru)
    freq = read_csv(out / 'trainfreq_vs_plan3_d2.csv')
    freq_identical = Counter()
    for r in freq:
        freq_identical[r['condition']] += int(r['requests']) == int(r['identical_requests'])
    # gamma=0 tables: every visited full-miss action keeps exactly -cost/100.
    gamma0_bad = 0
    gamma0_full_miss_entries = 0
    for path in sorted((out / 'q_tables_gamma0').glob('*.json')):
        costs = {'equal': (100, 100, 100), 'weighted': (50, 150, 300), 'reversed': (300, 150, 50)}[path.name.split('_')[1]]
        table = json.loads(path.read_text(encoding='utf-8'))
        for e in table['entries']:
            request, cache, _ = e['state']
            if e['action'] != AUTO:
                gamma0_full_miss_entries += 1
                gamma0_bad += e['value'] != -costs[request] / 100
    counts = Counter((r['experiment'], r['policy']) for r in rows)
    result = dict(status='PASS', new_metric_rows=len(rows), rows_per_policy={f'{a}/{b}': n for (a, b), n in sorted(counts.items())},
                  online_below_oracle_rows=below_oracle, miss_cost_sum_mismatches=sum_mismatch,
                  costonly_vs_lru_equal_episodes=len(lru), costonly_vs_lru_equal_requests=sum(int(r['requests']) for r in lru),
                  costonly_vs_lru_mismatched_requests=lru_mismatch,
                  trainfreq_vs_plan3_d2_identical_episodes={c: f'{n}/{sum(r["condition"] == c for r in freq)}' for c, n in sorted(freq_identical.items())},
                  gamma0_full_miss_entries=gamma0_full_miss_entries, gamma0_entries_not_equal_minus_cost=gamma0_bad,
                  replay_checks='Q_gamma0 re-train, saved selected Q, 2-request depth-1 planner == stored Predictor: asserted per episode during run',
                  stored_sources_unchanged=True)
    ok = below_oracle == 0 and sum_mismatch == 0 and lru_mismatch == 0 and gamma0_bad == 0
    result['status'] = 'PASS' if ok else 'FAIL'
    (out / 'validation.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    assert ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['run', 'summarize', 'validate'])
    parser.add_argument('--out', required=True)
    parser.add_argument('--main', default=DEFAULT_SOURCES['main'], help='result folder of the main run (for `run`)')
    parser.add_argument('--sensitivity', default=DEFAULT_SOURCES['sensitivity'], help='result folder of the sensitivity run (for `run`)')
    args = parser.parse_args()
    if args.command == 'run':
        experiment(args.out, {'main': args.main, 'sensitivity': args.sensitivity})
    else:
        {'summarize': summarize, 'validate': validate}[args.command](args.out)


if __name__ == '__main__':
    main()
