"""Q-learning, SARSA and Expected SARSA on the same states, data, schedules and seeds.

  python rl_variants.py run --out results/rl_variants

Only the bootstrap target differs:
  q         r + gamma * max_a' Q(s', a')
  sarsa     r + gamma * Q(s', a')            a' = the epsilon-greedy action actually taken next
  expected  r + gamma * E_pi[Q(s', a')]      pi = the current epsilon-greedy policy
The `q` rule draws random numbers in the same order as cache_rl.QLearning.train, so its test
costs must equal the stored Q_gamma* rows of the main, sensitivity and phase-shift runs.
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import statistics
import time
from pathlib import Path

import cache_rl
import phase_shift
from cache_rl import QLearning, legal, mean_ci, read_csv, run, state, transition, write_csv
from followup import source_sha256

RULES = ('q', 'sarsa', 'expected')
GAMMAS = (0., .9, .99)
COSTS = {'equal': (100, 100, 100), 'weighted': (50, 150, 300), 'reversed': (300, 150, 50)}
SOURCES = {'original': dict(seeds=range(10, 20), exploration=400_000_000,
                            stored={'equal': 'results/main', 'weighted': 'results/main', 'reversed': 'results/sensitivity'}),
           'phase': dict(seeds=range(20, 30), exploration=phase_shift.EXPLORATION,
                         stored=dict.fromkeys(COSTS, 'results/phase_shift'))}
SIZES = dict(train=160, validation=12, test=30)


def train(model, rule, sequences, costs, seed, checkpoints=(), validation=()):
    """cache_rl.QLearning.train with a selectable bootstrap target."""
    rng = random.Random(seed)
    curve = []
    for episode, sequence in enumerate(sequences, 1):
        cache, history = (), []
        epsilon = max(.05, .4 * (1 - (episode - 1) / len(sequences)))

        def select(cache, request):
            actions = legal(cache, request)
            return rng.choice(actions) if rng.random() < epsilon else model.choose(cache, request, history, costs)

        action = select(cache, sequence[0])
        for i, request in enumerate(sequence):
            s = state(cache, request, history, model.with_history)
            after, delay = transition(cache, request, action, costs)
            history.append(request)
            future, next_action = 0., None
            if i + 1 < len(sequence):
                nxt = sequence[i + 1]
                values = model.values(state(after, nxt, history, model.with_history), legal(after, nxt))
                if rule == 'expected':
                    future = epsilon * statistics.fmean(values) + (1 - epsilon) * max(values)
                elif rule == 'q':
                    future = max(values)
                next_action = select(after, nxt)
                if rule == 'sarsa':
                    future = values[legal(after, nxt).index(next_action)]
            key = (s, action)
            model.visits[key] += 1
            alpha = max(.05, model.visits[key] ** -.6)
            old = model.q.get(key, 0.)
            model.q[key] = old + alpha * (-delay / 100 + model.gamma * future - old)
            cache, action = after, next_action
        if episode in checkpoints:
            curve.append((episode, statistics.mean(run(model, seq, costs)[0]['mean_cost'] for seq in validation)))
    return curve


def data(generator, seed):
    if generator == 'phase':
        return phase_shift.splits(seed)
    return {split: cache_rl.dataset(split, seed, n, 500) for split, n in SIZES.items()}


def experiment(out):
    out = Path(out)
    if (out / 'seed_means.csv').exists():
        raise SystemExit('Refusing to overwrite existing experiment; choose a new --out directory')
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    checkpoints = list(range(10, SIZES['train'] + 1, 10))
    rows, curves, selections, checked = [], [], [], 0
    for generator, source in SOURCES.items():
        stored = {}
        for folder in set(source['stored'].values()):
            for r in read_csv(Path(folder) / 'metrics.csv'):
                if r['policy'].startswith('Q_gamma'):
                    stored[int(r['seed']), r['condition'], int(r['episode']), r['policy']] = int(r['total_cost'])
        for seed in source['seeds']:
            splits = data(generator, seed)
            for cost_name, costs in COSTS.items():
                condition = f'ordered_{cost_name}'
                train_set, validation, test = [[p[0] for p in splits[s]] for s in ('train', 'validation', 'test')]
                for rule in RULES:
                    candidates = {}
                    for gamma in GAMMAS:
                        model = QLearning(gamma, True)
                        curve = train(model, rule, train_set, costs, source['exploration'] + seed, checkpoints, validation)
                        candidates[gamma] = (curve[-1][1], model)
                        curves += [dict(generator=generator, condition=condition, seed=seed, rule=rule, gamma=gamma,
                                        episode=e, validation_cost=v) for e, v in curve]
                        totals = [run(model, seq, costs)[0]['total_cost'] for seq in test]
                        if rule == 'q':
                            for episode, total in enumerate(totals):
                                assert total == stored[seed, condition, episode, f'Q_gamma{gamma:g}'], (generator, seed, condition, gamma)
                                checked += 1
                        rows.append(dict(generator=generator, condition=condition, seed=seed, rule=rule, gamma=f'{gamma:g}',
                                         mean_cost=statistics.mean(totals) / 500))
                    best = min(candidates, key=lambda g: (candidates[g][0], g))
                    selections += [dict(generator=generator, condition=condition, seed=seed, rule=rule, gamma=g,
                                        validation_cost=s, selected=g == best) for g, (s, _) in candidates.items()]
                    rows.append(dict(generator=generator, condition=condition, seed=seed, rule=rule, gamma='selected',
                                     mean_cost=next(r['mean_cost'] for r in rows[::-1] if r['rule'] == rule and r['gamma'] == f'{best:g}')))
                print(f'{generator} seed={seed} {condition} done', flush=True)
    write_csv(out / 'seed_means.csv', rows)
    write_csv(out / 'learning_curves.csv', curves)
    write_csv(out / 'selection.csv', selections)
    meta = dict(created='2026-12-08', note='Post-hoc comparison of bootstrap targets; same data, seeds and schedules as the stored runs.',
                rules=RULES, gammas=GAMMAS, q_rule_episodes_equal_to_stored=checked, elapsed_seconds=time.perf_counter() - start,
                python=platform.python_version(), platform=platform.platform(),
                source_sha256={f: source_sha256(f) for f in ('cache_rl.py', 'phase_shift.py', 'rl_variants.py')})
    (out / 'metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    summarize(out)


def summarize(out):
    out = Path(out)
    values = {(r['generator'], r['condition'], r['rule'], r['gamma'], int(r['seed'])): float(r['mean_cost'])
              for r in read_csv(out / 'seed_means.csv')}
    summary, paired = [], []
    for generator, source in SOURCES.items():
        for cost in COSTS:
            c = f'ordered_{cost}'
            for rule in RULES:
                for gamma in ('selected', '0', '0.9', '0.99'):
                    avg, lo, hi = mean_ci([values[generator, c, rule, gamma, s] for s in source['seeds']])
                    summary.append(dict(generator=generator, condition=c, rule=rule, gamma=gamma, n=len(source['seeds']),
                                        mean_cost=avg, ci_low=lo, ci_high=hi))
            for rule in ('sarsa', 'expected'):
                for gamma in ('selected', '0.9', '0.99'):
                    avg, lo, hi = mean_ci([values[generator, c, rule, gamma, s] - values[generator, c, 'q', gamma, s] for s in source['seeds']])
                    paired.append(dict(generator=generator, condition=c, contrast=f'{rule} - q', gamma=gamma, n=len(source['seeds']),
                                       difference=avg, ci_low=lo, ci_high=hi,
                                       conclusion='unclear' if lo <= 0 <= hi else ('first_lower' if hi < 0 else 'first_higher')))
    write_csv(out / 'summary.csv', summary)
    write_csv(out / 'paired_comparisons.csv', paired)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['run', 'summarize'])
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    {'run': experiment, 'summarize': summarize}[args.command](args.out)
