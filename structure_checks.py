"""Post-hoc checks on the phase-shift result, added after the main runs (not in PROTOCOL.md beforehand).

  python structure_checks.py run --out results/structure_checks

Part 1  phase-shift test episodes (seeds 20-29), saved Q tables:
  PhaseRule       rule given the AB -> BC -> CA cycle: on a full miss, evict the model outside the next pair.
  CachePredictor  Q's state and training workloads, no value learning: next-request counts per state,
                  collected under uniformly random eviction, then evict the resident with the smallest
                  count x cost. Falls back to the state without history, then to Predictor.
  boundary accuracy: after the first request of the incoming model, is the cache exactly the new pair?
Part 2  equal costs, new seeds 30-39: phase length 4 or 20, and a random next pair instead of the cycle.
Part 3  Q-learning validation curves (gamma 0.9) from results/rl_variants, and baseline validation costs.
Part 4  Holm correction over the 18 phase-shift contrasts Q - {6 non-RL baselines} x 3 costs.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import random
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from cache_rl import AUTO, LRU, Frequency, Predictor, QLearning, legal, mean_ci, optimum, read_csv, run, state, transition, write_csv
from followup import CostOnly, Planner, TrainFreq, load_q
import phase_shift as ps

NEXT_OUTSIDE = {2: 0, 0: 1, 1: 2}
GEN_SEEDS = range(30, 40)
GEN_OFFSET = {'train': 900_000_000, 'validation': 910_000_000, 'test': 920_000_000}
GEN_EXPLORATION = 930_000_000


class PhaseRule:
    def choose(self, cache, request, history, costs):
        actions = legal(cache, request)
        if actions == (AUTO,):
            return AUTO
        victim = NEXT_OUTSIDE[request]
        return victim if victim in cache else cache[0]


class CachePredictor:
    def __init__(self, sequences, seed):
        rng = random.Random(seed)
        self.full = defaultdict(Counter)
        self.short = defaultdict(Counter)
        for sequence in sequences:
            cache, history = (), []
            for i, request in enumerate(sequence):
                if i + 1 < len(sequence):
                    nxt = sequence[i + 1]
                    self.full[state(cache, request, history, True)][nxt] += 1
                    self.short[state(cache, request, history, False)][nxt] += 1
                actions = legal(cache, request)
                cache, _ = transition(cache, request, rng.choice(actions), [0, 0, 0])
                history.append(request)
        self.fallback = Predictor(sequences)

    def choose(self, cache, request, history, costs):
        actions = legal(cache, request)
        if actions == (AUTO,):
            return AUTO
        for table, s in ((self.full, state(cache, request, history, True)), (self.short, state(cache, request, history, False))):
            if s in table:
                counts = table[s]
                return min(actions, key=lambda a: (counts[a] * costs[a], a))
        return self.fallback.choose(cache, request, history, costs)


def boundary_hits(policy, sequence, phase, costs):
    """Per boundary: True if right after the incoming model's first request the cache equals the new pair."""
    _, log = run(policy, sequence, costs, True)
    results = []
    for start in range(phase, len(sequence), phase):
        old, new = set(sequence[start - phase:start]), set(sequence[start:start + phase])
        incoming = (new - old).pop()
        t = next(i for i in range(start, min(start + phase, len(sequence))) if sequence[i] == incoming)
        results.append(set(log[t]['cache_after']) == {'ABC'[m] for m in new})
    return results


def random_order_workload(seed, length=500, phase=10):
    rng = random.Random(seed)
    k = rng.randrange(3)
    sequence = []
    while len(sequence) < length:
        block = list(ps.PAIRS[k]) * (phase // 2)
        rng.shuffle(block)
        sequence.extend(block)
        k = rng.choice([j for j in range(3) if j != k])
    return sequence[:length]


def gen_data(variant, seed, split, count):
    out = []
    for i in range(count):
        s = GEN_OFFSET[split] + seed * 100_000 + i
        if variant == 'random_order':
            out.append(random_order_workload(s))
        else:
            out.append(ps.phase_workload(s, 500, {'len4': 4, 'len20': 20}[variant])[0])
    return out


def pvalue(diffs):
    from scipy import stats
    n = len(diffs)
    sd = statistics.stdev(diffs)
    if sd == 0:
        return 0.0 if statistics.mean(diffs) != 0 else 1.0
    t = statistics.mean(diffs) / (sd / math.sqrt(n))
    return float(2 * stats.t.sf(abs(t), n - 1))


def holm(rows):
    order = sorted(range(len(rows)), key=lambda i: rows[i]['p'])
    m, running = len(rows), 0.
    for rank, i in enumerate(order):
        running = max(running, min(1., (m - rank) * rows[i]['p']))
        rows[i]['p_holm'] = running
        rows[i]['holm_significant'] = running < .05
    return rows


def main_run(out):
    out = Path(out)
    if (out / 'part1_summary.csv').exists():
        raise SystemExit('Refusing to overwrite; choose a new --out directory')
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    src = Path('results/phase_shift')
    cfg = ps.CONFIG

    p1, bnd = [], Counter()
    for seed in range(cfg['seed_start'], cfg['seed_start'] + cfg['seeds']):
        data = ps.splits(seed)
        for cost_name, costs in cfg['costs'].items():
            for oi, order in enumerate(['ordered', 'shuffled']):
                cond = f'{order}_{cost_name}'
                train = [p[oi] for p in data['train']]
                test = [p[oi] for p in data['test']]
                pols = {'PhaseRule': PhaseRule(), 'CachePredictor': CachePredictor(train, 950_000_000 + seed),
                        'Q': load_q(src / 'q_tables' / f'{cond}_Q_seed{seed}.json')}
                if order == 'ordered' and cost_name == 'equal':
                    pols.update({'LRU': LRU(), 'Predictor': Predictor(train), 'Plan3_d2': Planner(train, 2)})
                for ep, seq in enumerate(test):
                    for name, pol in pols.items():
                        if name in ('PhaseRule', 'CachePredictor', 'Q'):
                            p1.append(dict(seed=seed, condition=cond, episode=ep, policy=name, mean_cost=run(pol, seq, costs)[0]['mean_cost']))
                        if order == 'ordered' and cost_name == 'equal':
                            hits = boundary_hits(pol, seq, cfg['phase'], costs)
                            bnd[name, 'n'] += len(hits)
                            bnd[name, 'ok'] += sum(hits)
    stored = defaultdict(list)
    for r in read_csv(src / 'metrics.csv'):
        if r['policy'] == 'Q':
            stored[int(r['seed']), r['condition']].append(float(r['mean_cost']))
    mine = defaultdict(list)
    for r in p1:
        if r['policy'] == 'Q':
            mine[r['seed'], r['condition']].append(r['mean_cost'])
    assert all(abs(statistics.mean(mine[k]) - statistics.mean(v)) < 1e-12 for k, v in stored.items()), 'Q replay mismatch'
    seedmeans = defaultdict(dict)
    for (s, c, p), vals in _group(p1).items():
        seedmeans[c, p][s] = statistics.mean(vals)
    stored_means = defaultdict(dict)
    for r in read_csv(src / 'seed_means.csv'):
        stored_means[r['condition'], r['policy']][int(r['seed'])] = float(r['mean_cost'])
    summary1, paired1 = [], []
    for (c, p), d in sorted(seedmeans.items()):
        avg, lo, hi = mean_ci([d[s] for s in sorted(d)])
        summary1.append(dict(condition=c, policy=p, n=len(d), mean_cost=avg, ci_low=lo, ci_high=hi))
    for c in sorted({c for c, _ in seedmeans}):
        for p in ('PhaseRule', 'CachePredictor'):
            diffs = [seedmeans[c, 'Q'][s] - seedmeans[c, p][s] for s in sorted(seedmeans[c, 'Q'])]
            avg, lo, hi = mean_ci(diffs)
            paired1.append(dict(condition=c, contrast=f'Q - {p}', difference=avg, ci_low=lo, ci_high=hi,
                                conclusion='unclear' if lo <= 0 <= hi else ('Q_lower' if hi < 0 else 'Q_higher')))
    write_csv(out / 'part1_summary.csv', summary1)
    write_csv(out / 'part1_paired.csv', paired1)
    write_csv(out / 'boundary_accuracy.csv', [dict(policy=p, boundaries=bnd[p, 'n'], new_pair_held=bnd[p, 'ok'], rate=bnd[p, 'ok'] / bnd[p, 'n'])
                                              for p in ('LRU', 'Predictor', 'Plan3_d2', 'CachePredictor', 'PhaseRule', 'Q')])

    costs = [100, 100, 100]
    p2, sel = [], []
    for variant in ('len4', 'len20', 'random_order'):
        for seed in GEN_SEEDS:
            train, val, test = (gen_data(variant, seed, s, n) for s, n in (('train', 160), ('validation', 12), ('test', 30)))
            pols = {'LRU': LRU(), 'TrainFreq': TrainFreq(train), 'Predictor': Predictor(train), 'Plan3_d2': Planner(train, 2),
                    'CachePredictor': CachePredictor(train, 960_000_000 + seed), 'PhaseRule': PhaseRule()}
            cands = {}
            for g in (0., .9, .99):
                m = QLearning(g, True)
                cands[g] = (m.train(train, costs, GEN_EXPLORATION + seed, [len(train)], val)[-1][1], m)
            best = min(cands, key=lambda g: (cands[g][0], g))
            sel += [dict(variant=variant, seed=seed, gamma=g, validation_cost=v, selected=g == best) for g, (v, _) in cands.items()]
            pols['Q'] = cands[best][1]
            for ep, seq in enumerate(test):
                opt = optimum(seq, costs)
                for name, pol in pols.items():
                    p2.append(dict(variant=variant, seed=seed, episode=ep, policy=name, mean_cost=run(pol, seq, costs)[0]['mean_cost']))
                p2.append(dict(variant=variant, seed=seed, episode=ep, policy='Oracle', mean_cost=opt / 500))
            print(f'{variant} seed {seed} done ({time.perf_counter() - t0:.0f}s)', flush=True)
    sm = defaultdict(dict)
    g = defaultdict(list)
    for r in p2:
        g[r['variant'], r['policy'], r['seed']].append(r['mean_cost'])
    for (v, p, s), vals in g.items():
        sm[v, p][s] = statistics.mean(vals)
    summary2, paired2 = [], []
    for (v, p), d in sorted(sm.items()):
        avg, lo, hi = mean_ci([d[s] for s in sorted(d)])
        summary2.append(dict(variant=v, policy=p, n=len(d), mean_cost=avg, ci_low=lo, ci_high=hi))
    for v in ('len4', 'len20', 'random_order'):
        for p in ('LRU', 'TrainFreq', 'Predictor', 'Plan3_d2', 'CachePredictor', 'PhaseRule'):
            avg, lo, hi = mean_ci([sm[v, 'Q'][s] - sm[v, p][s] for s in GEN_SEEDS])
            paired2.append(dict(variant=v, contrast=f'Q - {p}', difference=avg, ci_low=lo, ci_high=hi,
                                conclusion='unclear' if lo <= 0 <= hi else ('Q_lower' if hi < 0 else 'Q_higher')))
    write_csv(out / 'part2_summary.csv', summary2)
    write_csv(out / 'part2_paired.csv', paired2)
    write_csv(out / 'part2_selection.csv', sel)

    ref = []
    for seed in range(cfg['seed_start'], cfg['seed_start'] + cfg['seeds']):
        data = ps.splits(seed)
        train = [p[0] for p in data['train']]
        val = [p[0] for p in data['validation']]
        for name, pol in {'LRU': LRU(), 'Plan3_d2': Planner(train, 2)}.items():
            ref.append(dict(seed=seed, policy=name, validation_cost=statistics.mean(run(pol, s, costs)[0]['mean_cost'] for s in val)))
        ref.append(dict(seed=seed, policy='Oracle', validation_cost=statistics.mean(optimum(s, costs) / 500 for s in val)))
    write_csv(out / 'part3_validation_reference.csv', ref)
    curves = defaultdict(list)
    for r in read_csv(Path('results/rl_variants/learning_curves.csv')):
        if r['rule'] == 'q' and float(r['gamma']) == .9:
            curves[r['generator'], r['condition'], int(r['episode'])].append(float(r['validation_cost']))
    rows = []
    for (gen, c, ep), vals in sorted(curves.items()):
        avg, lo, hi = mean_ci(vals)
        rows.append(dict(generator=gen, condition=c, episode=ep, gamma=.9, mean_validation_cost=avg, ci_low=lo, ci_high=hi, n=len(vals)))
    write_csv(out / 'part3_learning_curves_q_gamma0.9.csv', rows)

    rows = []
    for cost_name in cfg['costs']:
        c = f'ordered_{cost_name}'
        for b in ('LRU', 'Frequency', 'CostOnly', 'TrainFreq', 'Predictor', 'Plan3_d2'):
            diffs = [stored_means[c, 'Q'][s] - stored_means[c, b][s] for s in sorted(stored_means[c, 'Q'])]
            avg, lo, hi = mean_ci(diffs)
            rows.append(dict(condition=c, contrast=f'Q - {b}', difference=avg, ci_low=lo, ci_high=hi, p=pvalue(diffs)))
    write_csv(out / 'part4_holm.csv', holm(rows))

    meta = dict(created='2026-12-08', note='Post-hoc checks added after reviewing results; not part of PROTOCOL.md pre-registration.',
                elapsed_seconds=time.perf_counter() - t0, python=platform.python_version(), platform=platform.platform())
    (out / 'metadata.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')


def _group(rows):
    g = defaultdict(list)
    for r in rows:
        g[r['seed'], r['condition'], r['policy']].append(r['mean_cost'])
    return g


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['run'])
    ap.add_argument('--out', default='results/structure_checks')
    a = ap.parse_args()
    main_run(a.out)
