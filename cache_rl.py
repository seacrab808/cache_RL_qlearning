"""Synthetic model-cache experiment. Algorithms implemented locally; costs are synthetic.

Cache tuples are ordered least to most recently requested. Actions are -1 (automatic)
or the resident model ID to evict. No policy receives the generator's boundaries.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import platform
import random
import statistics
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

MODELS = (0, 1, 2)
NAMES = "ABC"
AUTO = -1


def paired_workload(seed, length=500):
    rng = random.Random(seed)
    sequence = []
    while len(sequence) < length:
        sequence.extend(rng.choice(((0, 1, 2), (0, 1), (1, 2))))
    sequence = sequence[:length]
    shuffled = sequence.copy()
    rng.shuffle(shuffled)
    assert Counter(sequence) == Counter(shuffled)
    return sequence, shuffled


def legal(cache, request):
    return (AUTO,) if request in cache or len(cache) < 2 else tuple(sorted(cache))


def transition(cache, request, action, costs):
    assert len(cache) <= 2 and len(cache) == len(set(cache))
    assert request in MODELS and action in legal(cache, request)
    hit = request in cache
    after = list(cache)
    if hit:
        after.remove(request)
    elif action != AUTO:
        after.remove(action)
    after.append(request)
    assert len(after) <= 2 and len(after) == len(set(after))
    assert request in after
    return tuple(after), 0 if hit else costs[request]


def state(cache, request, history, with_history=True):
    return (request, cache, tuple(history[-2:])) if with_history else (request, cache)


class LRU:
    def choose(self, cache, request, history, costs):
        return AUTO if legal(cache, request) == (AUTO,) else cache[0]


class Frequency:
    def __init__(self, window):
        self.window = window

    def choose(self, cache, request, history, costs):
        actions = legal(cache, request)
        counts = Counter((history + [request])[-self.window:])
        return AUTO if actions == (AUTO,) else min(actions, key=lambda a: (counts[a] * costs[a], a))


class Predictor:
    def __init__(self, sequences):
        self.counts = defaultdict(Counter)
        for sequence in sequences:
            for i, request in enumerate(sequence):
                for k in range(min(i, 2) + 1):
                    self.counts[tuple(sequence[i-k:i])][request] += 1

    def choose(self, cache, request, history, costs):
        actions = legal(cache, request)
        if actions == (AUTO,):
            return AUTO
        context = tuple((history + [request])[-2:])
        while context not in self.counts and context:
            context = context[1:]
        counts = self.counts[context]
        # The shared probability denominator cannot change the minimum.
        return min(actions, key=lambda a: (counts[a] * costs[a], a))


class QLearning:
    def __init__(self, gamma=.9, with_history=True):
        self.gamma = gamma
        self.with_history = with_history
        self.q = {}  # Reading an unseen evaluation state never inserts a value.
        self.visits = Counter()

    def values(self, s, actions):
        return [self.q.get((s, a), 0.) for a in actions]

    def choose(self, cache, request, history, costs):
        actions = legal(cache, request)
        s = state(cache, request, history, self.with_history)
        # Fixed A < B < C tie breaking, including unvisited states.
        return max(actions, key=lambda a: (self.q.get((s, a), 0.), -a))

    def train(self, sequences, costs, seed, checkpoints, validation):
        rng = random.Random(seed)
        curves = []
        for episode, sequence in enumerate(sequences, 1):
            cache, history = (), []
            epsilon = max(.05, .4 * (1 - (episode - 1) / len(sequences)))
            for i, request in enumerate(sequence):
                actions = legal(cache, request)
                s = state(cache, request, history, self.with_history)
                action = rng.choice(actions) if rng.random() < epsilon else self.choose(cache, request, history, costs)
                after, delay = transition(cache, request, action, costs)
                history.append(request)
                future = 0.
                if i + 1 < len(sequence):
                    nxt = sequence[i + 1]
                    ns = state(after, nxt, history, self.with_history)
                    future = max(self.values(ns, legal(after, nxt)))
                key = (s, action)
                self.visits[key] += 1
                alpha = max(.05, self.visits[key] ** -.6)
                old = self.q.get(key, 0.)
                self.q[key] = old + alpha * (-delay / 100 + self.gamma * future - old)
                cache = after
            if episode in checkpoints:
                curves.append((episode, statistics.mean(run(self, seq, costs)[0]['mean_cost'] for seq in validation)))
        return curves

    def fingerprint(self):
        return hashlib.sha256(repr(sorted(self.q.items())).encode()).hexdigest()


def run(policy, sequence, costs, detailed=False):
    cache, history, logs = (), [], []
    misses = [0, 0, 0]
    before_hash = policy.fingerprint() if isinstance(policy, QLearning) else None
    for i, request in enumerate(sequence):
        actions = legal(cache, request)
        action = policy.choose(cache, request, history, costs)
        after, delay = transition(cache, request, action, costs)
        misses[request] += request not in cache
        if detailed:
            logs.append(dict(step=i, request=NAMES[request], cache_before=''.join(NAMES[x] for x in cache),
                             legal_actions='|'.join('auto' if a == AUTO else NAMES[a] for a in actions),
                             action='auto' if action == AUTO else NAMES[action],
                             evicted='' if action == AUTO else NAMES[action],
                             cache_after=''.join(NAMES[x] for x in after), delay=delay))
        cache = after
        history.append(request)
    if before_hash is not None:
        assert policy.fingerprint() == before_hash, 'Evaluation changed Q values'
    total = sum(misses[x] * costs[x] for x in MODELS)
    if detailed:
        assert sum(row['delay'] for row in logs) == total
    metrics = dict(total_cost=total, mean_cost=total / len(sequence), hit_rate=1-sum(misses)/len(sequence))
    for x in MODELS:
        metrics[f'misses_{NAMES[x]}'] = misses[x]
        metrics[f'cost_{NAMES[x]}'] = misses[x] * costs[x]
    return metrics, logs


def optimum(sequence, costs):
    """Backward DP over (time, cache set), with exact weighted reload costs."""
    caches = [frozenset(c) for k in range(3) for c in itertools.combinations(MODELS, k)]
    value = {c: 0 for c in caches}
    for request in reversed(sequence):
        current = {}
        for cache in caches:
            if request in cache:
                current[cache] = value[cache]
            elif len(cache) < 2:
                current[cache] = costs[request] + value[cache | {request}]
            else:
                current[cache] = costs[request] + min(value[(cache - {a}) | {request}] for a in cache)
        value = current
    return value[frozenset()]


def brute_force(sequence, costs):
    """Independent recursive enumeration; deliberately no memoization or transition reuse."""
    def visit(i, resident):
        if i == len(sequence):
            return 0
        request = sequence[i]
        if request in resident:
            return visit(i+1, resident)
        if len(resident) < 2:
            return costs[request] + visit(i+1, resident + [request])
        return costs[request] + min(visit(i+1, [x for x in resident if x != victim] + [request]) for victim in resident)
    return visit(0, [])


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if rows:
        with path.open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def mean_ci(values):
    n = len(values)
    avg = statistics.mean(values)
    if n < 2:
        return avg, avg, avg
    # Two-sided 95% Student t quantiles; production n=10, pilot n=3.
    critical = {2: 12.7062047364, 3: 4.3026527297, 10: 2.2621571628}[n]
    half = critical * statistics.stdev(values) / math.sqrt(n)
    return avg, avg-half, avg+half


def dataset(split, seed, count, length):
    # Disjoint integer seed namespaces, with the pair always in the same split.
    offset = {'train': 100_000_000, 'validation': 200_000_000, 'test': 300_000_000}[split]
    return [paired_workload(offset + seed * 100_000 + i, length) for i in range(count)]


def experiment(config, output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'metrics.csv').exists():
        raise SystemExit('Refusing to overwrite existing experiment; choose a new --out directory')
    start = time.perf_counter()
    cpu_start = time.process_time()
    rows, selections, curves, timings, workload_rows = [], [], [], [], []
    checkpoints = sorted(set([max(1, config['train_episodes']//4), config['train_episodes']//2, config['train_episodes']]))
    first_seed = config.get('seed_start', 0)
    for seed in range(first_seed, first_seed + config['seeds']):
        datasets = {split: dataset(split, seed, count, config['length']) for split, count in
                    [('train', config['train_episodes']), ('validation', config['validation_episodes']), ('test', config['test_episodes'])]}
        for split, pairs in datasets.items():
            for episode, (ordered, shuffled) in enumerate(pairs):
                workload_rows.append(dict(seed=seed, split=split, episode=episode,
                                          ordered=''.join(NAMES[x] for x in ordered), shuffled=''.join(NAMES[x] for x in shuffled)))
        for cost_name, costs in config['costs'].items():
            for order_index, order_name in enumerate(['ordered', 'shuffled']):
                condition = f'{order_name}_{cost_name}'
                train, validation, test = [[p[order_index] for p in datasets[split]] for split in ['train','validation','test']]
                tick = time.perf_counter()
                cpu_tick = time.process_time()
                scores = {w: statistics.mean(run(Frequency(w), seq, costs)[0]['mean_cost'] for seq in validation) for w in [5,10,20]}
                window = min(scores, key=lambda w: (scores[w], w))
                policies = {'LRU': LRU(), 'Frequency': Frequency(window), 'Predictor': Predictor(train)}
                for label, history in [('Q', True), ('Q_no_history', False)]:
                    candidates = {}
                    for gamma in [0., .9, .99]:
                        model = QLearning(gamma, history)
                        curve = model.train(train, costs, 400_000_000 + seed, checkpoints, validation)
                        score = curve[-1][1]
                        candidates[gamma] = (score, model)
                        selections.append(dict(seed=seed, condition=condition, family=label, parameter='gamma', value=gamma, validation_cost=score, selected=False))
                        curves.extend(dict(seed=seed, condition=condition, policy=label, gamma=gamma, episode=e, validation_cost=v) for e,v in curve)
                    best = min(candidates, key=lambda g: (candidates[g][0], g))
                    policies[label] = candidates[best][1]
                    table_dir = out / 'q_tables'
                    table_dir.mkdir(exist_ok=True)
                    table = candidates[best][1]
                    (table_dir / f'{condition}_{label}_seed{seed}.json').write_text(json.dumps(
                        dict(gamma=best, with_history=history, tie_break='smallest model ID',
                             entries=[dict(state=s, action=a, value=v, visits=table.visits[s,a])
                                      for (s,a),v in sorted(table.q.items())]), indent=2), encoding='utf-8')
                    for g, (_, model) in candidates.items():
                        policies[f'{label}_gamma{g:g}'] = model
                    for row in selections:
                        if row['seed'] == seed and row['condition'] == condition and row['family'] == label:
                            row['selected'] = row['value'] == best
                for w, score in scores.items():
                    selections.append(dict(seed=seed, condition=condition, family='Frequency', parameter='window', value=w, validation_cost=score, selected=w==window))
                # Hyperparameters are now locked. Test values never feed selection or training.
                for episode, sequence in enumerate(test):
                    optimal = optimum(sequence, costs)
                    for name, policy in policies.items():
                        detail = seed == first_seed and episode == 0 and name in ('LRU','Q')
                        metrics, logs = run(policy, sequence, costs, detail)
                        assert metrics['total_cost'] >= optimal
                        rows.append(dict(seed=seed, condition=condition, episode=episode, policy=name,
                                         **metrics, optimal_cost=optimal/config['length'], gap=(metrics['total_cost']-optimal)/config['length']))
                        if detail:
                            write_csv(out / 'examples' / f'{condition}_{name}.csv', logs)
                    rows.append(dict(seed=seed, condition=condition, episode=episode, policy='Oracle',
                                     total_cost=optimal, mean_cost=optimal/config['length'],hit_rate='',
                                     misses_A='',cost_A='',misses_B='',cost_B='',misses_C='',cost_C='',
                                     optimal_cost=optimal/config['length'],gap=0.))
                timings.append(dict(seed=seed, condition=condition, seconds=time.perf_counter()-tick, cpu_seconds=time.process_time()-cpu_tick))
                print(f'seed={seed} {condition} completed ({timings[-1]["seconds"]:.2f}s)', flush=True)
    write_csv(out/'metrics.csv', rows)
    write_csv(out/'selection.csv', selections)
    write_csv(out/'learning_curves.csv', curves)
    write_csv(out/'timing.csv', timings)
    write_csv(out/'workloads.csv', workload_rows)
    metadata = dict(config=config, elapsed_seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu_start, python=platform.python_version(),
                    platform=platform.platform(), cpu=platform.processor(),
                    example_rule=f'Seed {first_seed}, test episode 0 in every condition, fixed before test; first differing full-cache miss action.',
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    summarize(out)


def summarize(out):
    out = Path(out)
    rows = read_csv(out/'metrics.csv')
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['condition'],row['policy'],row['seed'])].append(row)
    seeds = {}
    for key, group in grouped.items():
        seeds[key] = {metric: statistics.mean(float(x[metric]) for x in group if x[metric] != '')
                      for metric in ['mean_cost','gap','optimal_cost','hit_rate','cost_A','cost_B','cost_C'] if group[0][metric] != ''}
    seed_rows = [dict(condition=c,policy=p,seed=s,**v) for (c,p,s),v in seeds.items()]
    # Oracle lacks decomposition fields: normalize columns for CSV.
    columns = ['condition','policy','seed','mean_cost','gap','optimal_cost','hit_rate','cost_A','cost_B','cost_C']
    write_csv(out/'seed_means.csv', [{k:r.get(k,'') for k in columns} for r in seed_rows])
    summary, paired = [], []
    conditions = sorted({r['condition'] for r in rows})
    policies = sorted({r['policy'] for r in rows})
    seed_ids = sorted({r['seed'] for r in rows}, key=int)
    for condition in conditions:
        for policy in policies:
            vals = [seeds[condition,policy,s]['mean_cost'] for s in seed_ids]
            avg, lo, hi = mean_ci(vals)
            gap, glo, ghi = mean_ci([seeds[condition,policy,s]['gap'] for s in seed_ids])
            summary.append(dict(condition=condition,policy=policy,n=len(vals),mean_cost=avg,ci_low=lo,ci_high=hi,
                                gap=gap,gap_ci_low=glo,gap_ci_high=ghi,
                                hit_rate=statistics.mean(seeds[condition,policy,s].get('hit_rate',float('nan')) for s in seed_ids)))
        for baseline in ['LRU','Frequency','Predictor','Q_no_history','Q_gamma0','Q_gamma0.9','Q_gamma0.99']:
            vals = [seeds[condition,'Q',s]['mean_cost']-seeds[condition,baseline,s]['mean_cost'] for s in seed_ids]
            avg,lo,hi = mean_ci(vals)
            paired.append(dict(condition=condition,contrast=f'Q - {baseline}',n=len(vals),difference=avg,ci_low=lo,ci_high=hi,
                               conclusion='unclear' if lo <= 0 <= hi else ('Q_lower' if hi < 0 else 'Q_higher')))
        for g in ['0','0.9','0.99']:
            vals = [seeds[condition,f'Q_gamma{g}',s]['mean_cost']-seeds[condition,f'Q_no_history_gamma{g}',s]['mean_cost'] for s in seed_ids]
            avg,lo,hi=mean_ci(vals)
            paired.append(dict(condition=condition,contrast=f'fixed gamma {g}: Q - Q_no_history',n=len(vals),difference=avg,ci_low=lo,ci_high=hi,
                               conclusion='unclear' if lo <= 0 <= hi else ('Q_lower' if hi < 0 else 'Q_higher')))
    write_csv(out/'summary.csv',summary)
    write_csv(out/'paired_comparisons.csv',paired)
    interaction = []
    for cost in sorted({c.split('_',1)[1] for c in conditions}):
        vals=[]
        for s in seed_ids:
            def improvement(order):
                return seeds[f'{order}_{cost}','Q_no_history',s]['mean_cost']-seeds[f'{order}_{cost}','Q',s]['mean_cost']
            vals.append(improvement('ordered')-improvement('shuffled'))
        avg,lo,hi=mean_ci(vals)
        interaction.append(dict(cost=cost,contrast='history benefit ordered minus shuffled',difference=avg,ci_low=lo,ci_high=hi,n=len(vals)))
    write_csv(out/'history_interaction.csv',interaction)
    case_rows=[]
    for condition in conditions:
        lru=read_csv(out/'examples'/f'{condition}_LRU.csv')
        q=read_csv(out/'examples'/f'{condition}_Q.csv')
        differing=next((i for i,(a,b) in enumerate(zip(lru,q)) if a['evicted'] and b['evicted'] and a['action']!=b['action']),None)
        if differing is None:
            case_rows.append(dict(condition=condition,step='',context='No differing replacement',policy='',before='',evicted='',after='',delay='',same_start=''))
        else:
            i=differing
            for name,log in [('LRU',lru),('Q',q)]:
                r=log[i]
                case_rows.append(dict(condition=condition,step=i,context=''.join(x['request'] for x in log[max(0,i-3):i+4]),policy=name,
                                      before=r['cache_before'],evicted=r['evicted'],after=r['cache_after'],delay=r['delay'],
                                      same_start=lru[i]['cache_before']==q[i]['cache_before']))
    write_csv(out/'cases.csv',case_rows)
    lines=['# 실험 결과 (CSV에서 자동 생성)','', '단위: 합성 재로딩 비용/요청. CI는 독립 학습 시드의 평균에 대한 95% t 구간. 음의 Q−비교정책 차이는 Q의 비용이 낮음을 뜻한다.','',
           '|조건|정책|평균 [95% CI]|최적 대비 차이|','|---|---|---:|---:|']
    for r in summary:
        if r['policy'] in ['LRU','Frequency','Predictor','Q','Q_no_history','Oracle']:
            lines.append(f"|{r['condition']}|{r['policy']}|{r['mean_cost']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]|{r['gap']:.3f}|")
    lines += ['', '|조건|짝지은 비교|평균 차이 [95% CI]|판정|','|---|---|---:|---|']
    for r in paired:
        lines.append(f"|{r['condition']}|{r['contrast']}|{r['difference']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]|{'우열 불명확' if r['conclusion']=='unclear' else ('Q 비용 낮음' if r['conclusion']=='Q_lower' else 'Q 비용 높음')}|")
    lines += ['', '## 고정 예시 사례', '', '|조건|단계(0부터)|주변 요청(앞뒤 최대 3)|정책|처리 전|퇴출|처리 후|현재 비용|동일 시작 캐시|', '|---|---:|---|---|---|---|---|---:|---|']
    for r in case_rows:
        lines.append('|'+ '|'.join(str(r[k]) for k in ['condition','step','context','policy','before','evicted','after','delay','same_start'])+'|')
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest='command',required=True)
    exp=sub.add_parser('run'); exp.add_argument('--config',required=True); exp.add_argument('--out',required=True)
    su=sub.add_parser('summarize'); su.add_argument('--out',required=True)
    args=parser.parse_args()
    if args.command=='run':
        experiment(json.loads(Path(args.config).read_text(encoding='utf-8')),args.out)
    else:
        summarize(args.out)


if __name__=='__main__':
    main()
