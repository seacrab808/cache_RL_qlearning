"""Export the data used by demo/index.html into demo/data.js.

  python build_demo.py

Seed 10 workloads (train/validation/test episode 0), the saved Q tables of that seed,
the stored episode costs used to check the in-browser replay, and the 10-seed summary
with paired differences Q - baseline.
"""
import json
from pathlib import Path

from cache_rl import read_csv

ROOT = Path(__file__).parent
SEED = 10
CONDITIONS = ['ordered_equal', 'ordered_weighted', 'ordered_reversed', 'shuffled_equal', 'shuffled_weighted', 'shuffled_reversed']
COSTS = {'equal': [100, 100, 100], 'weighted': [50, 150, 300], 'reversed': [300, 150, 50]}
POLICIES = ['LRU', 'Frequency', 'TrainFreq', 'Predictor', 'CostOnly', 'Q', 'Q_gamma0', 'Oracle']


def table(path):
    t = json.loads(path.read_text(encoding='utf-8'))
    return dict(gamma=t['gamma'], entries=[[e['state'][0], e['state'][1], e['state'][2], e['action'], e['value']] for e in t['entries']])


def main():
    workloads = {'train': {}, 'validation': {}, 'test': {}}
    for r in read_csv(ROOT / 'results/main/workloads.csv'):
        if int(r['seed']) == SEED:
            workloads[r['split']][int(r['episode'])] = {'ordered': r['ordered'], 'shuffled': r['shuffled']}
    data = dict(seed=SEED, costs=COSTS, conditions=CONDITIONS,
                workloads={order: {split: [workloads[split][i][order] for i in sorted(workloads[split])] for split in ['train', 'validation']}
                           | {'test0': workloads['test'][0][order]} for order in ['ordered', 'shuffled']},
                q={}, q0={}, expected={}, summary={}, diff={})
    stored = {}
    for d in ['main', 'sensitivity']:
        for r in read_csv(ROOT / f'results/{d}/metrics.csv'):
            if int(r['seed']) == SEED and r['episode'] == '0':
                stored[r['condition'], r['policy']] = int(r['total_cost'])
    for r in read_csv(ROOT / 'results/followup/metrics.csv'):
        if int(r['seed']) == SEED and r['episode'] == '0':
            stored[r['condition'], r['policy']] = int(r['total_cost'])
    summary = {(r['condition'], r['policy']): r for r in read_csv(ROOT / 'results/followup/summary.csv')}
    paired = {(r['condition'], r['contrast']): r for r in read_csv(ROOT / 'results/followup/paired_comparisons.csv') if r['metric'] == 'mean_cost'}
    for c in CONDITIONS:
        folder = 'sensitivity' if c.endswith('reversed') else 'main'
        data['q'][c] = table(ROOT / f'results/{folder}/q_tables/{c}_Q_seed{SEED}.json')
        data['q0'][c] = table(ROOT / f'results/followup/q_tables_gamma0/{c}_Q_gamma0_seed{SEED}.json')
        data['expected'][c] = {p: stored[c, p] for p in ['LRU', 'Predictor', 'CostOnly', 'TrainFreq', 'Q', 'Q_gamma0', 'Oracle']}
        data['diff'][c] = {p: [round(float(paired[c, f'Q - {p}'][k]), 3) for k in ['difference', 'ci_low', 'ci_high']]
                           for p in ['LRU', 'TrainFreq', 'CostOnly', 'Predictor']}
        data['summary'][c] = {p: [round(float(summary[c, p][k]), 3) for k in ['mean_cost', 'mean_cost_ci_low', 'mean_cost_ci_high']] for p in POLICIES}
    out = ROOT / 'demo' / 'data.js'
    out.parent.mkdir(exist_ok=True)
    out.write_text('window.DEMO_DATA = ' + json.dumps(data, ensure_ascii=False, separators=(',', ':')) + ';\n', encoding='utf-8')
    print('Wrote', out, f'({out.stat().st_size / 1e3:.0f} KB)')


if __name__ == '__main__':
    main()
