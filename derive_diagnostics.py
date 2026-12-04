"""Derived diagnostics from saved results (no training or evaluation).

  python derive_diagnostics.py

results/main/training_predictability.csv  conditional entropy of the training workloads
results/gamma_predictor_comparisons.csv    fixed-gamma Q minus Predictor, per condition
results/case_windows.csv                   cost of the first differing LRU/Q eviction plus the next 3 requests
"""
import math
from collections import Counter, defaultdict
from pathlib import Path

from cache_rl import read_csv, write_csv, mean_ci

ROOT = Path(__file__).parent
CONDITIONS = ['ordered_equal', 'shuffled_equal', 'ordered_weighted', 'shuffled_weighted', 'ordered_reversed', 'shuffled_reversed']


def main():
    main_dir, sens_dir = ROOT / 'results/main', ROOT / 'results/sensitivity'

    entropy = []
    for row in read_csv(main_dir / 'workloads.csv'):
        if row['split'] != 'train':
            continue
        for order in ['ordered', 'shuffled']:
            seq, counts = row[order], defaultdict(Counter)
            for i in range(2, len(seq)):
                counts[seq[i-2:i]][seq[i]] += 1
            total = sum(sum(v.values()) for v in counts.values())
            h = sum(-n / total * sum((v / n) * math.log2(v / n) for v in count.values())
                    for count in counts.values() if (n := sum(count.values())))
            entropy.append(dict(seed=row['seed'], episode=row['episode'], order=order, conditional_entropy_bits=h))
    write_csv(main_dir / 'training_predictability.csv', entropy)

    seed_data = read_csv(main_dir / 'seed_means.csv') + read_csv(sens_dir / 'seed_means.csv')
    gamma_rows = []
    for c in CONDITIONS:
        by_seed = defaultdict(dict)
        for r in seed_data:
            if r['condition'] == c:
                by_seed[r['seed']][r['policy']] = float(r['mean_cost'])
        for g in ['0', '0.9', '0.99']:
            avg, lo, hi = mean_ci([v[f'Q_gamma{g}'] - v['Predictor'] for v in by_seed.values()])
            gamma_rows.append(dict(condition=c, gamma=g, contrast='fixed gamma Q - Predictor', difference=avg, ci_low=lo, ci_high=hi))
    write_csv(ROOT / 'results/gamma_predictor_comparisons.csv', gamma_rows)

    case_rows = []
    for directory in [main_dir, sens_dir]:
        for r in read_csv(directory / 'cases.csv'):
            window = ''
            if r['step'] != '':
                log = read_csv(directory / 'examples' / f"{r['condition']}_{r['policy']}.csv")
                i = int(r['step'])
                window = sum(int(x['delay']) for x in log[i:i + 4])
            r['window_cost'] = window
            case_rows.append(r)
    write_csv(ROOT / 'results/case_windows.csv', case_rows)
    print('Wrote training_predictability.csv, gamma_predictor_comparisons.csv, case_windows.csv')


if __name__ == '__main__':
    main()
