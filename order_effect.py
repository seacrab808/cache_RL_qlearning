"""Exploratory paired differences of differences on the saved experiments."""
from pathlib import Path
from cache_rl import mean_ci, read_csv, write_csv


def main():
    root = Path(__file__).resolve().parent / 'results'
    values = {}
    for source in ('main', 'sensitivity', 'followup'):
        for row in read_csv(root / source / 'seed_means.csv'):
            key = row['condition'], row['policy'], int(row['seed'])
            value = float(row['mean_cost'])
            if key in values and abs(values[key] - value) > 1e-9:
                raise ValueError(f'Conflicting costs for {key}')
            values[key] = value

    rows = []
    for cost in ('equal', 'weighted', 'reversed'):
        for baseline in ('LRU', 'Predictor', 'TrainFreq', 'Q_no_history'):
            differences = []
            for seed in range(10, 20):
                def saving(order):
                    condition = f'{order}_{cost}'
                    return values[condition, baseline, seed] - values[condition, 'Q', seed]

                differences.append(saving('ordered') - saving('shuffled'))
            mean, low, high = mean_ci(differences)
            rows.append(dict(cost=cost, baseline=baseline, n=len(differences),
                             ordered_minus_shuffled_saving=mean, ci_low=low, ci_high=high))
    write_csv(root / 'order_effect.csv', rows)


if __name__ == '__main__':
    main()
