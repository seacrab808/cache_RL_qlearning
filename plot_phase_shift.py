"""Figure for the phase-shifting workload, from results/phase_shift CSVs.

  python plot_phase_shift.py --out results/phase_shift
"""
import argparse
from pathlib import Path

from plot_followup import COLOR, LABEL, plt, save
from cache_rl import read_csv

COLOR = dict(COLOR, Q_no_history='#7fb2ea')
LABEL = dict(LABEL, Q_no_history='기록 제거 Q')
TITLE = {'equal': '동일 비용', 'weighted': 'A50/B150/C300', 'reversed': 'A300/B150/C50'}
POLICIES = ['LRU', 'Frequency', 'CostOnly', 'TrainFreq', 'Predictor', 'Plan3_d2', 'Q_no_history', 'Q', 'Oracle']


def plots(out):
    out = Path(out)
    summary = {(r['condition'], r['policy']): r for r in read_csv(out / 'summary.csv')}
    paired = {(r['condition'], r['contrast']): r for r in read_csv(out / 'paired_comparisons.csv')}
    for order, name, head in [('ordered', 'fig1_phase_ordered', '구간 전환 요청열 · 순서 유지'),
                              ('shuffled', 'fig2_phase_shuffled', '구간 전환 요청열 · 섞기')]:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
        for ax, cost in zip(axes, TITLE):
            c = f'{order}_{cost}'
            top = max(float(summary[c, p]['ci_high']) for p in POLICIES)
            for i, p in enumerate(POLICIES):
                r = summary[c, p]
                m, lo, hi = float(r['mean_cost']), float(r['ci_low']), float(r['ci_high'])
                ax.barh(i, m, color=COLOR[p], height=.62)
                ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], color='#2b2b29', capsize=3, lw=1)
                note = f'{m:.2f}'
                d = paired.get((c, f'Q - {p}'))
                if d:
                    note += f'  (Q−{float(d["difference"]):+.2f})'.replace('Q−', 'Q 차이 ')
                ax.text(hi + top * .02, i, note, va='center', fontsize=8.5, color='#2b2b29')
            ax.set_yticks(range(len(POLICIES)), [LABEL[p] for p in POLICIES])
            ax.invert_yaxis()
            ax.set_xlim(0, top * 1.55)
            ax.set_title(TITLE[cost], fontsize=11)
            ax.set_xlabel('요청당 합성 재로딩 비용 (95% t CI, 시드 10개)')
            ax.grid(axis='x', alpha=.25)
        fig.suptitle(f'{head}: 모델별 요청 비율이 같을 때의 정책별 비용 (괄호 = 선택 Q − 해당 정책)', fontsize=11)
        fig.tight_layout()
        save(fig, out, name)
    print('Wrote figures to', out / 'figures')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    plots(parser.parse_args().out)
