"""Figures for the additional experiments, from results/followup CSVs.

  python plot_followup.py --out results/followup
"""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent / '.deps'))
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).parent / '.mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cache_rl import read_csv

plt.rcParams.update({'font.family': ['Malgun Gothic', 'AppleGothic', 'NanumGothic', 'DejaVu Sans'],
                     'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#9a9a94', 'axes.labelcolor': '#2b2b29', 'xtick.color': '#55554f',
                     'ytick.color': '#55554f', 'font.size': 10})
COLOR = {'LRU': '#8c8c86', 'Frequency': '#eda100', 'Predictor': '#1baf7a', 'CostOnly': '#eb6834',
         'Q': '#2a78d6', 'Q_gamma0': '#6250d6', 'Oracle': '#3d3d3a',
         'Plan3_d1': '#86b6ef', 'Plan3_d2': '#e87ba4', 'Plan3_d3': '#008300', 'TrainFreq': '#a0522d'}
LABEL = {'LRU': 'LRU', 'Frequency': '빈도×비용', 'Predictor': '다음 요청 예측', 'CostOnly': '비용 전용',
         'Q': '선택 Q', 'Q_gamma0': 'Q γ=0', 'Oracle': 'Oracle(하한)',
         'Plan3_d1': '계획 깊이 1', 'Plan3_d2': '계획 깊이 2', 'Plan3_d3': '계획 깊이 3',
         'TrainFreq': '학습 빈도×비용'}
COND = {'ordered_weighted': '순서 유지 · A50/B150/C300', 'ordered_reversed': '순서 유지 · A300/B150/C50',
        'ordered_equal': '순서 유지 · 동일 비용', 'shuffled_equal': '섞기 · 동일 비용',
        'shuffled_weighted': '섞기 · A50/B150/C300', 'shuffled_reversed': '섞기 · A300/B150/C50'}


def save(fig, out, name):
    (out / 'figures').mkdir(exist_ok=True)
    for ext in ['png', 'svg']:
        fig.savefig(out / 'figures' / f'{name}.{ext}', dpi=170, bbox_inches='tight')
    plt.close(fig)


def plots(out):
    out = Path(out)
    summary = {(r['condition'], r['policy']): r for r in read_csv(out / 'summary.csv')}
    paired = {(r['condition'], r['contrast'], r['metric']): r for r in read_csv(out / 'paired_comparisons.csv')}

    # Policy costs, ordered weighted vs ordered reversed.
    policies = ['LRU', 'Frequency', 'TrainFreq', 'Predictor', 'CostOnly', 'Q', 'Q_gamma0', 'Oracle']
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
    for ax, c in zip(axes, ['ordered_weighted', 'ordered_reversed']):
        for i, p in enumerate(policies):
            r = summary[c, p]
            m, lo, hi = float(r['mean_cost']), float(r['mean_cost_ci_low']), float(r['mean_cost_ci_high'])
            ax.barh(i, m, color=COLOR[p], height=.62)
            ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], color='#2b2b29', capsize=3, lw=1)
            note = f'{m:.3f}'
            if p not in ('Q', 'Oracle', 'Q_gamma0'):
                d = paired.get((c, f'Q - {p}', 'mean_cost'))
                if d:
                    note += f'   Q−{LABEL[p]} {float(d["difference"]):+.3f}'
            ax.text(m + 2, i, note, va='center', fontsize=8.5, color='#2b2b29')
        ax.set_yticks(range(len(policies)), [LABEL[p] for p in policies])
        ax.invert_yaxis()
        ax.set_title(COND[c], fontsize=11)
        ax.set_xlabel('요청당 합성 재로딩 비용 (평균, 95% t CI, 시드 10개)')
        ax.grid(axis='x', alpha=.25)
        ax.set_xlim(0, 175)
    fig.suptitle('비용 매핑을 뒤집으면 γ=0만 크게 무너진다 — 선택 Q는 두 매핑 모두 비용 전용 규칙과 차이가 뚜렷하지 않음', fontsize=11)
    fig.tight_layout()
    save(fig, out, 'fig1_main_ordered_costs')

    # Paired differences Q - X (LRU is off-scale and omitted).
    contrasts = [('Q - Frequency', 'Frequency'), ('Q - Predictor', 'Predictor'), ('Q - CostOnly', 'CostOnly'), ('Q - Q_gamma0', 'Q_gamma0')]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
    for ax, c in zip(axes, ['ordered_weighted', 'ordered_reversed']):
        for i, (key, p) in enumerate(contrasts):
            r = paired[c, key, 'mean_cost']
            d, lo, hi = float(r['difference']), float(r['ci_low']), float(r['ci_high'])
            shown = max(min(d, 3.5), -12)
            ax.plot([max(lo, -12), min(hi, 3.5)], [i, i], color=COLOR[p], lw=2)
            ax.plot(shown, i, 'o', color=COLOR[p], ms=8, markeredgecolor='white', markeredgewidth=1.5)
            txt = f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}]' + ('  (축 밖)' if d != shown else '')
            ax.text(3.6, i, txt, va='center', fontsize=8.5)
        ax.axvline(0, color='#2b2b29', lw=.8)
        ax.set_yticks(range(len(contrasts)), [f'Q − {LABEL[p]}' for _, p in contrasts])
        ax.invert_yaxis(); ax.set_xlim(-12, 3.5)
        ax.set_title(COND[c], fontsize=11)
        ax.set_xlabel('짝지은 시드 차이 (음수 = 선택 Q 비용이 낮음)')
        ax.grid(axis='x', alpha=.25)
    fig.suptitle('선택 Q − 비교 정책 (95% t CI, 시드 10개). Q−LRU는 두 조건 모두 약 −38로 축 밖', fontsize=11)
    fig.tight_layout()
    save(fig, out, 'fig2_paired_differences')

    # Miss cost by model per episode.
    pol = ['Predictor', 'CostOnly', 'Q', 'Q_gamma0']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    shades = {'A': '#86b6ef', 'B': '#2a78d6', 'C': '#104281'}
    for ax, c in zip(axes, ['ordered_weighted', 'ordered_reversed']):
        base = [0] * len(pol)
        for m in 'ABC':
            vals = [float(summary[c, p]['cost_' + m]) for p in pol]
            ax.bar(range(len(pol)), vals, bottom=base, color=shades[m], width=.62, label=f'{m} 미스 비용',
                   edgecolor='white', linewidth=1.5)
            base = [a + b for a, b in zip(base, vals)]
        for i, t in enumerate(base):
            ax.text(i, t + 600, f'{t:,.0f}', ha='center', fontsize=8.5)
        ax.set_xticks(range(len(pol)), [LABEL[p] for p in pol])
        ax.set_title(COND[c], fontsize=11)
        ax.grid(axis='y', alpha=.25)
    axes[0].set_ylabel('에피소드(500요청)당 누적 합성 미스 비용')
    axes[1].legend(frameon=False, loc='upper left')
    fig.suptitle('어느 모델의 미스가 비용 차이를 만드는가 (시드 평균)', fontsize=11)
    fig.tight_layout()
    save(fig, out, 'fig3_miss_decomposition_ordered')

    # Agreement with the two eviction rules.
    agree = read_csv(out / 'decision_agreement.csv')
    conds = ['ordered_equal', 'ordered_weighted', 'ordered_reversed', 'shuffled_equal', 'shuffled_weighted', 'shuffled_reversed']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, policy in zip(axes, ['Q_gamma0', 'Q']):
        for j, (rule, color, lab) in enumerate([('smallest_id', '#6250d6', '모델 ID가 앞선 상주 모델 퇴출'),
                                                 ('cheapest', '#eb6834', '가장 싼 상주 모델 퇴출(동점 LRU)')]):
            vals = [100 * float(next(r for r in agree if r['condition'] == c and r['policy'] == policy)[f'agree_{rule}_rate']) for c in conds]
            xs = [i + (j - .5) * .36 for i in range(len(conds))]
            ax.bar(xs, vals, width=.34, color=color, label=lab)
            for x, v in zip(xs, vals):
                ax.text(x, v + 1.5, f'{v:.1f}', ha='center', fontsize=7.5)
        ax.set_xticks(range(len(conds)), [COND[c].replace(' · ', '\n') for c in conds], fontsize=8)
        ax.set_title(f'{LABEL[policy]}: 가득 찬 미스에서 규칙과의 행동 일치율', fontsize=11)
        ax.set_ylim(0, 112); ax.grid(axis='y', alpha=.25)
    axes[0].set_ylabel('일치율 (%) — 같은 캐시 상태에서 비교')
    axes[0].legend(frameon=False, loc='upper center', ncol=1, fontsize=8.5, bbox_to_anchor=(.5, -.22))
    fig.tight_layout()
    save(fig, out, 'fig4_decision_agreement')

    # Planning depth with the same request context.
    fig, ax = plt.subplots(figsize=(9, 3.8))
    conds = ['ordered_equal', 'ordered_weighted', 'ordered_reversed']
    items = [('Plan3_d2 - Plan3_d1', 'Plan3_d2'), ('Plan3_d3 - Plan3_d1', 'Plan3_d3'), ('Q - Plan3_d1', 'Q')]
    for i, c in enumerate(conds):
        for j, (key, p) in enumerate(items):
            r = paired[c, key, 'mean_cost']
            d, lo, hi = float(r['difference']), float(r['ci_low']), float(r['ci_high'])
            y = i + (j - 1) * .25
            ax.plot([lo, hi], [y, y], color=COLOR[p], lw=2)
            ax.plot(d, y, 'o', color=COLOR[p], ms=8, markeredgecolor='white', markeredgewidth=1.5,
                    label=f'{LABEL[p]} − 계획 깊이 1' if i == 0 else None)
            ax.text(1.2, y, f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}]', va='center', fontsize=8)
    ax.axvline(0, color='#2b2b29', lw=.8)
    ax.set_yticks(range(len(conds)), [COND[c] for c in conds]); ax.invert_yaxis()
    ax.set_xlim(-11, 1.1)
    ax.set_xlabel('짝지은 시드 차이 (음수 = 깊이 1보다 비용 낮음), 95% t CI')
    ax.legend(frameon=False, loc='lower left', fontsize=8.5)
    ax.set_title('같은 요청 정보(현재+직전 2요청)로 계획 깊이만 바꾼 비교 — 후속 선택 실험', fontsize=11)
    ax.grid(axis='x', alpha=.25)
    fig.tight_layout()
    save(fig, out, 'fig5_planning_depth')

    # Equal costs: Q against the stronger request-statistics baselines.
    policies = ['LRU', 'Frequency', 'Predictor', 'TrainFreq', 'Plan3_d2', 'Q', 'Oracle']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharex=True)
    for ax, c in zip(axes, ['ordered_equal', 'shuffled_equal']):
        for i, p in enumerate(policies):
            r = summary[c, p]
            m, lo, hi = float(r['mean_cost']), float(r['mean_cost_ci_low']), float(r['mean_cost_ci_high'])
            ax.barh(i, m, color=COLOR[p], height=.62)
            ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], color='#2b2b29', capsize=3, lw=1)
            note = f'{m:.3f}'
            d = paired.get((c, f'Q - {p}', 'mean_cost'))
            if d and p not in ('LRU', 'Frequency'):
                note += f'   Q−{LABEL[p]} {float(d["difference"]):+.3f} [{float(d["ci_low"]):+.3f}, {float(d["ci_high"]):+.3f}]'
            ax.text(m + 1, i, note, va='center', fontsize=8.5, color='#2b2b29')
        ax.set_yticks(range(len(policies)), [LABEL[p] for p in policies])
        ax.invert_yaxis()
        ax.set_title(COND[c], fontsize=11)
        ax.set_xlabel('요청당 합성 재로딩 비용 (평균, 95% t CI, 시드 10개)')
        ax.grid(axis='x', alpha=.25)
        ax.set_xlim(0, 95)
    fig.suptitle('동일 비용: 순서 유지에서는 학습 빈도×비용 규칙의 비용이 선택 Q보다 낮았고, 섞기에서는 차이가 뚜렷하지 않았다', fontsize=11)
    fig.tight_layout()
    save(fig, out, 'fig6_equal_cost_baselines')
    print('Wrote figures to', out / 'figures')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--out', required=True)
    plots(parser.parse_args().out)
