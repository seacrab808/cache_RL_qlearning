"""README and report figures (seaborn). Every number is read from results/*.csv.

  python make_figures.py
"""
import logging
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter

ROOT = Path(__file__).resolve().parent
R = ROOT / 'results'
OUT = ROOT / 'figures'

logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
PAPER, INK, MUTED, GRID = '#F4F7FC', '#17243B', '#496078', '#E3EAF3'
BLUE, ORANGE, RED, GRAY, DARK, TEAL, PURPLE = (
    '#145FCF', '#B96013', '#B83C4B', '#657891', '#25364E', '#167D78', '#7954A4',
)
sns.set_theme(style='white', rc={
    'font.family': ['Malgun Gothic', 'AppleGothic', 'NanumGothic', 'DejaVu Sans'],
    'axes.unicode_minus': False,
    'figure.facecolor': PAPER,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': GRID, 'axes.labelcolor': MUTED, 'text.color': INK,
    'xtick.color': MUTED, 'ytick.color': INK,
    'font.size': 11, 'axes.titlesize': 12, 'axes.titleweight': 'bold',
    'axes.labelsize': 10.5, 'xtick.labelsize': 10, 'ytick.labelsize': 10.5,
})

LAB = {'LRU': 'LRU', 'Frequency': '최근 빈도×비용', 'Predictor': '다음 요청 예측', 'Plan3_d2': '2단계 계획',
       'CostOnly': '비용 규칙', 'TrainFreq': '학습 빈도×비용 규칙', 'Q': 'Q-learning', 'Q_no_history': 'Q (기록 제거)',
       'Oracle': 'Oracle (하한)'}
COLOR = {'LRU': GRAY, 'Frequency': GRAY, 'Predictor': GRAY, 'Plan3_d2': GRAY, 'CostOnly': ORANGE, 'TrainFreq': ORANGE,
         'Q': BLUE, 'Oracle': DARK}
POLICIES = ['LRU', 'Frequency', 'Predictor', 'Plan3_d2', 'CostOnly', 'TrainFreq', 'Q', 'Oracle']
BASELINES = POLICIES[:6]
COSTS = {'equal': '동일 비용\n100/100/100', 'weighted': 'C가 비쌈\nA50/B150/C300', 'reversed': 'A가 비쌈\nA300/B150/C50'}
GEN = {'original': '기존 요청열 (B가 43%)', 'phase': '구간 전환 요청열 (모두 33%)'}


def csv(path):
    return pd.read_csv(R / path, encoding='utf-8-sig')


fu_s, fu_p = csv('followup/summary.csv'), csv('followup/paired_comparisons.csv')
fu_p = fu_p[fu_p.metric == 'mean_cost']
ph_s, ph_p = csv('phase_shift/summary.csv'), csv('phase_shift/paired_comparisons.csv')
SUMMARY = pd.concat([fu_s.rename(columns={'mean_cost_ci_low': 'ci_low', 'mean_cost_ci_high': 'ci_high'}).assign(generator='original'),
                     ph_s.assign(generator='phase')])[['generator', 'condition', 'policy', 'mean_cost', 'ci_low', 'ci_high']]
PAIRED = pd.concat([fu_p.assign(generator='original'), ph_p.assign(generator='phase')])


def row(df, **where):
    for k, v in where.items():
        df = df[df[k] == v]
    return df.iloc[0]


def num(x, digits=2):
    s = f'{x:+.{digits}f}'
    return s[1:] if float(s) == 0 else s


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f'{name}.png', dpi=180, bbox_inches='tight', pad_inches=.24)
    plt.close(fig)


def heading(fig, title, subtitle, *, top=.8, bottom=.17, wspace=.32, hspace=.55):
    fig.text(.07, .955, title, fontsize=21, fontweight='bold', va='top')
    fig.text(.07, .955 - .38 / fig.get_figheight(), subtitle, fontsize=11.5, color=MUTED, va='top')
    fig.subplots_adjust(left=.07, right=.98, top=top, bottom=bottom, wspace=wspace, hspace=hspace)


def clean(ax, axis='x'):
    getattr(ax, f'{axis}axis').grid(True, color=GRID, lw=.85)
    ax.set_axisbelow(True)
    sns.despine(ax=ax, left=True, bottom=True)
    ax.tick_params(length=0)


def legend(fig, colors, *, points=False):
    if points:
        handles = [Line2D([], [], marker='o', lw=0, color=color, label=label)
                   for label, color in colors.items()]
    else:
        handles = [Patch(color=color, label=label) for label, color in colors.items()]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.53, .015),
               ncol=len(handles), frameon=False, fontsize=10.5)


def policy_panels(generator, name, title):
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 5.45), sharey=True)
    heading(fig, title, '순서 유지 · 시드 10개 평균과 95% 신뢰구간', top=.72, bottom=.18, wspace=.12)
    fig.subplots_adjust(left=.17)
    limit = SUMMARY[(SUMMARY.generator == generator) & SUMMARY.condition.str.startswith('ordered')
                    & SUMMARY.policy.isin(POLICIES)].ci_high.max()
    for ax, (cost, label) in zip(axes, COSTS.items()):
        condition = f'ordered_{cost}'
        data = pd.DataFrame([row(SUMMARY, generator=generator, condition=condition, policy=p) for p in POLICIES])
        ax.axhspan(5.55, 6.45, color='#E7F0FF', zorder=0)
        for i, r in enumerate(data.itertuples()):
            color = COLOR[r.policy]
            ax.errorbar(r.mean_cost, i, xerr=[[r.mean_cost - r.ci_low], [r.ci_high - r.mean_cost]],
                        fmt='o', color=color, ecolor=color, capsize=2.5, lw=1.5,
                        markersize=7, markeredgecolor='white', markeredgewidth=.7, zorder=4)
            ax.text(-.035, i, f'{r.mean_cost:.2f}', transform=ax.get_yaxis_transform(),
                    ha='right', va='center', color=color, fontweight='bold', fontsize=10)
            if r.policy in BASELINES:
                d = row(PAIRED, generator=generator, condition=condition, contrast=f'Q - {r.policy}')
                clear = not d.ci_low <= 0 <= d.ci_high
                delta_color = (BLUE if d.difference < 0 else RED) if clear else MUTED
                ax.text(1.04, i, num(d.difference) if clear else '·', transform=ax.get_yaxis_transform(),
                        ha='left', va='center', color=delta_color, fontsize=9.5,
                        fontweight='bold' if clear else 'normal')
        ax.set_xlim(0, limit * 1.08)
        ax.set_ylim(7.55, -.55)
        ax.set_yticks(range(len(POLICIES)), [LAB[p] for p in POLICIES])
        ax.tick_params(axis='y', pad=40)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_title(label, loc='left', pad=23, linespacing=1.4)
        ax.text(-.035, 1.016, '평균', transform=ax.transAxes, ha='right', color=MUTED, fontsize=9)
        ax.text(1.04, 1.016, 'Q 차이', transform=ax.transAxes, ha='left', color=MUTED, fontsize=9)
        clean(ax)
    fig.subplots_adjust(wspace=.45, right=.935)
    fig.text(.54, .099, '요청당 비용  ·  오른쪽은 Q − 해당 정책  ·  점은 95% 신뢰구간이 0을 포함',
             ha='center', fontsize=10.5, color=MUTED)
    legend(fig, {'기존 기준선': GRAY, '비용·빈도 규칙': ORANGE, 'Q-learning': BLUE, 'Oracle (하한)': DARK}, points=True)
    save(fig, name)


def when_map():
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.05), sharey=True)
    heading(fig, 'Q-learning은 언제 기준선보다 나은가?',
            '요청당 비용의 짝지은 차이 (Q − 기준선) · 파랑은 Q가 낮음 · 점은 95% 신뢰구간이 0을 포함',
            top=.70, bottom=.26, wspace=.07)
    fig.subplots_adjust(left=.19)
    costs = ('동일', 'C 비쌈', 'A 비쌈')
    conditions = [f'{order}_{cost}' for order in ('ordered', 'shuffled') for cost in COSTS]
    cmap = LinearSegmentedColormap.from_list('cost_difference', ['#1456AE', '#F2F5FA', '#B43B49'])
    for ax, generator in zip(axes, GEN):
        rows = [[row(PAIRED, generator=generator, condition=c, contrast=f'Q - {b}')
                 for c in conditions] for b in BASELINES]
        diff = np.array([[r.difference for r in rs] for rs in rows])
        clear = np.array([[not r.ci_low <= 0 <= r.ci_high for r in rs] for rs in rows])
        values = np.where(clear, diff, 0)
        sns.heatmap(values, cmap=cmap, vmin=-6, vmax=6, linewidths=1.8, linecolor=PAPER,
                    xticklabels=costs * 2, yticklabels=[LAB[b] for b in BASELINES],
                    cbar=False, ax=ax)
        for (i, j), value in np.ndenumerate(values):
            label = num(value, 1) if clear[i, j] else '·'
            ax.text(j + .5, i + .5, label, ha='center', va='center',
                    color='white' if abs(value) >= 4 else INK, fontweight='bold', fontsize=11)
        ax.set_title(GEN[generator], loc='left', pad=28)
        ax.tick_params(length=0, labelrotation=0)
        ax.axvline(3, color=PAPER, lw=6)
        for x, label in ((.25, '순서 유지'), (.75, '섞기')):
            ax.text(x, 1.025, label, transform=ax.transAxes, ha='center', color=MUTED, fontsize=10)
    cax = fig.add_axes([.35, .085, .46, .03])
    scale = fig.colorbar(axes[0].collections[0], cax=cax, orientation='horizontal', ticks=[-6, -3, 0, 3, 6])
    scale.ax.set_xticklabels(['≤ −6', '−3', '0', '+3', '≥ +6'])
    scale.ax.tick_params(length=0)
    scale.outline.set_visible(False)
    save(fig, 'fig3_when_map')


def workload_structure():
    """Request shares of the two generators and boundary decisions on the phase workload."""
    main = csv('main/workloads.csv')
    main = main[main.split == 'train']
    counts = pd.Series(list(''.join(main.ordered))).value_counts(normalize=True)
    phase = csv('phase_shift/train_shares.csv').mean()
    shares = pd.DataFrame([dict(generator=GEN['original'].split(' (')[0], model=m, share=100 * counts[m]) for m in 'ABC'] +
                          [dict(generator=GEN['phase'].split(' (')[0], model=m, share=100 * phase[f'train_share_{m}']) for m in 'ABC'])
    fig, (ax, boundary_ax) = plt.subplots(1, 2, figsize=(11.8, 4.45))
    heading(fig, '요청 빈도와 구간 전환',
            '두 요청열의 학습 요청 비율과 구간 전환 요청열의 캐시 선택을 비교', top=.73, bottom=.16, wspace=.44)
    fig.subplots_adjust(left=.09)
    sns.barplot(data=shares, x='generator', y='share', hue='model', palette=[TEAL, ORANGE, PURPLE],
                ax=ax, width=.7, saturation=1, legend=False)
    for bars, model, color in zip(ax.containers, 'ABC', (TEAL, ORANGE, PURPLE)):
        ax.bar_label(bars, labels=[f'{model} · {bar.get_height():.1f}%' for bar in bars],
                     padding=5, fontsize=9, color=color, fontweight='bold')
    ax.axhline(100 / 3, color=MUTED, lw=1, ls='--')
    ax.set_ylim(0, 50)
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.set(xlabel='', ylabel='')
    ax.set_title('모델별 학습 요청 비율', loc='left', pad=11)
    clean(ax, 'y')

    b = csv('phase_shift/boundary_decisions.csv')
    b['label'] = b.policy.map(LAB)
    b['share'] = 100 * b.rate
    sns.barplot(data=b, y='label', x='share', hue='label', palette=[GRAY, GRAY, GRAY, BLUE],
                legend=False, ax=boundary_ax, width=.56, saturation=1)
    for i, r in enumerate(b.itertuples()):
        boundary_ax.text(r.share - 2.5, i, f'{r.share:.1f}%', va='center', ha='right',
                         fontsize=10.5, fontweight='bold', color='white')
    boundary_ax.set_xlim(0, 101)
    boundary_ax.set_xticks([0, 25, 50, 75, 100])
    boundary_ax.xaxis.set_major_formatter(PercentFormatter(100))
    boundary_ax.set(xlabel='가득 찬 미스 전체 · 동일 비용', ylabel='')
    boundary_ax.set_title('새 구간의 모델 쌍을 남긴 비율', loc='left', pad=11)
    clean(boundary_ax)
    save(fig, 'fig4_workloads')


def grouped_costs(ax, data, hue, palette, digits):
    sns.barplot(data=data, x='cost', y='mean_cost', hue=hue, palette=palette,
                hue_order=list(palette), order=list(COSTS.values()), ax=ax, width=.8,
                saturation=1, legend=False, errorbar=None)
    top = data.ci_high.max()
    for bars, label in zip(ax.containers, palette):
        sub = data[data[hue] == label].set_index('cost').loc[list(COSTS.values())]
        centers = [bar.get_x() + bar.get_width() / 2 for bar in bars]
        ax.errorbar(centers, sub.mean_cost,
                    yerr=[sub.mean_cost - sub.ci_low, sub.ci_high - sub.mean_cost],
                    fmt='none', ecolor=INK, capsize=2.5, lw=1)
        for x, r in zip(centers, sub.itertuples()):
            ax.text(x, r.ci_high + top * .024, f'{r.mean_cost:.{digits}f}', ha='center',
                    fontsize=9, color=palette[label], fontweight='bold')
    ax.set_ylim(0, top * 1.18)
    ax.set(xlabel='', ylabel='요청당 비용')
    clean(ax, 'y')


def gamma_effect():
    """Discount factor as a hyperparameter: test cost of every gamma on the ordered conditions."""
    old = pd.concat([csv('main/summary.csv'), csv('sensitivity/summary.csv')]).assign(generator='original')
    df = pd.concat([old, ph_s.assign(generator='phase')])
    palette = {'γ = 0': ORANGE, 'γ = 0.9': BLUE, 'γ = 0.99': TEAL}
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))
    heading(fig, '할인율에 따른 Q-learning 비용',
            '순서 유지 · 조건별 평가 비용 평균과 95% 신뢰구간', top=.73, bottom=.24)
    fig.subplots_adjust(left=.09)
    for ax, generator in zip(axes, GEN):
        rows = [dict(cost=label, gamma=f'γ = {gamma}',
                     **row(df, generator=generator, condition=f'ordered_{cost}',
                           policy=f'Q_gamma{gamma}')[['mean_cost', 'ci_low', 'ci_high']])
                for cost, label in COSTS.items() for gamma in ('0', '0.9', '0.99')]
        grouped_costs(ax, pd.DataFrame(rows), 'gamma', palette, digits=1)
        ax.set_title(GEN[generator], loc='left', pad=10)
    legend(fig, palette)
    save(fig, 'fig5_gamma')


def rl_algorithms():
    # Compare selected-gamma test cost and validation learning curves.
    summary = csv('rl_variants/summary.csv')
    curves = csv('rl_variants/learning_curves.csv')
    names = {'q': 'Q-learning', 'sarsa': 'SARSA', 'expected': 'Expected SARSA'}
    palette = {'Q-learning': BLUE, 'SARSA': ORANGE, 'Expected SARSA': TEAL}
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8))
    heading(fig, 'Q-learning, SARSA, Expected SARSA',
            '순서 유지 · 위는 평가 비용 · 아래는 동일 비용에서의 검증 곡선 (γ = 0.9) · 구간은 95% 신뢰구간',
            top=.79, bottom=.15, hspace=.52)
    fig.subplots_adjust(left=.09)
    for j, generator in enumerate(GEN):
        ax = axes[0, j]
        data = summary[(summary.generator == generator) & (summary.gamma == 'selected')].copy()
        data['algorithm'] = data.rule.map(names)
        data['cost'] = data.condition.map(lambda condition: COSTS[condition.split('_')[1]])
        grouped_costs(ax, data, 'algorithm', palette, digits=2)
        ax.set_title(GEN[generator], loc='left', pad=10)

        ax = axes[1, j]
        data = curves[(curves.generator == generator) & (curves.condition == 'ordered_equal')
                      & (curves.gamma == .9)].copy()
        data['algorithm'] = data.rule.map(names)
        sns.lineplot(data=data, x='episode', y='validation_cost', hue='algorithm', style='algorithm',
                     hue_order=list(palette), style_order=list(palette), palette=palette,
                     markers=['o', 's', 'D'], dashes=['', (3, 2), (1, 2)], errorbar=('ci', 95),
                     seed=0, markersize=5, lw=1.8, legend=j == 1, ax=ax)
        ax.set(xticks=[10, 40, 80, 120, 160], xlabel='학습 에피소드', ylabel='검증 요청당 비용')
        clean(ax, 'y')
    handles, labels = axes[1, 1].get_legend_handles_labels()
    axes[1, 1].get_legend().remove()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.53, .015),
               ncol=len(labels), frameon=False, fontsize=10.5)
    save(fig, 'fig6_rl_algorithms')


def history_effect():
    """Benefit of the two explicit previous requests in the state (Q_no_history - Q)."""
    old = pd.concat([csv('main/paired_comparisons.csv'), csv('sensitivity/paired_comparisons.csv')]).assign(generator='original')
    df = pd.concat([old, ph_p.assign(generator='phase')])
    df = df[df.contrast == 'Q - Q_no_history']
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), sharex=True, sharey=True)
    heading(fig, '상태에 직전 두 요청을 넣은 효과',
            '기록을 뺀 Q − 전체 Q · 양수면 요청 기록을 사용했을 때 비용이 낮음',
            top=.73, bottom=.18, wspace=.24)
    fig.subplots_adjust(left=.19)
    for ax, g in zip(axes, GEN):
        ax.axhspan(2.5, 5.5, color='#EAF0F8', zorder=0)
        y = 0
        ticks = []
        for order, olab in (('ordered', '순서 유지'), ('shuffled', '섞기')):
            for cost, clab in (('equal', '동일 비용'), ('weighted', 'C가 비쌈'), ('reversed', 'A가 비쌈')):
                r = row(df, generator=g, condition=f'{order}_{cost}')
                d, lo, hi = -r.difference, -r.ci_high, -r.ci_low
                clear = not (lo <= 0 <= hi)
                color = BLUE if clear and d > 0 else (RED if clear else GRAY)
                ax.plot([lo, hi], [y, y], color=color, lw=3, solid_capstyle='round')
                ax.plot(d, y, 'o', color=color, ms=10, markeredgecolor='white', markeredgewidth=2)
                ax.text(2.75, y, f'{num(d)} [{num(lo)}, {num(hi)}]', va='center', fontsize=10.5, color=INK if clear else MUTED,
                        fontweight='bold' if clear else 'normal')
                ticks.append(f'{olab} · {clab}')
                y += 1
        ax.axvline(0, color=INK, lw=1)
        ax.set_yticks(range(6), ticks)
        ax.set_ylim(5.5, -.5)
        ax.set_xlim(-1.2, 5.5)
        ax.set_xticks([-1, 0, 1, 2])
        ax.set_title(GEN[g], loc='left', pad=10)
        ax.set_xlabel('요청당 비용 차이 [95% 신뢰구간]')
        clean(ax)
    save(fig, 'fig7_history')


def structure_checks():
    """Post-hoc checks: same-state predictor, cycle-aware rule and other phase structures, as cost above Oracle."""
    s1, s2 = csv('structure_checks/part1_summary.csv'), csv('structure_checks/part2_summary.csv')
    names = {'base': '가장 낮은 기존 기준선', 'CachePredictor': 'Q와 같은 상태의 1단계 예측', 'Q': 'Q-learning',
             'PhaseRule': '순환 순서를 미리 아는 규칙'}
    colors = {'base': GRAY, 'CachePredictor': TEAL, 'Q': BLUE, 'PhaseRule': PURPLE}
    left, right = [], []
    for cost, label in COSTS.items():
        c = f'ordered_{cost}'
        oracle = row(ph_s, condition=c, policy='Oracle').mean_cost
        values = {'base': min(row(ph_s, condition=c, policy=b).mean_cost for b in BASELINES)}
        values.update({p: row(s1, condition=c, policy=p).mean_cost for p in ('CachePredictor', 'Q', 'PhaseRule')})
        left += [dict(group=label.split('\n')[0], kind=k, excess=v - oracle) for k, v in values.items()]
    oracle = row(ph_s, condition='ordered_equal', policy='Oracle').mean_cost
    values = {'base': min(row(ph_s, condition='ordered_equal', policy=b).mean_cost for b in BASELINES)}
    values.update({p: row(s1, condition='ordered_equal', policy=p).mean_cost for p in ('CachePredictor', 'Q', 'PhaseRule')})
    right += [dict(group='구간 10\n(본 실험)', kind=k, excess=v - oracle) for k, v in values.items()]
    for variant, label in (('len4', '구간 4'), ('len20', '구간 20'), ('random_order', '구간 10\n다음 쌍 무작위')):
        oracle = row(s2, variant=variant, policy='Oracle').mean_cost
        values = {'base': min(row(s2, variant=variant, policy=b).mean_cost for b in ('LRU', 'TrainFreq', 'Predictor', 'Plan3_d2'))}
        values.update({p: row(s2, variant=variant, policy=p).mean_cost for p in ('CachePredictor', 'Q', 'PhaseRule')})
        right += [dict(group=label, kind=k, excess=v - oracle) for k, v in values.items()]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), gridspec_kw=dict(width_ratios=[3, 4]), sharey=True)
    heading(fig, '구간 구조를 바꿨을 때의 비용',
            '사후 점검 · Oracle보다 높은 요청당 비용 · 0에 가까울수록 좋음', top=.72, bottom=.24)
    for ax, data, title in ((axes[0], left, '순서 유지 · 비용 조건별 비교'),
                            (axes[1], right, '동일 비용 · 구간 구조별 비교')):
        df = pd.DataFrame(data)
        sns.barplot(data=df, x='group', y='excess', hue='kind', hue_order=list(names),
                    palette=colors, ax=ax, width=.8, saturation=1, legend=False, errorbar=None)
        for kind, bars in zip(names, ax.containers):
            ax.bar_label(bars, fmt='%.2f', padding=4, color=colors[kind], fontsize=8.5)
        ax.set_title(title, loc='left', pad=10)
        ax.set(xlabel='', ylabel='')
        clean(ax, 'y')
    axes[0].set_ylim(0, max(r['excess'] for r in left + right) * 1.16)
    legend(fig, {name: colors[key] for key, name in names.items()})
    save(fig, 'fig8_structure_checks')


if __name__ == '__main__':
    policy_panels('original', 'fig1_original', '기존 요청열에서 정책별 비용')
    policy_panels('phase', 'fig2_phase_shift', '구간 전환 요청열에서 정책별 비용')
    when_map()
    workload_structure()
    gamma_effect()
    history_effect()
    rl_algorithms()
    structure_checks()
    print('Wrote figures to', OUT)
