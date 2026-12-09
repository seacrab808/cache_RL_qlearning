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
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
R = ROOT / 'results'
OUT = ROOT / 'figures'

logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
sns.set_theme(style='white', rc={
    'font.family': ['Malgun Gothic', 'AppleGothic', 'NanumGothic', 'DejaVu Sans'], 'axes.unicode_minus': False,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#C7CBD1', 'axes.labelcolor': '#3A3A3C',
    'xtick.color': '#3A3A3C', 'ytick.color': '#1C1C1E', 'font.size': 12, 'axes.titlesize': 14, 'axes.titleweight': 'bold',
    'axes.labelsize': 11.5, 'xtick.labelsize': 11, 'ytick.labelsize': 12, 'figure.titlesize': 16, 'figure.titleweight': 'bold'})

INK, MUTED, GRID = '#1C1C1E', '#6E6E73', '#ECECF0'
BLUE, ORANGE, RED, GRAY, DARK, TEAL, PURPLE = '#007AFF', '#FF9500', '#FF3B30', '#AEAEB2', '#1C1C1E', '#30B0C7', '#AF52DE'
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
    fig.savefig(OUT / f'{name}.png', dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def clean(ax, axis='x'):
    getattr(ax, f'{axis}axis').grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    sns.despine(ax=ax, left=axis == 'x', bottom=axis == 'y')
    ax.tick_params(length=0)


def policy_panels(generator, name, title):
    """Mean cost per policy on the three ordered conditions, with the paired difference to Q."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), sharey=True)
    for ax, (cost, label) in zip(axes, COSTS.items()):
        c = f'ordered_{cost}'
        df = pd.DataFrame([row(SUMMARY, generator=generator, condition=c, policy=p) for p in POLICIES])
        df['label'] = df.policy.map(LAB)
        sns.barplot(data=df, y='label', x='mean_cost', hue='label', palette=[COLOR[p] for p in df.policy], legend=False,
                    ax=ax, width=.68, saturation=1)
        ax.errorbar(df.mean_cost, range(len(df)), xerr=[df.mean_cost - df.ci_low, df.ci_high - df.mean_cost],
                    fmt='none', ecolor=INK, capsize=2.5, lw=1)
        top = df.ci_high.max()
        for i, r in enumerate(df.itertuples()):
            ax.text(r.ci_high + top * .025, i, f'{r.mean_cost:.2f}', va='center', fontsize=12,
                    fontweight='bold' if r.policy in ('Q', 'CostOnly', 'TrainFreq') else 'normal', color=INK)
            if r.policy in BASELINES:
                d = row(PAIRED, generator=generator, condition=c, contrast=f'Q - {r.policy}')
                clear = not (d.ci_low <= 0 <= d.ci_high)
                text = f'Q가 {abs(d.difference):.2f} {"낮음" if d.difference < 0 else "높음"}' if clear else '차이 불분명'
                ax.text(r.ci_high + top * .21, i, text, va='center', fontsize=10.5,
                        color=(BLUE if d.difference < 0 else RED) if clear else MUTED, fontweight='bold' if clear else 'normal')
        ax.set_xlim(0, top * 1.62)
        ax.set_title(label, pad=10)
        ax.set_xlabel('요청당 비용 (시드 10개 평균, 95% CI)')
        ax.set_ylabel('')
        clean(ax)
    fig.legend(handles=[Patch(color=GRAY, label='기존 기준선'), Patch(color=ORANGE, label='비용·빈도 규칙'),
                        Patch(color=BLUE, label='Q-learning'), Patch(color=DARK, label='Oracle (미래를 아는 하한)')],
               loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(.5, -.06), fontsize=11.5)
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    save(fig, name)


def when_map():
    """Q minus each baseline over all twelve conditions."""
    cols, labels = [], []
    for g in GEN:
        for order, olab in (('ordered', '순서 유지'), ('shuffled', '섞기')):
            for cost, clab in (('equal', '동일'), ('weighted', 'C 비쌈'), ('reversed', 'A 비쌈')):
                cols.append((g, f'{order}_{cost}'))
                labels.append(f'{olab}\n{clab}')
    diff = np.array([[row(PAIRED, generator=g, condition=c, contrast=f'Q - {b}').difference for g, c in cols] for b in BASELINES])
    clear = np.array([[not (row(PAIRED, generator=g, condition=c, contrast=f'Q - {b}').ci_low <= 0
                            <= row(PAIRED, generator=g, condition=c, contrast=f'Q - {b}').ci_high) for g, c in cols] for b in BASELINES])
    annot = np.array([[num(d, 1) if k else '·' for d, k in zip(dr, kr)] for dr, kr in zip(diff, clear)])
    cmap = LinearSegmentedColormap.from_list('q', ['#0A5FD1', '#8EC0FF', '#F5F5F7', '#FFB3AE', '#E0352B'])
    fig, ax = plt.subplots(figsize=(15.5, 5.4))
    sns.heatmap(np.where(clear, diff, 0), annot=annot, fmt='', cmap=cmap, vmin=-6, vmax=6, center=0, linewidths=3, linecolor='white',
                cbar_kws=dict(label='Q - 기준선 (요청당 비용, ±6에서 색 고정)', shrink=.85, pad=.015), annot_kws=dict(fontsize=11.5, fontweight='bold'), ax=ax)
    ax.set_xticklabels(labels, rotation=0, fontsize=10.5)
    ax.set_yticklabels([LAB[b] for b in BASELINES], rotation=0)
    ax.tick_params(length=0)
    ax.axvline(6, color=INK, lw=2.5)
    for x, g in ((3, 'original'), (9, 'phase')):
        ax.text(x, -.28, GEN[g], ha='center', va='bottom', fontsize=13.5, fontweight='bold', color=INK)
    ax.set_title('Q-learning은 언제 기준선보다 나은가?   파랑 = Q가 낮음 · 빨강 = Q가 높음 · 점 = 95% CI가 0을 포함', pad=40, fontsize=14)
    save(fig, 'fig3_when_map')


def workload_structure():
    """Request shares of the two generators and boundary decisions on the phase workload."""
    main = csv('main/workloads.csv')
    main = main[main.split == 'train']
    counts = pd.Series(list(''.join(main.ordered))).value_counts(normalize=True)
    phase = csv('phase_shift/train_shares.csv').mean()
    shares = pd.DataFrame([dict(generator=GEN['original'].split(' (')[0], model=m, share=100 * counts[m]) for m in 'ABC'] +
                          [dict(generator=GEN['phase'].split(' (')[0], model=m, share=100 * phase[f'train_share_{m}']) for m in 'ABC'])
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw=dict(width_ratios=[1.15, 1]))
    ax = axes[0]
    sns.barplot(data=shares, x='generator', y='share', hue='model', palette=[TEAL, ORANGE, PURPLE], ax=ax, width=.7, saturation=1)
    for bars in ax.containers:
        ax.bar_label(bars, fmt='%.1f%%', padding=3, fontsize=12, fontweight='bold')
    ax.axhline(100 / 3, color=MUTED, lw=1, ls='--')
    ax.set_ylim(0, 52)
    ax.set_xlabel('')
    ax.set_ylabel('학습 요청에서 차지하는 비율 (%)')
    ax.set_title('모델별 요청 비율: 빈도 규칙이 쓸 정보가 있는가', pad=10)
    ax.legend(title='모델', frameon=False, ncol=3, loc='upper right')
    clean(ax, 'y')
    ax = axes[1]
    b = csv('phase_shift/boundary_decisions.csv')
    b['label'] = b.policy.map(LAB)
    sns.barplot(data=b, y='label', x=100 * b.rate, hue='label', palette=[GRAY, GRAY, GRAY, BLUE], legend=False, ax=ax, width=.62, saturation=1)
    for i, r in enumerate(b.itertuples()):
        ax.text(100 * r.rate + 1.5, i, f'{100 * r.rate:.1f}%', va='center', fontsize=12.5, fontweight='bold')
    ax.set_xlim(0, 118)
    ax.set_xlabel('가득 찬 미스에서 새 구간의 모델 쌍을 남긴 비율 (%)')
    ax.set_ylabel('')
    ax.set_title('구간이 바뀔 때 무엇을 내보냈나 (동일 비용)', pad=10)
    clean(ax)
    fig.tight_layout(w_pad=3)
    save(fig, 'fig4_workloads')


def gamma_effect():
    """Discount factor as a hyperparameter: test cost of every gamma on the ordered conditions."""
    old = pd.concat([csv('main/summary.csv'), csv('sensitivity/summary.csv')]).assign(generator='original')
    df = pd.concat([old, ph_s.assign(generator='phase')])
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))
    for ax, g in zip(axes, GEN):
        rows = [dict(cost=COSTS[c].replace('\n', '\n'), gamma=f'γ = {k}', **row(df, generator=g, condition=f'ordered_{c}', policy=f'Q_gamma{k}')[['mean_cost', 'ci_low', 'ci_high']])
                for c in COSTS for k in ('0', '0.9', '0.99')]
        d = pd.DataFrame(rows)
        sns.barplot(data=d, x='cost', y='mean_cost', hue='gamma', palette=[RED, BLUE, '#8EC0FF'], ax=ax, width=.74, saturation=1)
        for bars, k in zip(ax.containers, ('γ = 0', 'γ = 0.9', 'γ = 0.99')):
            sub = d[d.gamma == k]
            ax.errorbar([p.get_x() + p.get_width() / 2 for p in bars], sub.mean_cost, yerr=[sub.mean_cost - sub.ci_low, sub.ci_high - sub.mean_cost],
                        fmt='none', ecolor=INK, capsize=3, lw=1)
            for p, r in zip(bars, sub.itertuples()):
                ax.text(p.get_x() + p.get_width() / 2, r.ci_high + d.ci_high.max() * .02, f'{r.mean_cost:.1f}', ha='center', fontsize=11, fontweight='bold')
        ax.set_ylim(0, d.ci_high.max() * 1.14)
        ax.set_title(GEN[g], pad=10)
        ax.set_xlabel('')
        ax.set_ylabel('요청당 비용 (95% CI)')
        ax.legend(frameon=False, title='', loc='upper left', ncol=3)
        clean(ax, 'y')
    fig.suptitle('할인율 γ 비교 (순서 유지): γ=0은 미래를 보지 않아 동점 규칙으로만 움직인다', y=1.02)
    fig.tight_layout(w_pad=3)
    save(fig, 'fig5_gamma')


def rl_algorithms():
    """Q-learning, SARSA and Expected SARSA: selected-gamma test cost and validation curves."""
    s, curves = csv('rl_variants/summary.csv'), csv('rl_variants/learning_curves.csv')
    names = {'q': 'Q-learning', 'sarsa': 'SARSA', 'expected': 'Expected SARSA'}
    palette = {'Q-learning': BLUE, 'SARSA': ORANGE, 'Expected SARSA': TEAL}
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    for j, g in enumerate(GEN):
        ax = axes[0, j]
        d = s[(s.generator == g) & (s.gamma == 'selected')].copy()
        d['algorithm'] = d.rule.map(names)
        d['cost'] = d.condition.map(lambda c: COSTS[c.split('_')[1]])
        sns.barplot(data=d, x='cost', y='mean_cost', hue='algorithm', palette=palette, ax=ax, width=.74, saturation=1)
        for bars, rule in zip(ax.containers, names.values()):
            sub = d[d.algorithm == rule]
            ax.errorbar([p.get_x() + p.get_width() / 2 for p in bars], sub.mean_cost, yerr=[sub.mean_cost - sub.ci_low, sub.ci_high - sub.mean_cost],
                        fmt='none', ecolor=INK, capsize=3, lw=1)
            for p, r in zip(bars, sub.itertuples()):
                ax.text(p.get_x() + p.get_width() / 2, r.ci_high + d.ci_high.max() * .02, f'{r.mean_cost:.2f}', ha='center', fontsize=10.5, fontweight='bold')
        ax.set_ylim(0, d.ci_high.max() * 1.16)
        ax.set_title(f'{GEN[g]} · 평가 비용 (γ는 검증으로 선택)', pad=10)
        ax.set_xlabel('')
        ax.set_ylabel('요청당 비용 (95% CI)')
        ax.legend(frameon=False, title='', loc='upper left', ncol=3)
        clean(ax, 'y')
        ax = axes[1, j]
        d = curves[(curves.generator == g) & (curves.condition == 'ordered_equal') & (curves.gamma == .9)].copy()
        d['algorithm'] = d.rule.map(names)
        sns.lineplot(data=d, x='episode', y='validation_cost', hue='algorithm', palette=palette, errorbar=('ci', 95), marker='o', ms=5, lw=2.2, ax=ax)
        ax.set_title(f'{GEN[g]} · 검증 곡선 (동일 비용, γ = 0.9)', pad=10)
        ax.set_xlabel('학습 에피소드')
        ax.set_ylabel('검증 요청당 비용 (시드 평균, 95% CI)')
        ax.legend(frameon=False, title='')
        clean(ax, 'y')
    fig.suptitle('RL 알고리즘 비교: 같은 상태·데이터·탐험 일정에서 부트스트랩 목표만 바꿈', y=1.0)
    fig.tight_layout(h_pad=2.5, w_pad=3)
    save(fig, 'fig6_rl_algorithms')


def history_effect():
    """Benefit of the two explicit previous requests in the state (Q_no_history - Q)."""
    old = pd.concat([csv('main/paired_comparisons.csv'), csv('sensitivity/paired_comparisons.csv')]).assign(generator='original')
    df = pd.concat([old, ph_p.assign(generator='phase')])
    df = df[df.contrast == 'Q - Q_no_history']
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.4), sharex=True)
    for ax, g in zip(axes, GEN):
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
        ax.invert_yaxis()
        ax.set_xlim(-1.2, 4.6)
        ax.set_title(GEN[g], pad=10)
        ax.set_xlabel('기록 이익 = Q(기록 제거) - Q   (양수 = 직전 두 요청이 도움)')
        clean(ax)
    fig.suptitle('상태에 직전 두 요청을 넣은 효과 (95% CI)', y=1.03)
    fig.tight_layout(w_pad=3)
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
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.4), gridspec_kw=dict(width_ratios=[1, 1.3]))
    for ax, data, title in ((axes[0], left, '구간 전환 요청열 · 순서 유지 (시드 20–29)'),
                            (axes[1], right, '동일 비용에서 요청열 구조를 바꿈 (새 시드 30–39)')):
        df = pd.DataFrame(data)
        df['name'] = df.kind.map(names)
        sns.barplot(data=df, x='group', y='excess', hue='name', hue_order=list(names.values()),
                    palette=[colors[k] for k in names], ax=ax, width=.8, saturation=1, legend=False)
        for bar, v in zip(ax.patches, [r['excess'] for k in names for r in data if r['kind'] == k]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + .08, f'{v:.2f}', ha='center', va='bottom', fontsize=9.5, color=INK)
        ax.set_title(title, pad=10)
        ax.set_xlabel('')
        ax.set_ylabel('Oracle보다 높은 비용 (요청당, 낮을수록 좋음)')
        clean(ax, 'y')
    fig.legend(handles=[Patch(color=colors[k], label=v) for k, v in names.items()], loc='lower center', ncol=4,
               frameon=False, bbox_to_anchor=(.5, -.07), fontsize=11.5)
    fig.suptitle('사후 점검: Q의 이점은 예측 가능한 순서에서 나온다 · 순환을 미리 아는 규칙은 순환이 맞을 때 Q와 같거나 더 낮다', y=1.02)
    fig.tight_layout(w_pad=3)
    save(fig, 'fig8_structure_checks')


if __name__ == '__main__':
    policy_panels('original', 'fig1_original', '기존 요청열 · 순서 유지: Q는 LRU보다 크게 낮지만, 비용·빈도 규칙(주황)과는 같거나 조금 높다')
    policy_panels('phase', 'fig2_phase_shift', '구간 전환 요청열 · 순서 유지: 요청 비율이 같아지면 Q가 모든 기준선보다 낮다')
    when_map()
    workload_structure()
    gamma_effect()
    history_effect()
    rl_algorithms()
    structure_checks()
    print('Wrote figures to', OUT)
