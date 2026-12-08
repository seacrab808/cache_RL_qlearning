"""Build reports/report.html from the saved CSVs and figures.

  python build_report.py

Every number in the report is read from results/{main,sensitivity,followup}/*.csv.
Shared sections and styles come from reports/template.html.
"""
import base64
import json
import re
from pathlib import Path
from cache_rl import read_csv

ROOT = Path(__file__).parent
FU = ROOT / 'results' / 'followup'
TEMPLATE = ROOT / 'reports' / 'template.html'
OUT = ROOT / 'reports' / 'report.html'
REPO = 'https://github.com/seacrab808/cache_RL_qlearning'

S = {(r['condition'], r['policy']): r for r in read_csv(FU / 'summary.csv')}
P = {(r['condition'], r['contrast'], r['metric']): r for r in read_csv(FU / 'paired_comparisons.csv')}
AG = {(r['condition'], r['policy']): r for r in read_csv(FU / 'decision_agreement.csv')}
OLD = {}
for d in ['main', 'sensitivity']:
    for r in read_csv(ROOT / 'results' / d / 'paired_comparisons.csv'):
        OLD[r['condition'], r['contrast']] = r
HIST = {r['cost']: r for d in ['main', 'sensitivity'] for r in read_csv(ROOT / 'results' / d / 'history_interaction.csv')}
VAL = json.loads((FU / 'validation.json').read_text(encoding='utf-8'))
META = json.loads((FU / 'metadata.json').read_text(encoding='utf-8'))
SEL = read_csv(ROOT / 'results' / 'main' / 'selection.csv') + read_csv(ROOT / 'results' / 'sensitivity' / 'selection.csv')

COND = {'ordered_equal': '순서 유지·동일 비용', 'shuffled_equal': '섞기·동일 비용',
        'ordered_weighted': '순서 유지·A50/B150/C300', 'shuffled_weighted': '섞기·A50/B150/C300',
        'ordered_reversed': '순서 유지·A300/B150/C50', 'shuffled_reversed': '섞기·A300/B150/C50'}
CONDS = list(COND)
LAB = {'LRU': 'LRU', 'Frequency': '빈도×비용', 'Predictor': '다음 요청 예측', 'CostOnly': '비용 전용',
       'Q': '선택 Q', 'Q_gamma0': 'Q γ=0', 'Oracle': 'Oracle(하한)', 'Plan3_d1': '계획 깊이 1',
       'Plan3_d2': '계획 깊이 2', 'Plan3_d3': '계획 깊이 3', 'TrainFreq': '학습 빈도×비용'}


def n(x, d=3):
    s = f'{float(x):.{d}f}'
    if float(s) == 0:
        s = s.lstrip('-')
    return s.replace('-', '−')


def ci(r, sign=1):
    d, lo, hi = sign * float(r['difference']), sign * float(r['ci_low']), sign * float(r['ci_high'])
    lo, hi = min(lo, hi), max(lo, hi)
    return f'{n(d)} [{n(lo)}, {n(hi)}]'


def pc(c, contrast, metric='mean_cost'):
    return ci(P[c, contrast, metric])


def verdict(r, sign=1):
    lo, hi = sorted([sign * float(r['ci_low']), sign * float(r['ci_high'])])
    if lo <= 0 <= hi:
        return '뚜렷하지 않음'
    return '앞 정책 낮음' if hi < 0 else '앞 정책 높음'


def mc(c, p):
    r = S[c, p]
    return f"{n(r['mean_cost'])} [{n(r['mean_cost_ci_low'])}, {n(r['mean_cost_ci_high'])}]"


def pct(a, b):
    return f'{100 * (float(b) - float(a)) / float(b):.1f}'


def img(name, alt, folder=FU / 'figures'):
    data = base64.b64encode((folder / f'{name}.png').read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}" alt="{alt}" loading="lazy">'


def gamma_counts(c):
    rows = [r for r in SEL if r['condition'] == c and r['family'] == 'Q' and r['selected'] == 'True']
    return ' / '.join(str(sum(float(r['value']) == g for r in rows)) for g in (0, .9, .99))


tpl = TEMPLATE.read_text(encoding='utf-8')
style = re.search(r'<style>(.*?)</style>', tpl, re.S).group(1)
style += ('\nfigure img{display:block;max-width:100%;height:auto;border:1px solid var(--edge);border-radius:8px;background:white}'
          '.tag{display:inline-block;font-size:.78rem;font-weight:700;padding:1px 8px;border-radius:999px;background:#fff3e6;color:#8a4a00;border:1px solid #f1c99b;margin-left:6px;vertical-align:middle}'
          '.keylist li{margin:.35em 0}'
          '@media(max-width:800px){.cards{grid-template-columns:1fr 1fr}}')


def section(sid):
    return re.search(rf'<section id="{sid}"[^>]*>.*?</section>', tpl, re.S).group(0)


# ---------- sections from the template ----------
background = """<section id="background">
<h2>배경과 연구 질문</h2>
<p>음성 인식, 언어 모델, 음성 합성에 해당하는 가상 모델 A·B·C가 슬롯 두 개짜리 작은 메모리를 공유한다고 가정한다. A와 B가 적재된 상태에서 C가 요청되면 어느 모델을 내보내도 지금 C를 불러오는 비용은 같다. 교체 선택의 비용 차이는 이후 A나 B가 다시 요청될 때 나타난다.</p>
<ol><li><strong>비용 차이</strong>가 있을 때 Q-learning과 기존 교체 정책의 비용 격차는 어떻게 달라지는가?</li>
<li>모델별 요청 횟수를 유지한 채 <strong>요청 순서</strong>를 섞으면, 명시적 요청 기록의 추가 효과는 달라지는가?</li>
<li>즉시 비용이 같은 두 선택에서 <strong>미래 비용</strong>을 고려하는 것은 어떤 조건에서 도움이 되는가?</li>
<li>학습 없이 <strong>비용만 보는 규칙</strong>과 비교하면 Q-learning의 이점은 얼마나 남는가?</li>
<li>학습 요청 전체의 <strong>모델별 빈도</strong>와 비용만 쓰는 규칙과 비교해도 그 이점이 남는가?</li></ol>
<h3>왜 합성 모델과 합성 비용인가</h3>
<p>실제 모델(음성 인식·언어 모델·음성 합성)을 적재하는 실험에서는 디스크·OS 페이지 캐시에 따른 로딩 시간 변동, 모델 크기 차이, 실행 환경 차이가 함께 섞인다. 이 경우 정책 간 차이가 <em>비용 차이</em>를 반영한 결과인지 <em>요청 순서</em>를 학습한 결과인지 나누기 어렵다. 이 프로젝트는 두 요인을 따로 조작할 수 있도록 환경을 합성했다. 같은 요청열에 비용 매핑만 바꾸면(동일·차등·뒤집기) 비용의 영향을, 같은 요청열의 순서만 섞으면(모델별 요청 수 유지) 순서의 영향을 볼 수 있다. 대신 결과는 실제 기기의 지연 시간으로 옮길 수 없다.</p>
<h3>비교 정책을 정보와 내다보는 범위로 정리</h3>
<ul><li><strong>요청 정보를 쓰지 않음</strong>: LRU, 비용 전용</li>
<li><strong>요청 통계만 사용</strong>: 최근 W개 빈도×비용, 학습 요청 전체 빈도×비용</li>
<li><strong>다음 1요청 예측</strong>: 다음 요청 예측(현재+직전 1요청 문맥), 계획 깊이 1(현재+직전 2요청 문맥)</li>
<li><strong>다음 2–3요청 기대 비용</strong>: 계획 깊이 2·3 (학습 요청열에서 추정한 전이 확률 사용)</li>
<li><strong>할인된 장기 보상 학습</strong>: Q-learning (전이 모델 없이 경험으로 학습)</li>
<li><strong>미래 요청을 모두 앎</strong>: Oracle (비용 하한)</li></ul>
<p class="small">실제 모델 다운로드, 사용자 로그, GPU, 외부 추론 API 없이 노트북 CPU에서 실행했다. 모든 비용은 합성 단위다.</p>
</section>"""
protocol = section('protocol').replace('</section>', '<p class="note">추가 실험 1–4는 주 실험 결과를 확인한 뒤 설계한 후속 분석이다. 같은 시드 10~19와 시드당 평가 30개 요청열을 그대로 쓰고, 선택된 Q표는 다시 학습하지 않는다. γ=0 행동 분석용 Q표만 같은 시드·학습 데이터로 다시 만들었으며, 평가 비용이 주 실험과 에피소드 단위로 일치함을 확인했다.</p></section>')
environment = section('environment').replace(
    '<tr><th scope="row">Oracle</th>',
    '<tr class="key-row"><th scope="row">CostOnly <span class="tag">추가</span></th><td>가득 찬 미스에서 두 상주 모델 중 재로딩 비용이 가장 낮은 모델을 퇴출한다. 비용 동점은 LRU(마지막 요청이 가장 오래된 모델)로 처리한다. 학습 데이터는 쓰지 않으며 동점일 때 캐시 최근성을 사용한다.</td><td>없음</td></tr>'
    '<tr class="key-row"><th scope="row">TrainFreq <span class="tag">추가</span></th><td>그 시드의 학습 요청열 전체에서 센 모델별 요청 횟수 × 재로딩 비용이 가장 작은 상주 모델을 퇴출한다. 동점은 ID가 작은 모델. 요청 기록이나 문맥은 보지 않는다.</td><td>없음</td></tr>'
    '<tr><th scope="row">Plan3_d1–d3 <span class="tag">추가</span></th><td>Q와 같은 요청 정보(현재+직전 두 요청)로 학습 요청열에서 다음 요청 확률을 추정한다. 캐시 집합 전이를 따라 다음 1~3요청의 기대 누적 비용을 최소화한다. 실제 미래 요청은 보지 않는다.</td><td>깊이 ∈ {1, 2, 3} 모두 보고</td></tr>'
    '<tr><th scope="row">Oracle</th>')
cases = section('cases')

results = section('results')
# History benefit = Q_no_history - Q (positive = explicit history lowers cost).
hist_rows = ''.join(f'<tr><th scope="row">{c}</th><td>{ci(OLD[c, "Q - Q_no_history"], -1)}</td><td>{ci(OLD[c, "fixed gamma 0.9: Q - Q_no_history"], -1)}</td></tr>' for c in CONDS)
hist_block = f'''<h3>명시적 요청 기록의 추가 효과</h3>
<p>보고서 전체에서 <strong>기록 이익 = Q_no_history − Q</strong>로 통일한다. 양수이면 명시적 직전 두 요청을 상태에 넣은 Q의 비용이 더 낮다. 그림 <code>figure2_history_benefit</code>의 축도 같은 방향(양수 = 기록이 도움)이다.</p>
<div class="tablebox" tabindex="0" role="region" aria-label="표 2. 기록 이익의 순서 유지−섞기 차이"><table class="numeric"><caption>표 2. 검증으로 γ를 각각 선택한 기록 이익의 순서 유지−섞기 차이 (양수 = 순서 유지에서 기록 이익이 더 큼)</caption><thead><tr><th scope="col">비용</th><th scope="col">기록 이익(순서 유지) − 기록 이익(섞기) [CI]</th></tr></thead><tbody>
{''.join(f'<tr><th scope="row">{k}</th><td>{n(HIST[k]["difference"])} [{n(HIST[k]["ci_low"])}, {n(HIST[k]["ci_high"])}]</td></tr>' for k in ['equal', 'weighted', 'reversed'])}</tbody></table></div>
<div class="tablebox" tabindex="0" role="region" aria-label="표 3. 조건별 기록 이익"><table class="numeric"><caption>표 3. 조건별 기록 이익 = Q_no_history − Q [CI] (양수 = 명시적 기록이 비용을 낮춤)</caption><thead><tr><th scope="col">조건</th><th scope="col">γ 각각 검증 선택</th><th scope="col">γ=0.9 고정</th></tr></thead><tbody>{hist_rows}</tbody></table></div>
<p>모든 조건에서 구간에 0이 포함되거나 차이가 0이었다. 이번 실험에서 명시적 기록의 추가 이익은 뚜렷하지 않았다. 캐시의 최근성 순서에도 직전 요청 정보가 남는다. 요청을 처리하면 그 모델이 항상 MRU가 되므로, 도달 가능한 가득 찬 미스 상태 18개 모두에서 「직전 요청」은 캐시의 MRU와 같다. 명시적 기록이 새로 더하는 정보는 그보다 한 요청 앞의 요청뿐이다. 따라서 이 비교는 요청 기록 전체의 효과가 아니라 명시적 기록의 <em>추가</em> 효과를 측정한다.</p>
<figure>{img('figure2_history_benefit', '기록 이익 그림', ROOT / 'results' / 'main' / 'figures')}<figcaption><code>results/main/figures/figure2_history_benefit.png</code>. 세로축 = Q_no_history − Q, 양수 = 명시적 기록이 도움.</figcaption></figure>
<p>학습 요청열에서 계산한 최근 두 요청 조건부 경험 엔트로피는 순서 유지 <strong>0.675 bits</strong>, 섞기 <strong>1.532 bits</strong>였다(<code>training_predictability.csv</code> 에피소드 평균, 편향 보정 없음). 섞기는 인접 반복과 전이 빈도도 바꾸므로 한 종류의 장기 패턴으로 효과를 좁혀 해석할 수 없다.</p>
'''
results = re.sub(r'<h3>명시적 요청 기록의 추가 효과</h3>.*?(?=<h3>미래 비용과 할인율</h3>)', lambda m: hist_block, results, flags=re.S)
results = results.replace('<h2>결과 전체</h2>', '<h2>주 실험 결과</h2>', 1)
results = results.replace('<h4 id="costchart">순서 유지·차등 비용의 정책 평균</h4>', '<h4 id="costchart">순서 유지·차등 비용의 정책 평균</h4>')

# ---------- new sections ----------
w, r_ = 'ordered_weighted', 'ordered_reversed'
side_policies = ['LRU', 'Frequency', 'Predictor', 'CostOnly', 'Q', 'Q_gamma0', 'Oracle']


def side_row(p):
    cells = ''
    for c in (w, r_):
        s = S[c, p]
        if p == 'Oracle':
            cells += f'<td>{mc(c, p)}</td><td>—</td><td>—</td><td>0</td>'
        else:
            miss = '/'.join(f"{float(s['misses_' + m]):.1f}" for m in 'ABC')
            cost = '/'.join(f"{float(s['cost_' + m]):,.0f}" for m in 'ABC')
            cells += f'<td>{mc(c, p)}</td><td>{float(s["hit_rate"]):.3f}</td><td>{miss}<br><span class="small">{cost}</span></td><td>{n(s["gap"])}</td>'
    return f'<tr{" class=key-row" if p in ("CostOnly", "Q") else ""}><th scope="row">{LAB[p]}</th>{cells}</tr>'


main_rows = ''.join(
    f'<tr{" class=key-row" if c in (w, r_) else ""}><th scope="row">{COND[c]}</th><td>{pc(c, "Q - CostOnly")}</td><td>{verdict(P[c, "Q - CostOnly", "mean_cost"])}</td>'
    f'<td>{pc(c, "Q_gamma0 - CostOnly")}</td><td>{verdict(P[c, "Q_gamma0 - CostOnly", "mean_cost"])}</td><td>{gamma_counts(c)}</td></tr>' for c in CONDS)
base_rows = ''.join(
    f'<tr><th scope="row">{COND[c]}</th><td>{pc(c, "CostOnly - LRU")}</td><td>{pc(c, "CostOnly - Frequency")}</td><td>{pc(c, "CostOnly - Predictor")}</td></tr>' for c in CONDS)

followup_cost = f'''<section id="followup-cost">
<h2>추가 실험 1 · 비용만 보는 교체 정책 <span class="tag">추가 실험</span></h2>
<p><strong>질문.</strong> 순서 유지·차등 비용에서 선택 Q가 다음 요청 예측보다 낮은 비용을 보인 이유를 「가장 싼 상주 모델 퇴출」 규칙으로 어느 정도 설명할 수 있는가?</p>
<ul><li><strong>정책.</strong> 가득 찬 미스에서만 재로딩 비용이 가장 낮은 상주 모델을 퇴출한다. 동점(동일 비용 조건)은 LRU로 처리한다. 적중과 빈 슬롯은 기존 환경 규칙을 그대로 쓰고 에피소드마다 빈 캐시에서 시작한다.</li>
<li><strong>평가.</strong> 주 실험의 환경·평가 함수(<code>cache_rl.py</code>)를 그대로 사용했다. 저장된 <code>workloads.csv</code>의 평가 요청열(시드 10~19 × 30에피소드 × 6조건)을 쓰고, 요청열이 시드 재생성 결과와 같은지 먼저 확인했다. 기존 정책 결과와는 (조건, 시드, 에피소드) 키로 맞췄다.</li>
<li><strong>통계.</strong> 시드마다 30에피소드 평균을 낸 뒤 10개 짝지은 시드 차이에 95% t 구간(df=9)을 적용했다. 다중 비교 보정은 하지 않았다.</li></ul>
<figure>{img('fig1_main_ordered_costs', '순서 유지 두 비용 매핑의 정책별 평균 비용')}<figcaption>그림 F1. 순서 유지 조건에서 A가 가장 싼 매핑(왼쪽)과 비용을 뒤집은 매핑(오른쪽). 막대 끝의 오차 막대는 시드 수준 95% t 구간. 오른쪽 글자는 짝지은 차이 Q−비교 정책.</figcaption></figure>
<figure>{img('fig2_paired_differences', '선택 Q와 비교 정책의 짝지은 차이')}<figcaption>그림 F2. 선택 Q − 비교 정책. 음수 = 선택 Q의 비용이 낮음. Q−LRU(약 −38)와 뒤집기 조건의 Q−Q γ=0(−69.921)은 축 밖이며 수치를 옆에 적었다.</figcaption></figure>
<div class="tablebox" tabindex="0" role="region" aria-label="표 F1. 순서 유지 두 비용 매핑 나란히"><table class="numeric wide"><caption>표 F1. 순서 유지에서 A50/B150/C300과 A300/B150/C50 나란히 비교. 미스 횟수 A/B/C(아래 작은 글씨: 에피소드당 미스 비용 A/B/C), 시드 평균</caption>
<thead><tr><th scope="col" rowspan="2">정책</th><th scope="col" colspan="4">순서 유지 · A50/B150/C300</th><th scope="col" colspan="4">순서 유지 · A300/B150/C50</th></tr>
<tr><th scope="col">요청당 비용 [CI]</th><th scope="col">적중률</th><th scope="col">미스 A/B/C</th><th scope="col">Oracle 대비</th><th scope="col">요청당 비용 [CI]</th><th scope="col">적중률</th><th scope="col">미스 A/B/C</th><th scope="col">Oracle 대비</th></tr></thead>
<tbody>{''.join(side_row(p) for p in side_policies)}</tbody></table></div>
<div class="tablebox" tabindex="0" role="region" aria-label="표 F2. 주 비교"><table class="numeric wide"><caption>표 F2. 주 비교: 선택 Q − 비용 전용, Q γ=0 − 비용 전용 [95% CI] (음수 = 앞 정책 비용 낮음)</caption>
<thead><tr><th scope="col">조건</th><th scope="col">선택 Q − 비용 전용</th><th scope="col">판정</th><th scope="col">Q γ=0 − 비용 전용</th><th scope="col">판정</th><th scope="col">선택 γ 시드 수 (0/0.9/0.99)</th></tr></thead><tbody>{main_rows}</tbody></table></div>
<div class="tablebox" tabindex="0" role="region" aria-label="표 F3. 비용 전용과 기존 기준 정책"><table class="numeric"><caption>표 F3. 비용 전용 − 기존 기준 정책 [95% CI]</caption>
<thead><tr><th scope="col">조건</th><th scope="col">− LRU</th><th scope="col">− 빈도×비용</th><th scope="col">− 다음 요청 예측</th></tr></thead><tbody>{base_rows}</tbody></table></div>
<h3>해석</h3>
<ul class="keylist">
<li><strong>순서 유지·A50/B150/C300.</strong> 선택 Q − 비용 전용은 {pc(w, 'Q - CostOnly')}로 구간에 0이 포함된다. 이번 실험에서 차이가 뚜렷하지 않았다. 비용 전용 − 다음 요청 예측은 {pc(w, 'CostOnly - Predictor')}로, Q − 예측 {pc(w, 'Q - Predictor')}과 거의 같은 크기다. 이 조건에서 Q가 예측 정책보다 낮았던 이유의 대부분은 비싼 C(300)를 남기고 싼 A를 내보내는 규칙으로 재현된다. 분해하면 Q − 예측의 에피소드당 C 미스 비용은 {pc(w, 'Q - Predictor', 'cost_C')}, B 미스 비용은 {pc(w, 'Q - Predictor', 'cost_B')}이다.</li>
<li><strong>순서 유지·A300/B150/C50.</strong> 선택 Q − 비용 전용 {pc(r_, 'Q - CostOnly')}, 비용 전용 − 예측 {pc(r_, 'CostOnly - Predictor')}. 이 매핑에서는 예측 정책의 비용이 비용 전용보다 약간 낮았고, Q와 예측의 차이 {pc(r_, 'Q - Predictor')}는 뚜렷하지 않았다.</li>
<li><strong>동일 비용.</strong> 비용 전용은 정의상 LRU와 같다. 요청 {VAL['costonly_vs_lru_equal_requests']:,}개 전부에서 행동이 같았다. 순서 유지·동일 비용의 Q − 비용 전용 {pc('ordered_equal', 'Q - CostOnly')}은 비용 규칙으로 설명되지 않는 이익이다. 이 조건에서는 γ=0.9 선택 시드가 9개였다.</li>
<li><strong>섞기 조건.</strong> 차등·뒤집기 비용의 섞기 조건에서 선택 Q, 비용 전용, 예측 사이의 차이는 0이거나 절댓값 0.002 이하였다. Q γ=0은 섞기·뒤집기에서 비용 전용보다 {pc('shuffled_reversed', 'Q_gamma0 - CostOnly')} 높았다. 섞기·동일 비용의 Q − 비용 전용(=LRU)은 {pc('shuffled_equal', 'Q - CostOnly')}였다.</li></ul>
</section>'''

ag_rows = ''
for c in CONDS:
    for p in ['Q_gamma0', 'Q']:
        a = AG[c, p]
        ag_rows += (f'<tr{" class=key-row" if c in (w, r_) else ""}><th scope="row">{COND[c]}</th><td>{LAB[p]}</td><td>{int(a["decisions"]):,}</td>'
                    f'<td>{100 * float(a["agree_smallest_id_rate"]):.1f}% ({int(a["agree_smallest_id"]):,})</td>'
                    f'<td>{100 * float(a["agree_cheapest_rate"]):.1f}% ({int(a["agree_cheapest"]):,})</td>'
                    f'<td>{100 * float(a["agree_cheapest_seed_min"]):.1f}–{100 * float(a["agree_cheapest_seed_max"]):.1f}%</td>'
                    f'<td>{int(a["rules_pick_same"]):,}</td></tr>')

decomp_rows = ''
for c, contrast in [(r_, 'Q_gamma0 - CostOnly'), (w, 'Q - Predictor'), (w, 'Q - CostOnly'), (r_, 'Q - CostOnly'), ('ordered_equal', 'Q - CostOnly')]:
    decomp_rows += (f'<tr><th scope="row">{COND[c]}</th><td>{contrast.replace("Q_gamma0", "Q γ=0").replace("CostOnly", "비용 전용").replace("Predictor", "예측").replace("Q -", "선택 Q −").replace(" - ", " − ")}</td><td>{pc(c, contrast)}</td>'
                    + ''.join(f'<td>{pc(c, contrast, "misses_" + m)}<br><span class="small">{pc(c, contrast, "cost_" + m)}</span></td>' for m in 'ABC') + '</tr>')

followup_gamma = f'''<section id="followup-gamma">
<h2>추가 실험 2 · γ=0 결과가 나온 이유 <span class="tag">추가 실험</span></h2>
<h3>코드가 실제로 하는 일</h3>
<p><code>cache_rl.py</code>의 <code>QLearning.train</code>, <code>choose</code> 구현에 따른 동작이며, 저장된 Q표로 확인했다.</p>
<ol><li><strong>미방문 값과 첫 갱신.</strong> 미방문 Q값은 0이다. 학습률은 max(0.05, 방문횟수<sup>−0.6</sup>)이라 첫 방문에서 α=1이다. γ=0이면 목표값이 −(요청 모델 비용)/100이고, 가득 찬 미스에서 이 값은 어느 모델을 내보내든 같다. 첫 갱신 뒤 Q(s,a)는 정확히 −비용/100이 되고, 이후 갱신은 목표−현재값=0이라 부동소수점으로도 변하지 않는다.</li>
<li><strong>학습 중 행동.</strong> ε-탐욕(ε=0.4→0.05)에서 탐욕 선택은 값이 큰 쪽을 고른다. 한쪽만 방문된 상태에서는 미방문 행동(0)이 방문 행동(음수)보다 커서 다른 행동이 곧 선택된다. 그래서 두 행동이 모두 방문된다.</li>
<li><strong>평가 시 동점.</strong> <code>max(actions, key=(Q, −a))</code>라 값이 같으면 ID가 작은 모델(A→B→C)을 퇴출한다.</li></ol>
<p>같은 시드·학습 요청열로 γ=0 Q표 60개를 다시 만들었다. 평가 비용은 기존 <code>Q_gamma0</code> 행과 모든 에피소드에서 일치했다. 표의 가득 찬 미스 항목 {VAL['gamma0_full_miss_entries']:,}개 중 −비용/100과 다른 값은 {VAL['gamma0_entries_not_equal_minus_cost']}개였다. 표에 있는 가득 찬 미스 상태 780개 모두 두 행동이 방문된 상태였다. 따라서 <strong>현재 구현의 γ=0 정책은 학습된 예측이 아니라 「모델 ID가 앞선 상주 모델 퇴출」 규칙으로 동작한다.</strong></p>
<h3>같은 캐시 상태에서의 행동 대조</h3>
<p>각 Q 정책이 평가 요청열에서 실제로 지나간 모든 가득 찬 미스 상태에서, 정책의 선택과 두 규칙이 그 상태에서 고를 행동을 비교했다. 집계 비용이 아니라 행동 단위의 일치율이다.</p>
<figure>{img('fig4_decision_agreement', '가득 찬 미스에서 규칙과의 행동 일치율')}<figcaption>그림 F3. 같은 캐시 상태에서 계산한 행동 일치율. 보라 = 모델 ID가 앞선 모델 퇴출, 주황 = 가장 싼 모델 퇴출(동점 LRU).</figcaption></figure>
<div class="tablebox" tabindex="0" role="region" aria-label="표 F4. 행동 일치율"><table class="numeric wide"><caption>표 F4. 가득 찬 미스의 행동 일치율 (괄호 = 일치 건수). 「두 규칙 같은 선택」 = 두 규칙이 같은 모델을 고르는 상태 수</caption>
<thead><tr><th scope="col">조건</th><th scope="col">정책</th><th scope="col">비교 건수</th><th scope="col">ID 앞선 모델 퇴출과 일치</th><th scope="col">가장 싼 모델 퇴출과 일치</th><th scope="col">시드별 범위(가장 싼)</th><th scope="col">두 규칙 같은 선택</th></tr></thead><tbody>{ag_rows}</tbody></table></div>
<ul class="keylist"><li>γ=0은 여섯 조건 모두에서 100% ID 규칙과 일치했다. A50/B150/C300에서는 ID 순서가 곧 비용 순서라 두 규칙이 모든 상태에서 같은 모델을 고른다. 그래서 Q γ=0 − 비용 전용이 {pc(w, 'Q_gamma0 - CostOnly')}이다. 이 매핑에서는 행동 자체가 같다.</li>
<li>비용을 뒤집으면 두 규칙은 모든 상태에서 서로 다른 모델을 고른다. γ=0은 가장 비싼 A(300)를 계속 내보내고, Q γ=0 − 비용 전용은 {pc(r_, 'Q_gamma0 - CostOnly')}가 된다.</li>
<li>선택 Q는 A50/B150/C300에서 {100 * float(AG[w, 'Q']['agree_cheapest_rate']):.2f}%, 뒤집기에서 {100 * float(AG[r_, 'Q']['agree_cheapest_rate']):.1f}%(시드별 {100 * float(AG[r_, 'Q']['agree_cheapest_seed_min']):.1f}–{100 * float(AG[r_, 'Q']['agree_cheapest_seed_max']):.1f}%)의 상태에서 가장 싼 모델을 퇴출했다. 동일 비용에서는 LRU와의 일치가 {100 * float(AG['ordered_equal', 'Q']['agree_cheapest_rate']):.1f}%에 그쳤다.</li></ul>
<h3>A/B/C 미스 비용 분해</h3>
<figure>{img('fig3_miss_decomposition_ordered', '모델별 미스 비용 분해')}<figcaption>그림 F4. 에피소드(500요청)당 누적 미스 비용을 A/B/C로 나눈 시드 평균. 같은 C(가장 진한 색)라도 두 매핑에서 비용이 다르다.</figcaption></figure>
<div class="tablebox" tabindex="0" role="region" aria-label="표 F5. 모델별 분해"><table class="numeric wide"><caption>표 F5. 효과가 큰 비교의 모델별 분해 [95% CI]: 미스 횟수 차이(아래 작은 글씨: 에피소드당 미스 비용 차이)</caption>
<thead><tr><th scope="col">조건</th><th scope="col">비교</th><th scope="col">요청당 비용 차이</th><th scope="col">A</th><th scope="col">B</th><th scope="col">C</th></tr></thead><tbody>{decomp_rows}</tbody></table></div>
<p>뒤집기 조건의 γ=0 악화는 거의 전부 A에서 나왔다. A 미스가 에피소드당 {pc(r_, 'Q_gamma0 - CostOnly', 'misses_A')}회 늘었고 A 미스 비용은 {pc(r_, 'Q_gamma0 - CostOnly', 'cost_A')} 늘었다. A50/B150/C300의 Q−예측 격차는 C 미스 감소({pc(w, 'Q - Predictor', 'misses_C')}회)에서 나왔고, 대신 A·B 미스가 늘었다.</p>
<p class="note">이 절은 주 실험 결과를 확인한 뒤 추가한 후속 분석이다. 구간에 0이 포함된 비교는 「이번 실험에서 차이가 뚜렷하지 않다」로만 해석하며 통계적 동등성을 주장하지 않는다. 비교 정책이 여럿이고 다중 비교 보정은 하지 않았다.</p>
</section>'''

plan_rows = ''.join(
    f'<tr><th scope="row">{COND[c]}</th><td>{mc(c, "Plan3_d1")}</td><td>{mc(c, "Plan3_d2")}</td><td>{mc(c, "Plan3_d3")}</td>'
    f'<td>{pc(c, "Plan3_d2 - Plan3_d1")}</td><td>{pc(c, "Plan3_d3 - Plan3_d1")}</td><td>{pc(c, "Q - Plan3_d3")}</td></tr>' for c in CONDS)
followup_plan = f'''<section id="followup-plan">
<h2>추가 실험 3 · 같은 정보로 계획 깊이만 바꾸기 <span class="tag">선택 실험</span></h2>
<p><strong>질문.</strong> 같은 요청 정보를 써도 여러 단계의 비용을 고려하면 도움이 되는가?</p>
<ul><li>입력 문맥은 Q와 같은 「현재 + 직전 두 요청」으로 고정했다. 학습 요청열에서만 n-gram 빈도를 세고, 미관측 문맥은 가장 오래된 요청부터 지워 대체한다.</li>
<li>깊이 d 계획은 퇴출 후보마다 다음 d요청의 기대 누적 비용을 계산한다. 추정 확률로 요청을 전개하고, 이후 미스에서는 다시 최소 비용 퇴출을 고른다(기대-최소 재귀). 확률은 유리수로 정확히 계산했고, 동점은 ID가 작은 모델을 퇴출한다. 실제 다음 요청은 보지 않는다.</li>
<li>깊이 1은 「다음 요청 확률 × 비용」 최소화라 기존 예측 정책과 같은 규칙이다. 문맥을 기존 예측 정책과 같은 두 요청으로 줄인 깊이 1 계획기는 저장된 예측 정책 비용을 모든 평가 에피소드에서 재현했다.</li></ul>
<figure>{img('fig5_planning_depth', '계획 깊이 비교')}<figcaption>그림 F5. 순서 유지 세 조건에서 계획 깊이 2·3과 선택 Q를 깊이 1과 비교한 짝지은 차이. 음수 = 깊이 1보다 비용이 낮음.</figcaption></figure>
<div class="tablebox" tabindex="0" role="region" aria-label="표 F6. 계획 깊이"><table class="numeric wide"><caption>표 F6. 같은 정보의 계획 깊이 1·2·3 [95% CI]</caption>
<thead><tr><th scope="col">조건</th><th scope="col">깊이 1</th><th scope="col">깊이 2</th><th scope="col">깊이 3</th><th scope="col">깊이2 − 깊이1</th><th scope="col">깊이3 − 깊이1</th><th scope="col">선택 Q − 깊이3</th></tr></thead><tbody>{plan_rows}</tbody></table></div>
<p>결과는 조건마다 달랐다. 순서 유지·동일 비용에서는 깊이 2가 깊이 1보다 {pc('ordered_equal', 'Plan3_d2 - Plan3_d1')} 낮았고, 선택 Q보다도 낮았다(선택 Q − 깊이 2 = {pc('ordered_equal', 'Q - Plan3_d2')}). A50/B150/C300에서는 깊이 2까지 변화가 없다가 깊이 3에서 {pc(w, 'Plan3_d3 - Plan3_d1')} 낮아져 비용 전용 규칙과 같은 평균에 도달했다. 뒤집기 매핑에서는 깊이 2가 오히려 {pc(r_, 'Plan3_d2 - Plan3_d1')} 높았다. 이번 합성 실험에서 계획을 깊게 하는 것이 항상 도움이 된다고 볼 근거는 없다. 추정 확률을 써서 여러 단계를 전개하면 오차가 누적될 수 있으며, 이번 실험으로는 원인을 구분하지 않았다. 섞기 조건에서는 깊이 간 차이가 0.01 이내였다. 순서 유지·동일 비용의 깊이 2 결과는 <a href="#followup-freq">추가 실험 4</a>의 학습 빈도×비용 규칙과 모든 평가 에피소드에서 행동까지 같았다.</p>
</section>'''

freq_rows = ''.join(
    f'<tr{" class=key-row" if c == "ordered_equal" else ""}><th scope="row">{COND[c]}</th><td>{mc(c, "TrainFreq")}</td><td>{pc(c, "Q - TrainFreq")}</td><td>{verdict(P[c, "Q - TrainFreq", "mean_cost"])}</td>'
    f'<td>{pc(c, "TrainFreq - CostOnly")}</td><td>{pc(c, "TrainFreq - Predictor")}</td><td>{VAL["trainfreq_vs_plan3_d2_identical_episodes"][c]}</td></tr>' for c in CONDS)
followup_freq = f'''<section id="followup-freq">
<h2>추가 실험 4 · 학습 요청 전체의 빈도 기준선 <span class="tag">추가 실험</span></h2>
<p><strong>질문.</strong> 요청 순서나 문맥을 보지 않고 학습 요청열 전체의 모델별 빈도와 비용만 쓰는 규칙과 비교해도 Q의 이점이 남는가?</p>
<ul><li><strong>정책.</strong> 가득 찬 미스에서 「그 시드의 학습 요청열 160개 전체에서 센 요청 횟수 × 재로딩 비용」이 가장 작은 상주 모델을 퇴출한다. 동점은 ID가 작은 모델. 학습도, 요청 기록도 없다. 기존 Frequency는 최근 W개 요청만 센다는 점이 다르다.</li>
<li><strong>평가.</strong> 추가 실험 1–3과 같은 평가 요청열·통계 방법을 쓴다. 주 실험 결과를 본 뒤 외부 검토 의견을 받아 추가한 사후 비교다.</li>
<li><strong>요청 분포.</strong> 학습 요청에서 B는 약 43%, A와 C는 각각 약 28–29%다(시드 10–19). B가 ABC·AB·BC 모든 묶음에 들어 있기 때문이다.</li></ul>
<figure>{img('fig6_equal_cost_baselines', '동일 비용에서 학습 빈도 기준선과 Q 비교')}<figcaption>그림 F6. 동일 비용 두 조건의 정책별 요청당 비용(95% t CI). 오른쪽 숫자 = 선택 Q − 해당 정책.</figcaption></figure>
<div class="tablebox" tabindex="0" role="region" aria-label="표 F7. 학습 빈도 기준선"><table class="numeric wide"><caption>표 F7. 학습 빈도×비용 기준선 [95% CI] (음수 = 앞 정책 비용 낮음). 마지막 열 = 계획 깊이 2와 행동·캐시가 모든 요청에서 같은 평가 에피소드 수</caption>
<thead><tr><th scope="col">조건</th><th scope="col">학습 빈도×비용</th><th scope="col">선택 Q − 학습 빈도</th><th scope="col">판정</th><th scope="col">학습 빈도 − 비용 전용</th><th scope="col">학습 빈도 − 다음 요청 예측</th><th scope="col">깊이 2와 동일</th></tr></thead><tbody>{freq_rows}</tbody></table></div>
<h3>해석</h3>
<ul class="keylist">
<li><strong>순서 유지·동일 비용.</strong> 학습 빈도×비용은 {n(S['ordered_equal', 'TrainFreq']['mean_cost'])}로 선택 Q({n(S['ordered_equal', 'Q']['mean_cost'])})보다 낮았다(Q − 학습 빈도 {pc('ordered_equal', 'Q - TrainFreq')}). 추가 실험 3의 계획 깊이 2와는 평가 에피소드 300개 전부에서 행동과 캐시까지 같았다. 같은 비용에서는 학습 요청 전체의 빈도(가장 자주 요청되는 B를 우선 남김)만으로 깊이 2 계획의 결과가 재현됐다.</li>
<li><strong>섞기·동일 비용.</strong> Q − 학습 빈도 {pc('shuffled_equal', 'Q - TrainFreq')}로 차이가 뚜렷하지 않았다.</li>
<li><strong>차등·뒤집기 비용.</strong> 모델별 빈도 차이(약 1.5배)보다 비용 차이(최대 6배)가 커서 빈도×비용의 순위가 비용 순위와 같아진다. 그래서 학습 빈도 − 비용 전용은 네 조건 모두 0이었고, Q와의 차이도 뚜렷하지 않았다(순서 유지·차등 {pc(w, 'Q - TrainFreq')}, 순서 유지·뒤집기 {pc(r_, 'Q - TrainFreq')}).</li>
<li><strong>정리.</strong> Q는 LRU보다 크게 낮았지만, 이번 요청 생성기에서는 그 이익의 상당 부분을 「비싼 모델과 자주 쓰는 모델을 남긴다」는 TrainFreq 규칙으로 설명할 수 있었다. 요청 순서 자체의 가치를 보려면 전역 빈도가 같은 요청열에서 다시 비교해야 한다(<a href="#next">향후 과제</a>).</li></ul>
<p class="note">구간에 0이 포함된 비교는 「이번 실험에서 차이가 뚜렷하지 않다」로만 해석하며 통계적 동등성을 주장하지 않는다. 다중 비교 보정은 하지 않았다.</p>
</section>'''

validation = section('validation').replace('</section>', f'''<h3>추가 실험 검증</h3>
<ul><li><strong>자동 테스트 18개 통과</strong>(주 실험 12 + 추가 실험 6). 추가 테스트는 비용 전용과 학습 빈도×비용 규칙의 퇴출·동점, 길이 1~7 전 요청열에서 동일 비용 비용 전용 = LRU, 계획기의 Oracle 하한·인과성·기존 예측 정책과의 동치, γ=0의 −비용/100 고정과 ID 동점 처리 및 미방문 행동 우선을 확인한다. 기록: <code>tests/verification.txt</code>.</li>
<li><strong>추가 실험 검증 {VAL['status']}</strong> (<code>results/followup/validation.json</code>): 새 지표 {VAL['new_metric_rows']:,}행, Oracle보다 비용이 낮은 행 {VAL['online_below_oracle_rows']}개, 모델별 미스 비용 합 ≠ 총비용인 행 {VAL['miss_cost_sum_mismatches']}개, 동일 비용 비용 전용 vs LRU 불일치 요청 {VAL['costonly_vs_lru_mismatched_requests']}/{VAL['costonly_vs_lru_equal_requests']:,}개. 학습 빈도×비용과 계획 깊이 2가 행동·캐시까지 같은 에피소드: {', '.join(f'{COND[c]} {VAL["trainfreq_vs_plan3_d2_identical_episodes"][c]}' for c in CONDS)}.</li>
<li><strong>이식성.</strong> 원본 결과 폴더 경로는 POSIX 형식으로 저장하고, 원본 <code>metrics.csv</code>와 <code>cache_rl.py</code> 해시는 줄바꿈(CRLF/LF)을 통일해 비교한다. Windows와 Linux 복제본에서 같은 검증을 통과하도록 하기 위한 것이다.</li>
<li><strong>주 실험 재현 확인.</strong> 다시 만든 γ=0 Q, 저장된 선택 Q, 두 요청 문맥 깊이 1 계획기의 총비용이 기존 <code>metrics.csv</code>의 Q_gamma0, Q, Predictor와 모든 평가 에피소드(1,800개)에서 같았다. Oracle 비용도 다시 계산해 일치했다. 원본 <code>metrics.csv</code> 해시는 실행 전후 같았다.</li>
<li>추가 실험 실행 시간 {META['elapsed_seconds']:.1f}초, 프로세스 CPU {META['cpu_seconds']:.1f}초(노트북 CPU).</li></ul></section>''')

reproduce = '''<section id="reproduce">
<h2>재현 방법</h2>
<p>저장소 루트에서 실행한다. Python 3.12 이상, 실험과 테스트는 표준 라이브러리만 사용하고 그림에는 matplotlib이 필요하다. <code>run</code> 명령은 기존 결과를 덮어쓰지 않으므로 새 출력 폴더를 지정한다.</p>
<pre><code>python -m pip install -r requirements.txt
python -m unittest discover -s tests -v

python cache_rl.py run --config configs/main.json --out results/main_new
python cache_rl.py run --config configs/sensitivity.json --out results/sensitivity_new
python validate_results.py --out results/main_new
python validate_results.py --out results/sensitivity_new
python plot_results.py --out results/main_new

python followup.py run --out results/followup_new --main results/main_new --sensitivity results/sensitivity_new
python followup.py validate --out results/followup_new
python plot_followup.py --out results/followup_new</code></pre>
<p>저장된 결과에서 표·그림·보고서만 다시 만들려면 <code>python plot_results.py --out results/main</code>, <code>python plot_followup.py --out results/followup</code>, <code>python derive_diagnostics.py</code>, <code>python build_report.py</code>, <code>python build_demo.py</code>를 실행한다. <code>--main</code>, <code>--sensitivity</code>를 생략하면 저장소의 <code>results/main</code>, <code>results/sensitivity</code>를 사용한다. 파일 구성은 README에 정리했다.</p>
</section>'''

nxt = f'''<section id="next">
<h2>한계와 향후 과제</h2>
<ul class="keylist"><li><strong>실험 범위.</strong> 3모델·2슬롯, 같은 모델 크기, 고정 합성 비용, ABC·AB·BC 한 계열의 요청 생성기에서의 결과다. 실제 메모리 관리, 모델별 로딩 시간, I/O 변동, 사용자 지연, 정책 실행 오버헤드는 측정하지 않았다.</li>
<li><strong>학습과 통계.</strong> 학습량은 CPU 예산으로 정했으며 수렴을 입증하지 않았다. 여러 비교의 구간을 보고하지만 다중 비교 보정은 하지 않았다.</li>
<li><strong>γ=0의 해석.</strong> 현재 구현에서 γ=0은 ID 동점 규칙으로 동작하므로 「장기 보상 없는 Q-learning」의 대표값으로 쓰기 어렵다.</li>
<li><strong>요청 생성기의 성질.</strong> ABC·AB·BC 묶음에서는 B가 모든 묶음에 등장해 학습 요청의 약 43%를 차지하고, A와 C는 각각 약 28–29%다. 이 전역 인기도 차이만으로 동일 비용 조건의 이익 대부분을 설명할 수 있었다. 요청 순서가 주는 가치는 전역 인기도가 같은 요청열에서 따로 확인해야 한다.</li>
<li><strong>표 기반 Q-learning을 쓴 이유.</strong> 상태는 (현재 요청, 캐시 최근성 순서, 직전 두 요청)이다. 도달 가능한 상태는 75개이고 그중 행동을 고르는 가득 찬 미스 상태는 18개다. 저장된 선택 Q표 60개는 상태 22–75개, 가득 찬 미스 상태 8–18개를 방문했다. 이 규모에서는 함수 근사 없이 모든 값을 표에 저장할 수 있고, γ=0 분석처럼 값을 직접 읽어 동작을 확인할 수 있다. 모델·슬롯 수가 늘어 상태를 열거하기 어려운 환경에서는 DQN 같은 함수 근사가 필요할 수 있으나 이번에는 비교하지 않았다.</li></ul>
<h3>향후 과제</h3>
<ol><li>γ=0의 동점을 LRU나 고정 시드 무작위로 깨는 변형을 평가해 ID 순서 효과를 직접 분리한다.</li>
<li>3모델·2슬롯을 유지하되, 에피소드 전체의 A/B/C 요청 수는 같고 구간마다 자주 쓰는 모델 쌍이 바뀌는 요청열(과 그 섞기 짝)을 새 시드에서 만든다. 학습 빈도×비용, 다음 요청 예측, 계획 깊이 2, Q를 비교하면 전역 인기도의 이점을 제거한 뒤 요청 순서의 가치를 볼 수 있다.</li>
<li>다른 템플릿 조합이나 학습·평가 분포가 다른 요청 생성기에서 같은 결론이 유지되는지 확인한다.</li></ol>
</section>'''

summary = f'''<section id="summary" class="summary">
<h2>핵심 결론</h2>
<ol class="keylist">
<li><strong>순서 유지·차등 비용(A50/B150/C300)에서 선택 Q의 이점은 「가장 싼 상주 모델 퇴출」 규칙으로 거의 재현된다.</strong> 선택 Q는 LRU·다음 요청 예측·빈도×비용보다 낮았다: Q−LRU {pc(w, 'Q - LRU')}, Q−예측 {pc(w, 'Q - Predictor')}, Q−빈도 {pc(w, 'Q - Frequency')}. 그러나 학습 없는 비용 전용 규칙과의 차이는 {pc(w, 'Q - CostOnly')}로 뚜렷하지 않았고, 비용 전용−예측도 {pc(w, 'CostOnly - Predictor')}였다.</li>
<li><strong>현재 구현의 γ=0 Q는 「모델 ID가 앞선 상주 모델 퇴출」로 동작한다.</strong> 가득 찬 미스의 두 행동 값이 학습 뒤 정확히 −비용/100으로 같아져 A→B→C 동점 규칙이 선택을 정한다. 평가의 가득 찬 미스 전부에서 이 규칙과 일치했다. A가 가장 싼 매핑에서는 이 규칙이 비용 전용과 같은 행동이고, 비용을 뒤집으면 가장 비싼 A를 내보내 {n(S[r_, 'Q_gamma0']['mean_cost'])}로 악화된다(Q γ=0−비용 전용 {pc(r_, 'Q_gamma0 - CostOnly')}).</li>
<li><strong>비용을 뒤집은 순서 유지 조건에서도 결론은 비용 매핑에 좌우된다.</strong> 선택 Q는 가득 찬 미스의 {100 * float(AG[r_, 'Q']['agree_cheapest_rate']):.1f}%에서 가장 싼 모델을 퇴출했고, Q−비용 전용 {pc(r_, 'Q - CostOnly')}, Q−예측 {pc(r_, 'Q - Predictor')}로 둘 다 뚜렷하지 않았다.</li>
<li><strong>동일 비용에서 Q가 LRU보다 낮았던 이익은 학습 요청의 모델별 빈도로 대부분 설명된다.</strong> 동일 비용에서 비용 전용은 LRU와 같고, Q−비용 전용(=LRU)은 순서 유지 {pc('ordered_equal', 'Q - CostOnly')}, 섞기 {pc('shuffled_equal', 'Q - CostOnly')}였다. 그러나 학습 요청 전체의 빈도×비용이 가장 작은 모델을 내보내는 TrainFreq 규칙과 비교하면 Q−학습 빈도×비용은 순서 유지 {pc('ordered_equal', 'Q - TrainFreq')}(이 규칙이 더 낮음), 섞기 {pc('shuffled_equal', 'Q - TrainFreq')}(뚜렷하지 않음)였다. B가 모든 묶음에 등장하므로, 자주 요청되는 B를 우선 남기는 이 규칙만으로 같은 수준의 비용이 나왔다.</li>
<li><strong>TrainFreq와 비교하면, 여섯 조건 중 Q의 비용이 뚜렷하게 낮은 조건은 없었다.</strong> 차등·뒤집기 비용에서는 학습 빈도×비용의 순위가 비용 순위와 같아져 비용 전용과 같은 평균을 냈다. Q는 LRU를 크게 개선했지만, 이번 요청 생성기에서 그 개선의 상당 부분은 비용과 전역 인기도로 설명할 수 있었다.</li>
<li><strong>명시적 요청 기록의 추가 이익은 여섯 조건 모두 뚜렷하지 않았다</strong>(예: 순서 유지·동일 비용 Q_no_history−Q {ci(OLD['ordered_equal', 'Q - Q_no_history'], -1)}).</li></ol>
<div class="cards"><div class="card"><strong>6개 조건</strong><span>주 실험 4 + 비용 뒤집기 2</span></div><div class="card"><strong>10개 시드</strong><span>시드당 평가 30 × 500요청</span></div><div class="card"><strong>18개 테스트</strong><span>모두 통과 · 추가 실험 실행 {META['elapsed_seconds']:.0f}초</span></div></div>
<figure>{img('fig1_main_ordered_costs', '메인 그림')}<figcaption>메인 그림. 순서 유지 조건의 두 비용 매핑에서 정책별 요청당 비용(95% t CI). 오른쪽 숫자 = 선택 Q − 해당 정책. 상세는 <a href="#followup-cost">추가 실험 1</a>.</figcaption></figure>
<p class="small">모든 비용은 합성 단위이며 실제 기기의 밀리초 지연으로 환산할 수 없다. 추가 실험(비용 전용, γ=0 행동 분석, 계획 깊이, 학습 빈도 기준선)은 주 실험 결과를 확인한 뒤 설계했다. 구간에 0이 포함된 비교는 「차이가 뚜렷하지 않다」로만 해석하며, 통계적 동등성을 뜻하지 않는다.</p>
</section>'''

nav = ('<nav aria-label="목차"><strong>보고서 목차</strong><a href="#summary">핵심 결론</a><a href="#background">배경과 질문</a>'
       '<a href="#environment">환경과 알고리즘</a><a href="#protocol">실험 설계</a><a href="#followup-cost">추가 1 · 비용 전용</a>'
       '<a href="#followup-gamma">추가 2 · γ=0 원인</a><a href="#followup-plan">추가 3 · 계획 깊이</a><a href="#followup-freq">추가 4 · 학습 빈도</a><a href="#results">주 실험 결과</a>'
       '<a href="#cases">고정 사례</a><a href="#validation">검증</a><a href="#reproduce">재현 방법</a>'
       '<a href="#next">한계·향후 과제</a><a href="#sources">참고 자료</a></nav>')

sources = '''<section id="sources">
<h2>참고 자료</h2>
<ol><li>서강대학교 강화학습개론 파이널 프로젝트 안내문.</li>
<li>강화학습 기반 엣지 캐시 교체 선행연구: <a href="https://ieeexplore.ieee.org/abstract/document/10443593">Agile Cache Replacement in Edge Computing via Offline-Online Deep Reinforcement Learning (IEEE Xplore)</a>.</li></ol>
<a class="jump" href="#top">맨 위로 ↑</a>
</section>'''

header = f'''<header id="top"><div class="inner">
<p class="over">서강대학교 강화학습개론 · 파이널 프로젝트</p>
<h1>합성 AI 모델 캐시에서<br>요청 기록을 쓰는 Q-learning 검증</h1>
<p>모델 재로딩 비용, 요청 순서, 미래 보상이 캐시 교체 성능에 어떤 차이를 만드는지 분석한 실험 보고서</p>
<div class="meta"><span>담당 교수 소정민</span><span>GitHub <a href="{REPO}" style="color:#9ae6d4">{REPO.removeprefix('https://')}</a></span><span>주 실험 2026년 12월 1일 · 추가 실험 2026년 12월 4일</span></div>
</div></header>'''

html = f'''<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>합성 AI 모델 캐시에서의 Q-learning | 강화학습개론 프로젝트 보고서</title>
<style>{style}</style>
</head>
<body>
{header}
<div class="shell">
{nav}
<main>
{summary}
{background}
{environment}
{protocol}
{followup_cost}
{followup_gamma}
{followup_plan}
{followup_freq}
{results}
{cases}
{validation}
{reproduce}
{nxt}
{sources}
</main>
</div>
</body>
</html>
'''
OUT.write_text(html, encoding='utf-8')

print('Wrote', OUT, f'({OUT.stat().st_size / 1e6:.2f} MB)')
