"""Build reports/report.html from the saved CSVs and figures.

  python build_report.py

Every number in the report is read from results/*/*.csv.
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
PH = ROOT / 'results' / 'phase_shift'
PS = {(r['condition'], r['policy']): r for r in read_csv(PH / 'summary.csv')}
PP = {(r['condition'], r['contrast']): r for r in read_csv(PH / 'paired_comparisons.csv')}
PVAL = json.loads((PH / 'validation.json').read_text(encoding='utf-8'))
PMETA = json.loads((PH / 'metadata.json').read_text(encoding='utf-8'))
PSEL = read_csv(PH / 'selection.csv')
RL = ROOT / 'results' / 'rl_variants'
RS = {(r['generator'], r['condition'], r['rule'], r['gamma']): r for r in read_csv(RL / 'summary.csv')}
RP = {(r['generator'], r['condition'], r['contrast'], r['gamma']): r for r in read_csv(RL / 'paired_comparisons.csv')}
RMETA = json.loads((RL / 'metadata.json').read_text(encoding='utf-8'))
SC = ROOT / 'results' / 'structure_checks'
C1 = {(r['condition'], r['policy']): r for r in read_csv(SC / 'part1_summary.csv')}
C1P = {(r['condition'], r['contrast']): r for r in read_csv(SC / 'part1_paired.csv')}
C2 = {(r['variant'], r['policy']): r for r in read_csv(SC / 'part2_summary.csv')}
C2P = {(r['variant'], r['contrast']): r for r in read_csv(SC / 'part2_paired.csv')}
CB = {r['policy']: r for r in read_csv(SC / 'boundary_accuracy.csv')}
CH = read_csv(SC / 'part4_holm.csv')
CSEL = read_csv(SC / 'part2_selection.csv')
CMETA = json.loads((SC / 'metadata.json').read_text(encoding='utf-8'))
FIG = ROOT / 'figures'
TESTS = len(re.findall(r'\.\.\. ok', (ROOT / 'tests' / 'verification.txt').read_text(encoding='utf-8')))

COND = {'ordered_equal': '순서 유지·동일 비용', 'shuffled_equal': '섞기·동일 비용',
        'ordered_weighted': '순서 유지·A50/B150/C300', 'shuffled_weighted': '섞기·A50/B150/C300',
        'ordered_reversed': '순서 유지·A300/B150/C50', 'shuffled_reversed': '섞기·A300/B150/C50'}
CONDS = list(COND)
LAB = {'LRU': 'LRU', 'Frequency': '빈도×비용', 'Predictor': '다음 요청 예측', 'CostOnly': '비용 전용',
       'Q': '선택 Q', 'Q_gamma0': 'Q γ=0', 'Oracle': 'Oracle(하한)', 'Plan3_d1': '계획 깊이 1',
       'Plan3_d2': '계획 깊이 2', 'Plan3_d3': '계획 깊이 3', 'TrainFreq': '학습 빈도×비용', 'Q_no_history': '기록 제거 Q'}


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
style += '''
:root{--ink:#1d1d1f;--muted:#6e6e73;--paper:#f5f5f7;--edge:#e5e5ea;--accent:#007aff;--soft:#eef5ff;--navy:#1d1d1f}
body{font:16px/1.7 -apple-system,BlinkMacSystemFont,"SF Pro Text","Pretendard","Apple SD Gothic Neo","Malgun Gothic",system-ui,sans-serif;-webkit-font-smoothing:antialiased}
a{color:#0066cc}a:focus-visible,summary:focus-visible{outline-color:#007aff}
header{background:linear-gradient(180deg,#fff 0%,#f5f5f7 100%);color:var(--ink);border-bottom:0;padding:88px 24px 36px;text-align:center}
header .inner{max-width:940px}header p{color:var(--muted);margin-inline:auto;font-size:1.12rem;max-width:60ch}
header .over{color:#007aff;font-size:.9rem}h1{font-weight:700;letter-spacing:-.045em;line-height:1.12}
.meta{justify-content:center;color:var(--muted);gap:8px;margin-top:22px}.meta span{background:#fff;border-radius:999px;padding:6px 15px;box-shadow:0 0 0 1px var(--edge)}.meta a{text-decoration:none}
nav{background:rgba(255,255,255,.76);-webkit-backdrop-filter:saturate(180%) blur(20px);backdrop-filter:saturate(180%) blur(20px);border:0;border-radius:18px;box-shadow:0 1px 2px rgba(0,0,0,.04),0 8px 24px rgba(0,0,0,.06);padding:14px 10px}
nav a{border-radius:10px;padding:7px 10px}nav a:hover{background:rgba(0,122,255,.1);color:#007aff}
section{border:0;border-radius:22px;box-shadow:0 1px 2px rgba(0,0,0,.04),0 10px 30px rgba(0,0,0,.05);padding:clamp(20px,3.2vw,36px);margin-bottom:22px}
.summary{background:#fff}h2{font-weight:700;letter-spacing:-.03em}
.claim{font-size:clamp(1.2rem,2.4vw,1.55rem);font-weight:700;letter-spacing:-.03em;line-height:1.42;margin:4px 0 20px}
.takeaways{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin:0 0 8px}
.take{background:#f5f5f7;border-radius:18px;padding:18px 20px;display:flex;flex-direction:column;gap:2px}.take .k{font-size:.82rem;font-weight:600;color:var(--muted)}
.take .big{font-size:2.3rem;font-weight:700;letter-spacing:-.03em;line-height:1.2;color:#ff9500;font-variant-numeric:tabular-nums}.take.blue .big{color:#007aff}.take b{font-size:1rem}.take span:last-child{font-size:.9rem;color:#424245}
.note{background:#f5f5f7;border-left:0;border-radius:14px;color:#424245}.callout{background:#eef5ff;border-left:0;border-radius:14px}
.cards{gap:12px}.card{border:0;background:#f5f5f7;border-radius:16px;padding:16px 18px}.card strong{color:#1d1d1f;font-size:1.5rem;letter-spacing:-.02em}
.tablebox{border:0;box-shadow:0 0 0 1px var(--edge);border-radius:14px}caption{background:#fafafc}thead th{background:#f5f5f7;color:#3a3a3c;font-weight:600}
th,td{border-bottom:1px solid #f0f0f3;padding:10px 12px}.key-row>*{background:#eef5ff}
pre{background:#1d1d1f;border-radius:14px}.equation{background:#f5f5f7;border-radius:12px}
.flow span{background:#f5f5f7;border:0;border-radius:999px;padding:6px 14px}.tag{background:#eef5ff;color:#0066cc;border:0}
figure img{border:0;border-radius:16px;box-shadow:0 0 0 1px var(--edge)}
.bar i{background:#aeaeb2;border-radius:6px}.bar.q i{background:#007aff}.bar.oracle i{background:#1d1d1f}
.status,summary{color:#0066cc}details{border-radius:14px}
@media(max-width:800px){.takeaways{grid-template-columns:1fr}header{padding:52px 16px 24px}}
@media print{header{text-align:left;padding:0 0 12px}section{box-shadow:none}.meta span{box-shadow:none;padding:0}}'''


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
<li>학습 요청 전체의 <strong>모델별 빈도</strong>와 비용만 쓰는 규칙과 비교해도 그 이점이 남는가?</li>
<li>모델별 요청 비율을 같게 만들어 <strong>순서에만 정보가 있는 요청열</strong>에서는 Q-learning이 규칙보다 나은가?</li>
<li>부트스트랩 목표가 다른 <strong>SARSA·Expected SARSA</strong>로 바꾸면 결과가 달라지는가?</li></ol>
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
protocol = section('protocol').replace('</section>', '<p class="note">추가 실험 1–4는 주 실험 결과를 확인한 뒤 설계한 후속 분석이다. 같은 시드 10~19와 시드당 평가 30개 요청열을 그대로 쓰고, 선택된 Q표는 다시 학습하지 않는다. γ=0 행동 분석용 Q표만 같은 시드·학습 데이터로 다시 만들었으며, 평가 비용이 주 실험과 에피소드 단위로 일치함을 확인했다. 추가 실험 5는 새 요청 생성기와 새 시드 20~29로, 추가 실험 6은 두 생성기의 순서 유지 조건에서 같은 학습 데이터·탐험 시드로 실행했다. 두 실험의 설계는 실행 전에 <code>PROTOCOL.md</code>에 적었다.</p></section>')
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

PCONDS = ['ordered_equal', 'ordered_weighted', 'ordered_reversed', 'shuffled_equal', 'shuffled_weighted', 'shuffled_reversed']
PPOL = ['LRU', 'Frequency', 'CostOnly', 'TrainFreq', 'Predictor', 'Plan3_d2', 'Q_no_history', 'Q', 'Oracle']
PBASE = ['LRU', 'Frequency', 'CostOnly', 'TrainFreq', 'Predictor', 'Plan3_d2', 'Q_no_history']


def pm(c, p):
    r = PS[c, p]
    return f"{n(r['mean_cost'])} [{n(r['ci_low'])}, {n(r['ci_high'])}]"


def pd_(c, b):
    return ci(PP[c, f'Q - {b}'])


def pgamma(c):
    rows = [r for r in PSEL if r['condition'] == c and r['family'] == 'Q' and r['selected'] == 'True']
    return ' / '.join(str(sum(float(r['value']) == g for r in rows)) for g in (0, .9, .99))


def best_baseline(c):
    """Lowest-cost learning-free baseline of a phase-shift condition (first in PPOL order on ties)."""
    return min(PBASE[:6], key=lambda p: round(float(PS[c, p]['mean_cost']), 9))


phase_cost_rows = ''.join(
    f'<tr{" class=key-row" if p == "Q" else ""}><th scope="row">{LAB[p]}</th>' + ''.join(f'<td>{pm(c, p)}</td>' for c in PCONDS) + '</tr>' for p in PPOL)
phase_diff_rows = ''.join(
    f'<tr><th scope="row">선택 Q − {LAB[b]}</th>' + ''.join(f'<td>{pd_(c, b)}</td>' for c in PCONDS) + '</tr>' for b in PBASE)
phase_head = ''.join(f'<th scope="col">{COND[c].replace("·", "<br>")}</th>' for c in PCONDS)
pe, pw, pr = 'ordered_equal', 'ordered_weighted', 'ordered_reversed'
followup_phase = f'''<section id="followup-phase">
<h2>추가 실험 5 · 요청 비율이 같은 구간 전환 요청열 <span class="tag">추가 실험</span></h2>
<p><strong>질문.</strong> 추가 실험 4에서 빈도 규칙이 Q와 같거나 더 낮은 비용을 낸 것은 B의 요청 비율이 높았기 때문이다. 모델별 요청 비율을 같게 만들어 빈도 정보를 없애면, 요청 순서를 학습하는 Q의 가치가 드러나는가?</p>
<ul><li><strong>요청열.</strong> 500요청을 10요청 구간으로 나눈다. 한 구간은 모델 쌍 하나만 요청한다(두 모델 각 5회, 구간 안 순서는 무작위). 쌍은 AB→BC→CA로 순환하고 시작 쌍은 무작위다. 학습 요청에서 세 모델의 비율은 모두 33.3–33.4%다. 섞기 짝은 같은 요청을 무작위로 섞어 구간 구조만 없앤다.</li>
<li><strong>고정한 것.</strong> 3모델·2슬롯, 비용 세 매핑, 보상, 학습률·ε 일정, γ 후보와 검증 선택, 동점 규칙, 통계 방법은 주 실험과 같고 <code>cache_rl.py</code>는 고치지 않았다. 시드는 새로 20~29를 쓰고 시드당 학습 160 / 검증 12 / 평가 30에피소드다.</li>
<li><strong>사전 고정.</strong> 생성기·시드·정책·주 비교(Q − 학습 빈도×비용, Q − 비용 전용)는 실행 전에 <code>PROTOCOL.md</code>에 적었고, 한 번 실행한 결과를 그대로 보고한다.</li></ul>
<figure>{img('fig4_workloads', '두 요청 생성기의 모델별 요청 비율과 구간 전환 시 선택', FIG)}<figcaption>그림 P1. 왼쪽: 학습 요청의 모델별 비율. 기존 요청열은 B가 42.8%이고 구간 전환 요청열은 세 모델이 같다. 오른쪽: 구간 전환·순서 유지·동일 비용의 가득 찬 미스에서 새 구간의 모델 쌍을 남긴 비율.</figcaption></figure>
<figure>{img('fig2_phase_shift', '구간 전환 요청열의 정책별 비용', FIG)}<figcaption>그림 P2. 구간 전환·순서 유지 세 조건의 정책별 요청당 비용(95% t CI, 시드 10개). 오른쪽 글자는 선택 Q와의 짝지은 차이.</figcaption></figure>
<div class="tablebox" tabindex="0" role="region" aria-label="표 P1. 구간 전환 요청열의 정책별 비용"><table class="numeric wide"><caption>표 P1. 구간 전환 요청열의 요청당 비용 [95% CI]</caption>
<thead><tr><th scope="col">정책</th>{phase_head}</tr></thead><tbody>{phase_cost_rows}
<tr><th scope="row">선택 γ 시드 수 (0/0.9/0.99)</th>{''.join(f'<td>{pgamma(c)}</td>' for c in PCONDS)}</tr></tbody></table></div>
<div class="tablebox" tabindex="0" role="region" aria-label="표 P2. 구간 전환 요청열의 짝지은 차이"><table class="numeric wide"><caption>표 P2. 선택 Q − 비교 정책 [95% CI] (음수 = 선택 Q의 비용이 낮음)</caption>
<thead><tr><th scope="col">비교</th>{phase_head}</tr></thead><tbody>{phase_diff_rows}</tbody></table></div>
<h3>해석</h3>
<ul class="keylist">
<li><strong>순서 유지 세 조건 모두에서 선택 Q가 강화학습을 쓰지 않는 여섯 기준선 전부보다 낮았다.</strong> 가장 낮은 기준선과의 차이는 동일 비용 {pd_(pe, best_baseline(pe))}({LAB[best_baseline(pe)]} 대비), A50/B150/C300 {pd_(pw, best_baseline(pw))}({LAB[best_baseline(pw)]} 대비), A300/B150/C50 {pd_(pr, best_baseline(pr))}({LAB[best_baseline(pr)]} 대비)이고 세 구간 모두 0을 포함하지 않는다. 주 비교인 Q − 학습 빈도×비용은 {pd_(pe, 'TrainFreq')}, {pd_(pw, 'TrainFreq')}, {pd_(pr, 'TrainFreq')}, Q − 비용 전용은 {pd_(pe, 'CostOnly')}, {pd_(pw, 'CostOnly')}, {pd_(pr, 'CostOnly')}였다.</li>
<li><strong>동일 비용에서 Q는 Oracle에 가까웠다.</strong> 선택 Q {n(PS[pe, 'Q']['mean_cost'])}, Oracle {n(PS[pe, 'Oracle']['mean_cost'])}로 차이는 {n(PS[pe, 'Q']['gap'])}이다. 구간마다 한 번의 미스는 피할 수 없으므로 요청당 약 10이 하한이다.</li>
<li><strong>이유는 Q의 상태에 캐시 내용이 들어 있다는 점이다.</strong> 이 요청열에서 가득 찬 미스는 구간이 바뀔 때만 생긴다. 예를 들어 캐시가 {{A, B}}인데 C가 요청됐다면 새 구간은 BC이고 A를 내보내야 한다. Q표의 가득 찬 미스 상태는 (C 요청 | A·B 적재), (A 요청 | B·C 적재), (B 요청 | A·C 적재) 세 종류뿐이었고, 모든 정책에 같은 분모를 쓰도록 구간 경계마다 새 모델이 처음 요청된 직후의 캐시를 보면, 선택 Q는 경계 {int(CB['Q']['boundaries']):,}개 전부에서 새 구간의 쌍을 남겼고 LRU·다음 요청 예측·계획 깊이 2는 {100 * float(CB['LRU']['rate']):.1f}%였다. 예측과 계획 정책은 최근 요청만 보는데, 「A 다음 C」라는 문맥은 CA 구간 안에서도, AB→BC 전환에서도 나타나 둘을 구분하지 못한다.</li>
<li><strong>빈도·비용 규칙은 이 요청열에서 오히려 나빴다.</strong> 학습 빈도×비용은 세 모델의 횟수가 거의 같아 사실상 고정 순위로 퇴출하고, 동일 비용에서 {n(PS[pe, 'TrainFreq']['mean_cost'])}로 LRU({n(PS[pe, 'LRU']['mean_cost'])})보다 높았다. 차등·뒤집기 비용에서는 비용 전용과 같은 행동이 되어 가장 비싼 모델을 캐시에 고정하고, 나머지 구간에서 미스를 반복한다.</li>
<li><strong>순서를 섞으면 이점이 사라졌다.</strong> 섞기·차등·뒤집기에서는 Q, 비용 전용, 학습 빈도×비용, 예측, 계획 깊이 2의 비용이 모두 같았다. 섞기·동일 비용에서는 Q − LRU {pd_('shuffled_equal', 'LRU')}로 뚜렷하지 않았고, 계획 깊이 2가 Q보다 조금 낮았다(Q − 계획 깊이 2 {pd_('shuffled_equal', 'Plan3_d2')}).</li>
<li><strong>명시적 요청 기록.</strong> 순서 유지·A50/B150/C300에서 기록 제거 Q는 선택 Q보다 높았다(Q − 기록 제거 Q {pd_(pw, 'Q_no_history')}). 열두 조건 중 명시적 기록의 이익이 구간 밖으로 나온 것은 이 조건뿐이다. 동일 비용에서는 두 Q가 같은 비용을 냈다.</li></ul>
<p class="note">이 실험은 주 실험 결과를 본 뒤 빈도 정보를 없애려고 설계한 사후 실험이다. 다른 구간 길이, 무작위 전환, 캐시 내용을 쓰는 기준선, 다중 비교 보정은 <a href="#followup-checks">추가 점검 7</a>에서 사후로 확인했다.</p>
</section>'''

RULE = {'q': 'Q-learning', 'sarsa': 'SARSA', 'expected': 'Expected SARSA'}
RGEN = {'original': '기존 요청열', 'phase': '구간 전환 요청열'}
RCOST = {'equal': '동일 비용', 'weighted': 'A50/B150/C300', 'reversed': 'A300/B150/C50'}


def rm(g, c, rule, gamma='selected'):
    r = RS[g, c, rule, gamma]
    return f"{n(r['mean_cost'])} [{n(r['ci_low'])}, {n(r['ci_high'])}]"


rl_rows = ''.join(
    f'<tr><th scope="row">{RGEN[g]} · {RCOST[k]}</th>' + ''.join(f'<td>{rm(g, f"ordered_{k}", rule)}</td>' for rule in RULE)
    + ''.join(f'<td>{ci(RP[g, f"ordered_{k}", f"{rule} - q", "selected"])}</td>' for rule in ('sarsa', 'expected')) + '</tr>'
    for g in RGEN for k in RCOST)
rl_gamma_rows = ''.join(
    f'<tr><th scope="row">{RGEN[g]} · {RCOST[k]}</th>' + ''.join(f'<td>{n(RS[g, f"ordered_{k}", rule, gamma]["mean_cost"])}</td>' for rule in RULE for gamma in ('0', '0.9', '0.99')) + '</tr>'
    for g in RGEN for k in RCOST)
rl_unclear = sum(r['conclusion'] == 'unclear' for (g, c, k, gamma), r in RP.items() if gamma == 'selected')
rl_lower = [(g, c, k) for (g, c, k, gamma), r in RP.items() if gamma == 'selected' and r['conclusion'] == 'first_lower']
rl_higher = [(g, c, k) for (g, c, k, gamma), r in RP.items() if gamma == 'selected' and r['conclusion'] == 'first_higher']


def rl_list(items):
    return ', '.join(f'{RGEN[g]}·{RCOST[c.split("_")[1]]}의 {RULE[k.split(" - ")[0]]}({ci(RP[g, c, k, "selected"])})' for g, c, k in items) or '없음'


followup_rl = f'''<section id="followup-rl">
<h2>추가 실험 6 · RL 알고리즘 비교: Q-learning, SARSA, Expected SARSA <span class="tag">추가 실험</span></h2>
<p><strong>질문.</strong> 결과가 Q-learning이라는 알고리즘 선택에 좌우되는가? 같은 상태·학습 요청열·학습률·ε 일정·탐험 시드에서 부트스트랩 목표만 바꿔 비교했다.</p>
<ul><li><strong>Q-learning</strong> (off-policy): r + γ·max<sub>a′</sub> Q(s′, a′)</li>
<li><strong>SARSA</strong> (on-policy): r + γ·Q(s′, a′), a′는 다음 스텝에서 ε-탐욕으로 실제 선택한 행동</li>
<li><strong>Expected SARSA</strong>: r + γ·E<sub>π</sub>[Q(s′, a′)], π는 현재 ε-탐욕 정책</li>
<li>두 요청 생성기의 순서 유지 × 비용 세 매핑, 시드 10개씩. γ ∈ {{0, 0.9, 0.99}}는 알고리즘마다 검증 비용으로 따로 선택했다. 같은 코드의 Q-learning 규칙은 저장된 Q γ별 결과를 평가 에피소드 {RMETA['q_rule_episodes_equal_to_stored']:,}개 전부에서 재현했다.</li></ul>
<figure>{img('fig6_rl_algorithms', 'RL 알고리즘 비교', FIG)}<figcaption>그림 R1. 위: 검증으로 γ를 선택한 세 알고리즘의 평가 비용(95% t CI). 아래: 동일 비용·γ=0.9의 검증 곡선(시드 평균과 95% 구간).</figcaption></figure>
<div class="tablebox" tabindex="0" role="region" aria-label="표 R1. RL 알고리즘 비교"><table class="numeric wide"><caption>표 R1. γ를 검증으로 선택한 평가 비용 [95% CI]과 Q-learning과의 짝지은 차이 (음수 = 해당 알고리즘이 낮음)</caption>
<thead><tr><th scope="col">조건 (순서 유지)</th><th scope="col">Q-learning</th><th scope="col">SARSA</th><th scope="col">Expected SARSA</th><th scope="col">SARSA − Q</th><th scope="col">Expected SARSA − Q</th></tr></thead><tbody>{rl_rows}</tbody></table></div>
<div class="tablebox" tabindex="0" role="region" aria-label="표 R2. γ별 평가 비용"><table class="numeric wide"><caption>표 R2. γ별 평가 비용(시드 평균). 열 순서: 알고리즘마다 γ = 0 / 0.9 / 0.99</caption>
<thead><tr><th scope="col" rowspan="2">조건 (순서 유지)</th><th scope="col" colspan="3">Q-learning</th><th scope="col" colspan="3">SARSA</th><th scope="col" colspan="3">Expected SARSA</th></tr>
<tr>{'<th scope="col">0</th><th scope="col">0.9</th><th scope="col">0.99</th>' * 3}</tr></thead><tbody>{rl_gamma_rows}</tbody></table></div>
<h3>해석</h3>
<ul class="keylist">
<li>γ를 검증으로 선택한 12개 비교(6조건 × 2알고리즘) 중 {rl_unclear}개는 Q-learning과의 차이가 뚜렷하지 않았다. Q-learning보다 낮은 비교: {rl_list(rl_lower)}. 높은 비교: {rl_list(rl_higher)}.</li>
<li>γ=0에서는 세 알고리즘의 목표가 모두 즉시 보상뿐이라 같은 표를 학습한다. 표 R2의 γ=0 열이 알고리즘 간에 같은 것이 이를 보여 준다.</li>
<li>알고리즘보다 γ의 영향이 컸다. γ=0과 γ=0.9의 차이는 알고리즘 간 차이보다 훨씬 크다.</li></ul>
<p class="note">추가 실험 4·5 뒤에 설계한 사후 비교다. 비교 조건과 방법은 실행 전에 <code>PROTOCOL.md</code>에 적었다. 실행 시간 {RMETA['elapsed_seconds']:.0f}초. 다중 비교 보정은 하지 않았다.</p>
</section>'''

def c1(c, p):
    r = C1[c, p]
    return f"{n(r['mean_cost'])} [{n(r['ci_low'])}, {n(r['ci_high'])}]"


def c2(v, p):
    r = C2[v, p]
    return f"{n(r['mean_cost'])} [{n(r['ci_low'])}, {n(r['ci_high'])}]"


C2BASE = ['LRU', 'TrainFreq', 'Predictor', 'Plan3_d2']
CVAR = {'len4': '구간 길이 4', 'len20': '구간 길이 20', 'random_order': '구간 10 · 다음 쌍 무작위'}
CLAB = {'CachePredictor': 'Q와 같은 상태의 1단계 예측', 'PhaseRule': '순환을 아는 규칙'}


def c2best(v):
    return min(C2BASE, key=lambda p: round(float(C2[v, p]['mean_cost']), 9))


check1_rows = ''.join(
    f'<tr><th scope="row">{COND[c]}</th><td>{pm(c, best_baseline(c))} ({LAB[best_baseline(c)]})</td><td>{c1(c, "CachePredictor")}</td>'
    f'<td>{c1(c, "Q")}</td><td>{c1(c, "PhaseRule")}</td><td>{ci(C1P[c, "Q - CachePredictor"])}</td><td>{ci(C1P[c, "Q - PhaseRule"])}</td></tr>'
    for c in PCONDS[:3])
check2_rows = ''.join(
    f'<tr><th scope="row">{CVAR[v]}</th><td>{c2(v, c2best(v))} ({LAB[c2best(v)]})</td><td>{c2(v, "CachePredictor")}</td><td>{c2(v, "Q")}</td>'
    f'<td>{c2(v, "PhaseRule")}</td><td>{c2(v, "Oracle")}</td><td>{ci(C2P[v, f"Q - {c2best(v)}"])}</td></tr>' for v in CVAR)
boundary_rows = ''.join(
    f'<tr><th scope="row">{LAB.get(p, CLAB.get(p, p))}</th><td>{int(CB[p]["new_pair_held"]):,} / {int(CB[p]["boundaries"]):,}</td><td>{100 * float(CB[p]["rate"]):.1f}%</td></tr>'
    for p in ('LRU', 'Predictor', 'Plan3_d2', 'CachePredictor', 'PhaseRule', 'Q'))
holm_max = max(CH, key=lambda r: float(r['p_holm']))
holm_all = all(r['holm_significant'] == 'True' for r in CH)
cgamma = sum(r['selected'] == 'True' and float(r['gamma']) == .9 for r in CSEL)
csel = sum(r['selected'] == 'True' for r in CSEL)

followup_checks = f'''<section id="followup-checks">
<h2>추가 점검 7 · 구간 전환 이점은 어디서 오나 <span class="tag">사후 점검</span></h2>
<p><strong>질문.</strong> 추가 실험 5의 이점은 가치 학습에서 왔는가, Q가 보는 상태(캐시 내용)에서 왔는가? 구조를 아는 규칙으로는 같은 일을 할 수 없는가? 다른 구간 구조에서도 유지되는가? 결과를 본 뒤 추가한 점검이며 <code>PROTOCOL.md</code>에 실행 전 사양이 없다(<code>structure_checks.py</code>).</p>
<ul><li><strong>같은 상태의 1단계 예측.</strong> Q와 같은 상태·학습 요청열을 쓰되 가치 학습 없이, 그 상태 다음에 올 요청 횟수 × 비용이 가장 작은 상주 모델을 내보낸다. 통계는 무작위 퇴출로 학습 요청열을 돌며 모은다.</li>
<li><strong>순환을 아는 규칙.</strong> AB→BC→CA 순환을 미리 알려주고, 가득 찬 미스에서 다음 쌍 밖의 모델을 내보낸다. 학습하지 않는 사전 지식이다.</li>
<li><strong>구간 구조 변경.</strong> 동일 비용, 새 시드 30~39에서 구간 길이 4·20, 그리고 길이 10이지만 다음 쌍을 남은 두 쌍 중 무작위로 고르는 요청열. γ는 검증으로 선택한다.</li></ul>
<figure>{img('fig8_structure_checks', '사후 점검 결과', FIG)}<figcaption>그림 C1. Oracle보다 높은 요청당 비용. 왼쪽: 구간 전환·순서 유지 세 조건. 오른쪽: 동일 비용에서 구간 구조를 바꾼 요청열.</figcaption></figure>
<div class="tablebox" tabindex="0" role="region" aria-label="표 C1"><table class="numeric wide"><caption>표 C1. 구간 전환·순서 유지의 요청당 비용 [95% CI]과 짝지은 차이</caption>
<thead><tr><th scope="col">조건</th><th scope="col">가장 낮은 기존 기준선</th><th scope="col">같은 상태 1단계 예측</th><th scope="col">선택 Q</th><th scope="col">순환을 아는 규칙</th><th scope="col">Q − 예측</th><th scope="col">Q − 규칙</th></tr></thead><tbody>{check1_rows}</tbody></table></div>
<div class="tablebox" tabindex="0" role="region" aria-label="표 C2"><table class="numeric wide"><caption>표 C2. 구간 구조를 바꾼 요청열(동일 비용, 시드 30~39)의 요청당 비용 [95% CI]</caption>
<thead><tr><th scope="col">요청열</th><th scope="col">가장 낮은 기존 기준선</th><th scope="col">같은 상태 1단계 예측</th><th scope="col">선택 Q</th><th scope="col">순환을 아는 규칙</th><th scope="col">Oracle</th><th scope="col">Q − 가장 낮은 기존 기준선</th></tr></thead><tbody>{check2_rows}</tbody></table></div>
<div class="tablebox" tabindex="0" role="region" aria-label="표 C3"><table class="numeric"><caption>표 C3. 구간 경계에서 새 쌍을 남긴 비율 (구간 전환·순서 유지·동일 비용, 공통 분모)</caption>
<thead><tr><th scope="col">정책</th><th scope="col">새 쌍 유지 / 경계</th><th scope="col">비율</th></tr></thead><tbody>{boundary_rows}</tbody></table></div>
<h3>해석</h3>
<ul class="keylist">
<li><strong>상태 정보만으로는 Q의 이점이 다 설명되지 않았다.</strong> 같은 상태를 보는 1단계 예측과 비교하면 Q − 예측은 동일 비용 {ci(C1P[pe, 'Q - CachePredictor'])}, A300/B150/C50 {ci(C1P[pr, 'Q - CachePredictor'])}였다. A50/B150/C300에서는 {ci(C1P[pw, 'Q - CachePredictor'])}로 차이가 뚜렷하지 않았다. 이 비교는 예측기 하나에 대한 것이며, 캐시 내용을 쓰는 다단계 계획기는 만들지 않았다.</li>
<li><strong>순환을 아는 규칙은 Q와 같거나 더 낮았다.</strong> 동일 비용에서는 둘 다 {n(C1[pe, 'Q']['mean_cost'])}였고, 비용이 다르면 Q − 규칙이 {ci(C1P[pw, 'Q - PhaseRule'])}, {ci(C1P[pr, 'Q - PhaseRule'])}였다. 따라서 Q의 가치는 규칙보다 낫다는 데 있지 않고, <strong>순환 구조를 알려주지 않아도 학습 데이터에서 같은 행동을 찾아냈다</strong>는 데 있다.</li>
<li><strong>이점은 다음 구간을 예측할 수 있을 때만 나타났다.</strong> 구간 길이 4와 20에서도 Q는 가장 낮은 기존 기준선보다 낮았다({ci(C2P['len4', f'Q - {c2best("len4")}'])}, {ci(C2P['len20', f'Q - {c2best("len20")}'])}). 다음 쌍이 무작위이면 Q는 LRU와 같은 {n(C2['random_order', 'Q']['mean_cost'])}였고, 순환을 가정한 규칙은 {n(C2['random_order', 'PhaseRule']['mean_cost'])}로 나빠졌다. γ는 {csel}회 중 {cgamma}회 0.9가 선택됐다.</li>
<li><strong>다중 비교.</strong> 추가 실험 5의 순서 유지 비교 18개(Q − 기준선 6개 × 비용 3개)에 Holm 보정을 적용하면 보정 p값이 {'모두 0.05 미만이었다' if holm_all else '일부 0.05 이상이었다'}. 가장 큰 값은 {COND[holm_max['condition']]}의 선택 Q − {LAB[holm_max['contrast'].split(' - ')[1]]}({float(holm_max['p_holm']):.3f})다.</li></ul>
<p class="note">주 실험과 추가 실험 5의 결과를 본 뒤 추가한 사후 점검이다. 저장된 구간 전환 Q표를 다시 평가한 비용은 저장된 결과와 같았다. 실행 시간 {CMETA['elapsed_seconds']:.0f}초.</p>
</section>'''

validation = section('validation').replace('</section>', f'''<h3>추가 실험 검증</h3>
<ul><li><strong>자동 테스트 {TESTS}개 통과.</strong> 추가 테스트는 구간 전환 생성기(구간·순환·요청 비율·분할 재현성), 세 부트스트랩 규칙(Q 규칙이 원본 학습기와 같은 표를 만드는지, γ=0에서 세 규칙이 같은지), 사후 점검(순환 규칙의 퇴출, 경계 정확도의 공통 분모, 무작위 순서 생성기), 비용 전용과 학습 빈도×비용 규칙의 퇴출·동점, 길이 1~7 전 요청열에서 동일 비용 비용 전용 = LRU, 계획기의 Oracle 하한·인과성·기존 예측 정책과의 동치, γ=0의 −비용/100 고정과 ID 동점 처리 및 미방문 행동 우선을 확인한다. 기록: <code>tests/verification.txt</code>.</li>
<li><strong>추가 실험 검증 {VAL['status']}</strong> (<code>results/followup/validation.json</code>): 새 지표 {VAL['new_metric_rows']:,}행, Oracle보다 비용이 낮은 행 {VAL['online_below_oracle_rows']}개, 모델별 미스 비용 합 ≠ 총비용인 행 {VAL['miss_cost_sum_mismatches']}개, 동일 비용 비용 전용 vs LRU 불일치 요청 {VAL['costonly_vs_lru_mismatched_requests']}/{VAL['costonly_vs_lru_equal_requests']:,}개. 학습 빈도×비용과 계획 깊이 2가 행동·캐시까지 같은 에피소드: {', '.join(f'{COND[c]} {VAL["trainfreq_vs_plan3_d2_identical_episodes"][c]}' for c in CONDS)}.</li>
<li><strong>이식성.</strong> 원본 결과 폴더 경로는 POSIX 형식으로 저장하고, 원본 <code>metrics.csv</code>와 <code>cache_rl.py</code> 해시는 줄바꿈(CRLF/LF)을 통일해 비교한다. Windows와 Linux 복제본에서 같은 검증을 통과하도록 하기 위한 것이다.</li>
<li><strong>주 실험 재현 확인.</strong> 다시 만든 γ=0 Q, 저장된 선택 Q, 두 요청 문맥 깊이 1 계획기의 총비용이 기존 <code>metrics.csv</code>의 Q_gamma0, Q, Predictor와 모든 평가 에피소드(1,800개)에서 같았다. Oracle 비용도 다시 계산해 일치했다. 원본 <code>metrics.csv</code> 해시는 실행 전후 같았다.</li>
<li><strong>구간 전환 실험 검증 {PVAL['status']}</strong> (<code>results/phase_shift/validation.json</code>): 요청열 {PVAL['workloads_regenerated']:,}쌍을 시드에서 다시 만들어 저장본과 비교, 분할 간 중복 {PVAL['split_overlaps']}개, 저장된 Q표 재생 {PVAL['q_table_replays']:,}에피소드 일치, Oracle보다 비용이 낮은 행 {PVAL['online_below_oracle_rows']}개, 미스 비용 합 불일치 {PVAL['miss_cost_sum_mismatches']}개.</li>
<li><strong>알고리즘 비교 검증.</strong> <code>rl_variants.py</code>의 Q-learning 규칙으로 다시 학습한 표의 평가 비용이 저장된 γ별 Q 결과와 {RMETA['q_rule_episodes_equal_to_stored']:,}개 평가 에피소드 전부에서 같았다.</li>
<li><strong>사후 점검 재현.</strong> <code>structure_checks.py</code>는 저장된 구간 전환 Q표를 다시 평가해 저장 비용과 같은지 확인한 뒤 진행한다. Windows와 Linux에서 실행한 결과 CSV 9개가 같았다.</li>
<li>실행 시간(노트북 CPU): 추가 실험 1–4 {META['elapsed_seconds']:.1f}초, 구간 전환 {PMETA['elapsed_seconds']:.1f}초, 알고리즘 비교 {RMETA['elapsed_seconds']:.1f}초, 사후 점검 {CMETA['elapsed_seconds']:.0f}초.</li></ul></section>''')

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
<li><strong>학습과 통계.</strong> 학습량은 CPU 예산으로 정했으며 수렴을 입증하지 않았다. 여러 비교의 구간을 보고하지만 다중 비교 보정은 주 분석에 넣지 않았다(추가 실험 5의 18개 비교만 사후로 Holm 보정을 확인). 상태에 구간 위치가 없어 완전한 Markov 상태가 아니며, 학습은 할인된 누적 보상·평가는 할인 없는 평균 비용이라 두 목표가 정확히 같지 않다.</li>
<li><strong>γ=0의 해석.</strong> 현재 구현에서 γ=0은 ID 동점 규칙으로 동작하므로 「장기 보상 없는 Q-learning」의 대표값으로 쓰기 어렵다.</li>
<li><strong>요청 생성기의 성질.</strong> ABC·AB·BC 묶음에서는 B가 모든 묶음에 등장해 학습 요청의 약 43%를 차지하고, A와 C는 각각 약 28–29%다. 이 전역 인기도 차이만으로 동일 비용 조건의 이익 대부분을 설명할 수 있었다. 요청 비율을 같게 만든 구간 전환 요청열(추가 실험 5)에서는 Q가 기준선보다 낮았지만, 이 요청열은 쌍이 정해진 순서로 순환하는 한 종류뿐이다.</li>
<li><strong>기준선의 정보 차이.</strong> 다음 요청 예측과 계획 정책은 최근 요청만 보고 캐시 내용은 보지 않는다. 캐시 내용을 쓰는 기준선은 1단계 예측만 사후로 확인했고(추가 점검 7), 다단계 계획기는 만들지 않았다. 순환을 미리 아는 규칙은 Q와 같거나 더 낮았다.</li>
<li><strong>표 기반 Q-learning을 쓴 이유.</strong> 상태는 (현재 요청, 캐시 최근성 순서, 직전 두 요청)이다. 도달 가능한 상태는 75개이고 그중 행동을 고르는 가득 찬 미스 상태는 18개다. 저장된 선택 Q표 60개는 상태 22–75개, 가득 찬 미스 상태 8–18개를 방문했다. 이 규모에서는 함수 근사 없이 모든 값을 표에 저장할 수 있고, γ=0 분석처럼 값을 직접 읽어 동작을 확인할 수 있다. 모델·슬롯 수가 늘어 상태를 열거하기 어려운 환경에서는 DQN 같은 함수 근사가 필요할 수 있으나 이번에는 비교하지 않았다.</li></ul>
<h3>향후 과제</h3>
<ol><li>γ=0의 동점을 LRU나 고정 시드 무작위로 깨는 변형을 평가해 ID 순서 효과를 직접 분리한다.</li>
<li>비용이 다를 때 Q와 순환 규칙의 격차를 학습량·탐험 일정으로 줄일 수 있는지 확인한다.</li>
<li>캐시 내용을 문맥에 넣은 다단계 계획 기준선을 추가한다.</li>
<li>다음 구간이 확률적으로만 예측되는 중간 단계 요청열에서 Q의 이점을 측정한다.</li>
<li>모델·슬롯 수를 늘려 상태를 열거하기 어려운 규모에서 함수 근사(DQN)와 표 기반 방법을 비교한다.</li>
<li>다른 템플릿 조합이나 학습·평가 분포가 다른 요청 생성기에서 같은 결론이 유지되는지 확인한다.</li></ol>
</section>'''

summary = f'''<section id="summary" class="summary">
<h2>핵심 결론</h2>
<p class="claim">Q-learning이 단순한 규칙보다 나은지는 요청열의 구조가 정한다. 모델별 요청 빈도나 비용 차이만으로 답이 정해지는 요청열에서는 강화학습 없이 규칙만으로 충분했고, 빈도가 같고 순서에만 정보가 있는 요청열에서는 Q-learning이 강화학습을 쓰지 않는 기준선 전부보다 비용이 낮았다. 순환 순서를 미리 알려준 규칙은 Q와 같거나 더 낮았으므로, Q의 가치는 그 구조를 알려주지 않아도 데이터에서 찾아낸 데 있다.</p>
<div class="takeaways">
<div class="take"><span class="k">기존 요청열 · B가 43%</span><span class="big">+{pc('ordered_equal', 'Q - TrainFreq').split(' ')[0]}</span><b>Q − 학습 빈도×비용 규칙 (동일 비용)</b><span>95% CI {pc('ordered_equal', 'Q - TrainFreq').split(' ', 1)[1]}. 자주 쓰는 B를 남기는 규칙이 Q보다 낮았다. 차등·뒤집기 비용에서는 비용 규칙과 차이가 뚜렷하지 않았다.</span></div>
<div class="take blue"><span class="k">구간 전환 요청열 · 세 모델 모두 33%</span><span class="big">{pd_(pe, best_baseline(pe)).split(' ')[0]}</span><b>Q − 가장 낮은 기준선 (동일 비용)</b><span>95% CI {pd_(pe, best_baseline(pe)).split(' ', 1)[1]}. 차등 {pd_(pw, best_baseline(pw))}, 뒤집기 {pd_(pr, best_baseline(pr))}. 순서 유지 세 조건 모두 Q가 낮았다.</span></div>
</div>
<figure>{img('fig3_when_map', '선택 Q와 기준선의 짝지은 차이 지도', FIG)}<figcaption>요약 그림. 12개 조건(요청 생성기 2 × 순서 2 × 비용 3)에서 선택 Q − 기준선. 파랑 = Q가 낮음, 점 = 95% t 구간이 0을 포함.</figcaption></figure>
<h3>근거</h3>
<ol class="keylist">
<li><strong>요청 비율이 같은 구간 전환 요청열의 순서 유지 세 조건에서, 선택 Q는 강화학습을 쓰지 않는 여섯 기준선 전부보다 낮았다.</strong> 가장 낮은 기준선과의 차이는 동일 비용 {pd_(pe, best_baseline(pe))}, A50/B150/C300 {pd_(pw, best_baseline(pw))}, A300/B150/C50 {pd_(pr, best_baseline(pr))}이다. 동일 비용에서 Q({n(PS[pe, 'Q']['mean_cost'])})는 Oracle({n(PS[pe, 'Oracle']['mean_cost'])})에 가까웠다. Q의 상태에 캐시 내용이 들어 있어 가득 찬 미스가 곧 구간 전환 신호가 되었고, 구간 경계 {int(CB['Q']['boundaries']):,}개 전부에서 새 구간의 모델 쌍을 남겼다(LRU·예측·계획 깊이 2는 {100 * float(CB['LRU']['rate']):.1f}%). 순서를 섞거나 다음 쌍을 무작위로 바꾸면 이 이점은 사라졌고, 순환을 미리 아는 규칙은 Q와 같거나 더 낮았다. 상세는 <a href="#followup-phase">추가 실험 5</a>, <a href="#followup-checks">추가 점검 7</a>.</li>
<li><strong>순서 유지·차등 비용(A50/B150/C300)에서 선택 Q의 이점은 「가장 싼 상주 모델 퇴출」 규칙으로 거의 재현된다.</strong> 선택 Q는 LRU·다음 요청 예측·빈도×비용보다 낮았다: Q−LRU {pc(w, 'Q - LRU')}, Q−예측 {pc(w, 'Q - Predictor')}, Q−빈도 {pc(w, 'Q - Frequency')}. 그러나 비용 전용 규칙과의 차이는 {pc(w, 'Q - CostOnly')}로 뚜렷하지 않았고, 비용 전용−예측도 {pc(w, 'CostOnly - Predictor')}였다.</li>
<li><strong>현재 구현의 γ=0 Q는 「모델 ID가 앞선 상주 모델 퇴출」로 동작한다.</strong> 가득 찬 미스의 두 행동 값이 학습 뒤 정확히 −비용/100으로 같아져 A→B→C 동점 규칙이 선택을 정한다. 평가의 가득 찬 미스 전부에서 이 규칙과 일치했다. A가 가장 싼 매핑에서는 이 규칙이 비용 전용과 같은 행동이고, 비용을 뒤집으면 가장 비싼 A를 내보내 {n(S[r_, 'Q_gamma0']['mean_cost'])}로 악화된다(Q γ=0−비용 전용 {pc(r_, 'Q_gamma0 - CostOnly')}).</li>
<li><strong>비용을 뒤집은 순서 유지 조건에서도 결론은 비용 매핑에 좌우된다.</strong> 선택 Q는 가득 찬 미스의 {100 * float(AG[r_, 'Q']['agree_cheapest_rate']):.1f}%에서 가장 싼 모델을 퇴출했고, Q−비용 전용 {pc(r_, 'Q - CostOnly')}, Q−예측 {pc(r_, 'Q - Predictor')}로 둘 다 뚜렷하지 않았다.</li>
<li><strong>동일 비용에서 Q가 LRU보다 낮았던 이익은 학습 요청의 모델별 빈도로 대부분 설명된다.</strong> 동일 비용에서 비용 전용은 LRU와 같고, Q−비용 전용(=LRU)은 순서 유지 {pc('ordered_equal', 'Q - CostOnly')}, 섞기 {pc('shuffled_equal', 'Q - CostOnly')}였다. 그러나 학습 요청 전체의 빈도×비용이 가장 작은 모델을 내보내는 TrainFreq 규칙과 비교하면 Q−학습 빈도×비용은 순서 유지 {pc('ordered_equal', 'Q - TrainFreq')}(이 규칙이 더 낮음), 섞기 {pc('shuffled_equal', 'Q - TrainFreq')}(뚜렷하지 않음)였다. B가 모든 묶음에 등장하므로, 자주 요청되는 B를 우선 남기는 이 규칙만으로 같은 수준의 비용이 나왔다.</li>
<li><strong>기존 요청열에서는 TrainFreq와 비교하면, 여섯 조건 중 Q의 비용이 뚜렷하게 낮은 조건은 없었다.</strong> 차등·뒤집기 비용에서는 학습 빈도×비용의 순위가 비용 순위와 같아져 비용 전용과 같은 평균을 냈다. Q는 LRU를 크게 개선했지만, 이번 요청 생성기에서 그 개선의 상당 부분은 비용과 전역 인기도로 설명할 수 있었다.</li>
<li><strong>명시적 요청 기록(직전 두 요청)의 추가 이익은 열두 조건 중 한 곳에서만 뚜렷했다.</strong> 기존 요청열 여섯 조건은 모두 뚜렷하지 않았고(예: 순서 유지·동일 비용 Q_no_history−Q {ci(OLD['ordered_equal', 'Q - Q_no_history'], -1)}), 구간 전환·순서 유지·A50/B150/C300에서만 {ci(PP[pw, 'Q - Q_no_history'], -1)}였다.</li>
<li><strong>알고리즘보다 할인율과 상태 설계가 결과를 좌우했다.</strong> 같은 조건에서 SARSA·Expected SARSA로 바꾼 12개 비교 중 {rl_unclear}개는 Q-learning과의 차이가 뚜렷하지 않았다. 반면 γ=0은 모든 알고리즘에서 동점 규칙으로만 동작했다. 상세는 <a href="#followup-rl">추가 실험 6</a>.</li></ol>
<div class="cards"><div class="card"><strong>12개 조건</strong><span>요청 생성기 2 × 순서 2 × 비용 3</span></div><div class="card"><strong>시드 10개씩</strong><span>시드당 평가 30 × 500요청, 95% t 구간</span></div><div class="card"><strong>테스트 {TESTS}개</strong><span>모두 통과 · 저장 결과 재검증 PASS</span></div></div>
<figure>{img('fig1_original', '기존 요청열의 정책별 비용', FIG)}<figcaption>기존 요청열·순서 유지 세 조건의 정책별 요청당 비용(95% t CI). 상세는 <a href="#followup-cost">추가 실험 1</a>, <a href="#followup-freq">추가 실험 4</a>.</figcaption></figure>
<figure>{img('fig2_phase_shift', '구간 전환 요청열의 정책별 비용', FIG)}<figcaption>구간 전환 요청열·순서 유지 세 조건의 정책별 요청당 비용(95% t CI). 상세는 <a href="#followup-phase">추가 실험 5</a>.</figcaption></figure>
<p class="small">모든 비용은 합성 단위이며 실제 기기의 밀리초 지연으로 환산할 수 없다. 추가 실험 1–6과 추가 점검 7은 주 실험 결과를 확인한 뒤 설계했다. 구간에 0이 포함된 비교는 「차이가 뚜렷하지 않다」로만 해석하며, 통계적 동등성을 뜻하지 않는다.</p>
</section>'''

nav = ('<nav aria-label="목차"><strong>보고서 목차</strong><a href="#summary">핵심 결론</a><a href="#background">배경과 질문</a>'
       '<a href="#environment">환경과 알고리즘</a><a href="#protocol">실험 설계</a><a href="#followup-cost">추가 1 · 비용 전용</a>'
       '<a href="#followup-gamma">추가 2 · γ=0 원인</a><a href="#followup-plan">추가 3 · 계획 깊이</a><a href="#followup-freq">추가 4 · 학습 빈도</a>'
       '<a href="#followup-phase">추가 5 · 구간 전환</a><a href="#followup-rl">추가 6 · RL 알고리즘</a><a href="#followup-checks">추가 7 · 사후 점검</a><a href="#results">주 실험 결과</a>'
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
<h1>AI 모델 캐시 교체,<br>Q-learning은 언제 규칙보다 나은가</h1>
<p>슬롯 2개에 모델 3개. 재로딩 비용, 요청 순서, 미래 보상이 캐시 교체 성능에 만드는 차이를 12개 조건에서 측정한 실험 보고서</p>
<div class="meta"><span>120260265 소유나</span><span>담당 교수 소정민</span><span><a href="{REPO}">GitHub</a></span><span><a href="../demo/">인터랙티브 시연</a></span><span>실험 2026년 12월 1–8일</span></div>
</div></header>'''

html = f'''<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI 모델 캐시 교체와 Q-learning | 강화학습개론 프로젝트 보고서</title>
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
{followup_phase}
{followup_rl}
{followup_checks}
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
