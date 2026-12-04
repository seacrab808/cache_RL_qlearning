"""Generate Korean analysis and nine-slide draft exclusively from completed CSVs."""
from pathlib import Path
import json
import math
import statistics
from collections import Counter, defaultdict
from cache_rl import read_csv, write_csv, mean_ci

ROOT=Path(__file__).parent


def fmt(value):
    return f'{float(value):.3f}'


def interval(row, mean='difference'):
    return f"{fmt(row[mean])} [{fmt(row['ci_low'])}, {fmt(row['ci_high'])}]"


def judgement(row):
    lo,hi=float(row['ci_low']),float(row['ci_high'])
    return '이 실험에서 우열이 명확하지 않다' if lo<=0<=hi else ('Q의 비용이 낮다' if hi<0 else 'Q의 비용이 높다')


def main():
    main_dir=ROOT/'results/main'; sens_dir=ROOT/'results/sensitivity'
    summary=read_csv(main_dir/'summary.csv')+read_csv(sens_dir/'summary.csv')
    paired=read_csv(main_dir/'paired_comparisons.csv')+read_csv(sens_dir/'paired_comparisons.csv')
    def result(c,p):
        return next(r for r in summary if r['condition']==c and r['policy']==p)
    def contrast(c,b):
        return next(r for r in paired if r['condition']==c and r['contrast']==f'Q - {b}')
    conditions=['ordered_equal','shuffled_equal','ordered_weighted','shuffled_weighted','ordered_reversed','shuffled_reversed']
    lines=['# 실제 결과의 해석','',
           '모든 비용은 합성 값이다. 각 값은 10개 독립 학습 시드(10~19)의 평균이며, 시드마다 공통 미사용 요청열 30개×500요청을 평가했다. 대괄호는 시드 수준 95% t CI다. 음수 Q−비교정책은 Q의 비용이 낮음을 뜻한다. 주 실험과 민감도 모두 설정을 고정한 뒤 한 번 실행했다.','',
           '## 핵심 수치','', '|조건|Q 절대 비용 [CI]|최적 비용|Q−최적|Q−LRU [CI]|Q−예측 [CI]|','|---|---:|---:|---:|---:|---:|']
    for c in conditions:
        q=result(c,'Q'); oracle=result(c,'Oracle')
        lines.append(f"|{c}|{interval(q,'mean_cost')}|{fmt(oracle['mean_cost'])}|{fmt(q['gap'])}|{interval(contrast(c,'LRU'))}|{interval(contrast(c,'Predictor'))}|")
    lines += ['', '## ① 모델별 비용 차이', '',
              '같은 요청열에서 비용 매핑을 바꾸어 별도 학습했다. 원시 비용 수준은 모델별 비용과 총 미스 빈도의 합이므로, 비용 조건 사이의 평균값만으로 학습의 장점을 판정하지 않는다. 각 조건 내부의 공통 요청열 정책 차이를 본다.','']
    for c in conditions:
        r=contrast(c,'LRU'); pred=contrast(c,'Predictor'); freq=contrast(c,'Frequency')
        lines.append(f"- {c}: Q−LRU {interval(r)} → {judgement(r)}. Q−Frequency {interval(freq)}, Q−Predictor {interval(pred)}.")
    lines += ['', '그림 3은 각 정책의 모델별 누적 미스 비용을 분해한다. 미스 횟수×비용 합은 CSV 총비용과 자동 검증했다. 비용 매핑에 따라 γ=0의 A 우선 퇴출 규칙 자체가 유리하거나 불리할 수 있으므로, 할인된 Q가 γ=0보다 낫다는 사실과 강한 휴리스틱보다 낫다는 주장은 구분한다.', '',
              '## ② 요청 순서와 명시적 기록의 추가 효과','',
              '순서 유지/섞기는 각 에피소드의 모델별 개수를 정확히 맞췄다. 섞기에는 우연한 국소 패턴을 허용했다. 원본은 템플릿 합성 흐름이며 실제 사용자 로그가 아니다. 최근성 순 캐시에도 과거 정보가 남으므로 Q_no_history가 기억이 전혀 없는 정책은 아니다.','',
              '|비용|추가 기록 효과(순서 유지)−추가 기록 효과(섞기) [CI]|해석|','|---|---:|---|']
    for directory in [main_dir,sens_dir]:
        for r in read_csv(directory/'history_interaction.csv'):
            lo,hi=float(r['ci_low']),float(r['ci_high'])
            decision='차이가 명확하지 않다' if lo<=0<=hi else ('순서 유지에서 기록 추가 이익이 더 크다' if lo>0 else '섞기에서 기록 추가 이익이 더 크다')
            lines.append(f"|{r['cost']}|{interval(r)}|{decision}|")
    lines += ['', '기록 효과는 Q_no_history 비용−Q 비용으로 정의했다. 주 그림은 각 상태 표현별 검증 선택 γ를 사용한다. γ 선택 차이의 영향을 확인하도록 `paired_comparisons.csv`에는 γ=0/0.9/0.99 고정 기록 비교도 모두 저장했다.','',
              '|조건|γ=0.9 고정 Q−기록 제거 [CI]|','|---|---:|']
    for c in conditions:
        r=next(r for r in paired if r['condition']==c and r['contrast']=='fixed gamma 0.9: Q - Q_no_history')
        lines.append(f"|{c}|{interval(r)}|")
    # Predictability diagnostic uses training data only, never re-estimates a test policy.
    entropy=[]
    for row in read_csv(main_dir/'workloads.csv'):
        if row['split']!='train':
            continue
        for order in ['ordered','shuffled']:
            seq=row[order]; counts=defaultdict(Counter)
            for i in range(2,len(seq)):
                counts[seq[i-2:i]][seq[i]]+=1
            total=sum(sum(v.values()) for v in counts.values())
            h=sum(-n/total*sum((v/n)*math.log2(v/n) for v in count.values()) for count in counts.values() if (n:=sum(count.values())))
            entropy.append(dict(seed=row['seed'],episode=row['episode'],order=order,conditional_entropy_bits=h))
    write_csv(main_dir/'training_predictability.csv',entropy)
    lines += ['', '학습 요청열에서만 계산한 최근 2요청 조건부 경험 엔트로피(에피소드 평균, 표본 편향 보정 없음): '+
              ', '.join(f"{order} {statistics.mean(r['conditional_entropy_bits'] for r in entropy if r['order']==order):.3f} bits" for order in ['ordered','shuffled'])+'. 이는 순서의 예측 가능성 진단이며 실제 사용자 모델이나 독립 검정 결과가 아니다. 섞기는 인접 반복·전이 빈도도 바꾸므로 모든 차이를 오직 하나의 장기 패턴으로만 설명하지 않는다.','',
              '## ③ 미래 비용을 고려한 학습', '',
              'γ=0은 현재 미스 비용이 어느 상주 모델을 퇴출하든 같아 행동 가치가 같다. 여기서는 방문한 동일 상태의 두 교체 Q값이 같은 즉시 보상으로 갱신되고, 동점 규칙 A→B→C가 동작한다. γ>0은 이후 요청들의 비용을 연결할 수 있다. 미래 비용을 사용한 정책의 장점은 γ=0과의 짝지은 차이로 확인한다.','',
              '|조건|선택 Q−γ=0 [CI]|선택 γ 횟수(0 / 0.9 / 0.99)|','|---|---:|---|']
    for c in conditions:
        directory=sens_dir if c.endswith('reversed') else main_dir
        counts=Counter(r['value'] for r in read_csv(directory/'selection.csv') if r['condition']==c and r['family']=='Q' and r['selected']=='True')
        counts_text=' / '.join(str(counts[str(g)]) for g in [0.,.9,.99])
        lines.append(f"|{c}|{interval(contrast(c,'Q_gamma0'))}|{counts_text}|")
    seed_data=read_csv(main_dir/'seed_means.csv')+read_csv(sens_dir/'seed_means.csv')
    gamma_diagnostics=[]
    for c in conditions:
        for g in ['0','0.9','0.99']:
            by_seed=defaultdict(dict)
            for r in seed_data:
                if r['condition']==c:
                    by_seed[r['seed']][r['policy']]=float(r['mean_cost'])
            differences=[v[f'Q_gamma{g}']-v['Predictor'] for v in by_seed.values()]
            avg,lo,hi=mean_ci(differences)
            gamma_diagnostics.append(dict(condition=c,gamma=g,contrast='fixed gamma Q - Predictor',difference=avg,ci_low=lo,ci_high=hi))
    write_csv(ROOT/'results/gamma_predictor_comparisons.csv',gamma_diagnostics)
    lines += ['', '보조 분석으로, 사전 지정한 각 γ 후보도 예측 정책과 비교했다(설정 변경·재학습 없음; 다중 비교 보정 없음). **Q가 강한 휴리스틱에 지는 결과도 공개한다.**','']
    for r in gamma_diagnostics:
        if float(r['ci_low'])>0:
            lines.append(f"- {r['condition']}, γ={r['gamma']}: Q−Predictor {interval(r)}. 이 후보는 예측 정책보다 비용이 높았다.")
    r=contrast('ordered_reversed','Predictor')
    lines += ['', f"검증 선택 Q도 비용 뒤집기·순서 유지에서 예측 정책보다 평균 {fmt(r['difference'])} 높았다. 하지만 CI={interval(r)}이므로 우열이 명확하지 않다. 관측 평균의 패배와 불확실성까지 함께 보고한다."]
    lines += ['', 'γ=0.99가 γ=0.9보다 항상 좋다는 보장은 없고 유한 학습·부트스트랩 오차가 영향을 줄 수 있다. 이번 실험의 검증 곡선은 `figures/learning_curves.png`, 모든 후보의 평가 결과는 summary.csv에 공개한다. 수렴 진단을 통과했다고 주장하지 않는다.','',
              '## 사전 고정 사례', '',
              '시드 10, 평가 에피소드 0만 사용했다. 첫 교체 차이의 현재 미스 비용은 요청 모델이 같아 동일하며, 차이는 이후 적중·미스로 나타날 수 있다. 표는 그 단계부터 뒤 3요청까지(총 최대 4요청)의 관측 비용 합을 보여준다. 이 짧은 창의 승패를 전체 평균의 근거로 쓰지 않는다.','',
              '|조건|0부터 단계|주변 요청(앞3+현재+뒤3)|정책|전 캐시|퇴출|후 캐시|현재 비용|현재~뒤3 비용|같은 시작 캐시|','|---|---:|---|---|---|---|---|---:|---:|---|']
    case_rows=[]
    for directory in [main_dir,sens_dir]:
        for r in read_csv(directory/'cases.csv'):
            window=''
            if r['step']!='':
                log=read_csv(directory/'examples'/f"{r['condition']}_{r['policy']}.csv")
                i=int(r['step']); window=sum(int(x['delay']) for x in log[i:i+4])
            r['window_cost']=window; case_rows.append(r)
            lines.append('|'+ '|'.join(str(r[k]) for k in ['condition','step','context','policy','before','evicted','after','delay','window_cost','same_start'])+'|')
    write_csv(ROOT/'results/case_windows.csv',case_rows)
    lines += ['', '## 직접 확인한 사실과 추가 검증이 필요한 해석', '',
              '직접 확인: 모든 저장 에피소드에서 온라인 비용≥정확 최적 비용, 미스 비용 분해 일치, 저장 선택 Q표 재평가 일치. 세 비용 매핑의 길이 1~7 전체 요청열에서 DP=독립 완전탐색. 평가 중 Q표가 고정되고, 미래만 바꾼 동일 접두부 결정도 동일했다.','',
              '가능한 해석: 예측 정책은 이 생성기의 강한 국소 전이를 학습하므로 한 단계 비용만으로도 유리할 수 있다. Q는 제한된 상태 표현·유한 학습·부트스트랩 오차로 더 낮은 비용을 찾지 못할 수 있다. 이 설명의 원인을 구분하려면 학습량 확대, 학습률 변경, 더 긴 기록, 다른 템플릿/비정상 분포 등 별도 실험이 필요하다. 이번 평가 결과를 보고 설정을 변경한 후속 실험은 실행하지 않았다.','',
              '한계: 3모델·2슬롯·같은 크기·고정 합성 비용·정상 템플릿 생성기에 한정한다. 모델별 추론·로딩 실제 시간, 모델 크기 차이, 하드웨어 I/O 변동, 온라인 학습 오버헤드, Q표 메모리 사용량은 실측하지 않았다. t 구간은 시드 간 변동을 요약하며 다중 비교 보정은 하지 않았다. 실제 기기 성능 향상이나 모든 워크로드에서 Q 우월성을 주장할 수 없다.','']
    (ROOT/'ANALYSIS.md').write_text('\n'.join(lines),encoding='utf-8')
    # Nine slides, each with one explicitly marked central claim and concrete visual.
    qlru=contrast('ordered_equal','LRU'); qpred=contrast('ordered_equal','Predictor')
    hist_eq=contrast('ordered_equal','Q_no_history')
    future_weighted=contrast('ordered_weighted','Q_gamma0')
    future_reverse=contrast('ordered_reversed','Q_gamma0')
    reversed_pred=contrast('ordered_reversed','Predictor')
    slide=[
        ('최근 호출 기록을 배운 Q-learning은 언제 캐시 비용을 줄이는가?',
         '3모델·2슬롯의 합성 실험으로 비용 차이·순서·미래 가치 효과를 분리한다.',
         '**이름 [입력] · 학번 [입력] · 저장소 링크 [입력]**\n\nA=음성 인식, B=언어 모델, C=음성 합성은 설명용 역할이다. 실기기 지연·실제 사용자 로그는 사용하지 않는다.',
         '슬롯 2개와 가상 모델 3개의 간단한 도식(발표 편집 시 삽입).'),
        ('환경과 합성 작업 흐름',
         '순서 유지/섞기 짝은 모델별 호출 개수가 같아 순서 차이를 비교할 수 있다.',
         'ABC·AB·BC를 동일 확률로 독립 연결 → 요청 500개. 빈 캐시 시작, 적중 0, 미스 요청 모델 비용. 비용 동일/차등의 2×2 설계. 선인출·적재 생략 없음.',
         'README의 환경 규칙 표와 results/main/workloads.csv의 첫 학습 요청열 일부(평가 예시와 구분).'),
        ('정책·상태·정확성',
         '가중 최적 DP와 독립 완전탐색으로 구현의 비용 계산을 검증했다.',
         'LRU / 빈도×비용(W 검증) / 다음 요청 예측 / Q / 기록 제거 Q / 미래 Oracle. Q 상태=(현재 요청, 최근성 캐시, 직전 2요청). 보상=−비용/100, 유효 행동만 선택. 예제 LRU 650·미스4, 최적500. 3,279요청열×3비용 매핑 전수검사. 평가 Q표 불변.',
         'tests/verification.txt의 5단계 검산 표. 알고리즘 식 Q←Q+α[r+γ max Q′−Q].'),
        ('실험 설계와 검증 선택',
         '평가 전에 설정을 고정하고 10개 시드의 짝지은 차이로 불확실성을 계산했다.',
         '파일럿 94.4초 → 학습 160에피소드 선택; 시드 10~19, 검증12·평가30, 길이500. γ={0,0.9,0.99}, W={5,10,20}. 마지막 학습 Q표 고정. 요청 단위 독립 표본 처리 금지. 예시 시드10/평가0 사전 지정.',
         'results/main/figures/learning_curves.png (검증 곡선; 수렴 주장 아님).'),
        ('네 조건의 평균 비용',
         f"순서 유지·동일 비용에서 Q−LRU는 {interval(qlru)}이며 {judgement(qlru)}.",
         f"같은 조건 Q−Predictor={interval(qpred)}: {judgement(qpred)}. 절대 비용과 최적 대비 간격을 함께 본다. 모든 막대는 합성 재로딩 비용/요청, CI는 시드 수준이다.",
         'results/main/figures/figure1_policy_cost.png; results/main/report.md의 최적 대비 차이 표.'),
        ('명시적 요청 기록의 추가 효과',
         f"순서 유지·동일 비용의 Q−기록 제거는 {interval(hist_eq)}이며 {judgement(hist_eq)}.",
         'Q_no_history−Q > 0이면 명시적 2요청 기록이 유리하다. 각 선은 동일 학습 시드의 순서 유지/섞기 짝이다. 캐시 최근성에도 기억이 남는다. γ 독립 선택 주 비교와 γ=0.9 고정 비교를 구분한다. 순서 간 효과 차이 CI는 ANALYSIS.md 참조.',
         'results/main/figures/figure2_history_benefit.png; results/main/history_interaction.csv.'),
        ('비용 분해와 고정 사례',
         '모델별 미스 비용 분해와 고정 사례는 평균 비용 차이가 생긴 경로를 보여준다.',
         'A/B/C 미스 횟수×각 비용의 합을 분해한다. 시드10·평가0에서 첫 퇴출 차이를 보인다. 현재 미스 비용은 두 정책이 같으며 이후 요청에서 비용이 달라진다. 시작 캐시 동일 여부와 뒤3요청 관측 비용을 명시한다.',
         'results/main/figures/figure3_miss_decomposition.png 및 ANALYSIS.md의 고정 사례 표(ordered_weighted 행).'),
        ('할인율과 비용 뒤집기',
         'γ=0 동점 선택의 유불리와 비용 매핑 변화까지 확인해야 미래 학습 효과를 주장할 수 있다.',
         f"순서 유지: 원래 차등 비용에서 Q−γ=0={interval(future_weighted)}, A/C 뒤집기에서 {interval(future_reverse)}. 뒤집기의 Q−Predictor={interval(reversed_pred)}. γ=0은 현재 교체 행동 가치가 같아 A 우선 동점 규칙의 영향을 받는다. γ 선택 횟수도 ANALYSIS.md에 공개한다.",
         'results/sensitivity/figures/figure1_policy_cost.png; ANALYSIS.md의 γ 선택/비교 표.'),
        ('결론과 한계',
         'Q의 유효 조건은 강한 비교 정책·순서 제거·비용 뒤집기를 모두 고려해 제한적으로 주장해야 한다.',
         '관측한 정책 차이와 CI만 결론으로 사용한다. CI가 0을 포함하면 우열 불명확. Q가 예측/빈도 정책에 지는 결과도 공개. 가능한 이유는 상태 제약·유한 학습·생성기의 국소 패턴이며 원인 규명은 추가 실험이 필요하다. 실기기 종단간 응답 시간 향상·수렴·일반적 Q 우월성은 주장하지 않는다.',
         'ANALYSIS.md 핵심 수치 표와 README 재현 명령 링크.')]
    output=['# 한국어 발표 초안 (9장)','', '수치·그림 출처는 저장소의 실제 실행 CSV. 발표 편집 시 이름·학번·저장소 URL만 입력한다.','']
    for i,(title,claim,body,visual) in enumerate(slide,1):
        output += [f'## {i}. {title}','',f'**핵심 주장:** {claim}','',body,'',f'**넣을 그림/표:** {visual}','']
    (ROOT/'slides_draft.md').write_text('\n'.join(output),encoding='utf-8')
    execution=['# 실제 실행 기록','',
               '날짜: 2026-12-01 (Asia/Seoul). 기존 저장소가 비어 있음을 확인한 뒤 파일을 생성했다. 모델 다운로드·GPU·Pi·외부 추론 API를 사용하지 않았다. 알고리즘은 직접 구현했다.','',
               '실제 Python 실행 파일: `C:\\Users\\YUNA\\AppData\\Local\\Python\\bin\\python.exe` (Python 3.14.7). 기본 `python`은 Windows Store 별칭으로 실패했으므로 실제 실행 파일을 사용했다. matplotlib은 저장소 `.deps`에 설치했다. 첫 네트워크 설치 시 DNS 제한으로 실패했고 승인된 네트워크 실행에서 설치가 완료됐다. 패키지 버전은 environment.txt에 있다.','',
               '## 실제 실행한 주요 명령', '', '아래 `$TaskPython`은 실제 사용한 긴 실행 파일 경로를 읽기 쉽게 표기한 변수다. 같은 명령을 PowerShell에서 실행할 수 있다. 이미 생성된 결과 폴더는 새 이름으로 바꿔야 한다.','',
               '```powershell',
               "$TaskPython = 'C:\\Users\\YUNA\\AppData\\Local\\Python\\bin\\python.exe'",
               '& $TaskPython -m pip install --target .deps -r requirements.txt',
               '& $TaskPython -m unittest discover -s tests -v',
               '& $TaskPython cache_rl.py run --config configs/pilot.json --out results/pilot',
               '& $TaskPython plot_results.py --out results/pilot',
               '& $TaskPython cache_rl.py run --config configs/main.json --out results/main *> results/main_execution.txt',
               '& $TaskPython validate_results.py --out results/main',
               '& $TaskPython plot_results.py --out results/main',
               '& $TaskPython cache_rl.py run --config configs/sensitivity.json --out results/sensitivity *> results/sensitivity_execution.txt',
               '& $TaskPython validate_results.py --out results/sensitivity',
               '& $TaskPython cache_rl.py summarize --out results/main',
               '& $TaskPython cache_rl.py summarize --out results/sensitivity',
               '& $TaskPython plot_results.py --out results/sensitivity',
               '& $TaskPython build_discussion.py',
               '& $TaskPython -m py_compile cache_rl.py plot_results.py validate_results.py build_discussion.py',
               '& $TaskPython -m pip list --path .deps --format=freeze > environment.txt', '```','',
               '## 측정 시간', '', '|실험|경과 시간(초)|프로세스 CPU 시간(초)|','|---|---:|---:|']
    total=0.
    for name in ['pilot','main','sensitivity']:
        meta=json.loads((ROOT/'results'/name/'metadata.json').read_text(encoding='utf-8'))
        total+=meta['elapsed_seconds']
        cpu=f"{meta['cpu_seconds']:.3f}" if 'cpu_seconds' in meta else '별도 미측정'
        execution.append(f"|{name}|{meta['elapsed_seconds']:.3f}|{cpu}|")
    execution += ['',f'세 실험 엔진의 경과 시간 합: {total:.3f}초 ({total/60:.2f}분). 설치·테스트·그림·사후 검증·문서 작성 시간은 이 합에 포함하지 않는다. 메타데이터의 실험 시간은 결과 수집까지이며 표 생성 이후 작업을 포함하지 않는다.','',
                  '## 검증 결과', '',
                  '최종 unittest 12개 모두 통과. 기록: tests/final_verification.txt. 기본 검산 LRU=650/4미스, Oracle=500. 세 비용 매핑의 길이 1~7 전체 요청열에서 DP=독립 완전탐색, 온라인 정책 비용≥최적. γ=0/종료 보상, 불변식·불가능 행동, 미래 접미부 인과성, 평가 Q표 불변, 동일 시드 파이프라인 CSV 재현, 예측기와 빈도 정책 경계 처리 검사를 포함한다.','']
    for name in ['main','sensitivity']:
        v=json.loads((ROOT/'results'/name/'validation.json').read_text(encoding='utf-8'))
        execution.append(f"- {name}: {v['status']}, 지표 {v['metric_rows']:,}행, 요청열 짝 {v['workload_pairs']:,}개, 선택 Q표 재실행 {v['selected_q_replay_episodes']:,}에피소드 일치. 저장 요청열의 시드 재생성·모델 수·분할 중복·최적 비용 재계산·검증 선택도 확인.")
    execution += ['', '그림 1~3의 PNG를 직접 열어 축·범례·CI·정책 라벨이 읽히는지 확인했다. 상세 수치·세 효과의 해석·한계는 ANALYSIS.md, 9장 발표 초안은 slides_draft.md에 있다.','']
    (ROOT/'EXECUTION.md').write_text('\n'.join(execution),encoding='utf-8')
    print('Generated ANALYSIS.md, slides_draft.md, EXECUTION.md, and derived diagnostic CSVs.')


if __name__=='__main__':
    main()
