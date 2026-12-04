# 합성 AI 모델 캐시에서 요청 기록을 쓰는 Q-learning 검증

서강대학교 강화학습개론 학·석사 1인 파이널 프로젝트. 작성자 **[이름] / [학번]**, 저장소 **[저장소 URL]**.

모델 A(음성 인식), B(언어 모델), C(음성 합성)는 **역할을 설명하기 위한 가상 모델**이다. 실제 모델, 사용자 로그, Pi, GPU, 외부 추론 API를 사용하지 않는다. 비용 (100,100,100), (50,150,300), 민감도 (300,150,50)은 모두 합성 값이다. **요청당 평균 재로딩 비용**을 비교하며 실제 ms나 기기의 종단간 응답 시간으로 해석할 수 없다.

## 빠른 시작

Python 3.12 이상. 실험·테스트는 표준 라이브러리만 사용하고 그림에 matplotlib이 필요하다. 아래 명령은 저장소 루트에서 실행한다. Windows에서 `python`이 Microsoft Store 별칭으로 연결되면 설치된 실제 실행 파일 경로를 사용한다.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python cache_rl.py run --config configs/pilot.json --out results/pilot_new
python plot_results.py --out results/pilot_new
```

테스트는 지정된 5단계 검산 표를 콘솔에 출력한다. LRU 650, 미스 4; 최적해 500이어야 한다. 모든 길이 1~7 요청열 3,279개를 세 비용 매핑에서 검사하며, 최적 DP와 독립 완전탐색이 일치해야 한다. 불가능 행동/캐시 불변식, 미래 접미부 교체에 대한 인과성, 평가 Q표 불변, 학습 재현성, γ=0 및 종료 처리, 예측기 문맥/대체 규칙도 검사한다.

실제 검산 결과(캐시는 LRU→MRU, 비용 A=50/B=150/C=300):

|단계|요청|처리 전|LRU 퇴출|처리 후|비용|
|---:|---|---|---|---|---:|
|1|A|빈 캐시|없음|A|50|
|2|B|A|없음|AB|150|
|3|A|AB|없음|BA|0|
|4|C|BA|B|AC|300|
|5|B|AC|A|CB|150|

합계 650, 미스 4회다. 최적해는 4단계에서 A를 내리고 BC를 유지하여 마지막 B가 적중하므로 총 500이다.

## 본실험과 재현

```powershell
python cache_rl.py run --config configs/main.json --out results/main_new
python validate_results.py --out results/main_new
python cache_rl.py run --config configs/sensitivity.json --out results/sensitivity_new
python validate_results.py --out results/sensitivity_new
python cache_rl.py summarize --out results/main_new
python plot_results.py --out results/main_new
python cache_rl.py summarize --out results/sensitivity_new
python plot_results.py --out results/sensitivity_new
```

`run`은 기존 metrics.csv를 덮어쓰지 않는다. 새 출력 폴더를 지정한다. 저장된 결과에서 표·그림만 재생성하려면 아래 명령을 사용한다. 재학습이 필요 없고 `metrics.csv`, `learning_curves.csv`, 예시 로그 CSV를 입력으로 사용한다.

```powershell
python cache_rl.py summarize --out results/main
python plot_results.py --out results/main
python cache_rl.py summarize --out results/sensitivity
python plot_results.py --out results/sensitivity
python build_discussion.py
```

`build_discussion.py`는 두 실험 CSV에서 한국어 해석 자료와 9장 발표 초안을 다시 작성한다. 실행 환경의 정확한 패키지 버전은 `environment.txt`, 실제 실행 명령은 `EXECUTION.md`에 기록한다. 설치 경로가 달라도 표준 라이브러리 알고리즘과 시드는 동일하다. 부동소수점/플랫폼 버전 차이까지 비트 단위 동일성을 보장하지는 않는다.

## 환경과 관측

RAM 슬롯은 2개, 모델 크기는 동일하며 매 에피소드는 빈 캐시에서 시작한다. 적중 0, 미스는 요청 모델 비용을 지불한다. 빈 슬롯에는 자동 적재, 가득 찬 미스에는 상주 모델 하나를 반드시 교체한다. 선인출·적재 생략·동시 실행이 없다. 캐시 순서는 LRU→MRU이며 적중도 최근성을 갱신한다.

ABC, AB, BC를 동일 확률 독립 추출해 이어 붙이고 요청 500개에서 자른다. 각 요청열의 무작위 순열 짝은 A/B/C 개수가 정확히 같으며, 우연한 국소 패턴은 제거하지 않는다. 학습·검증·평가 시드가 다르고 원본과 섞기 짝은 같은 분할에 둔다. 시드와 실제 요청열 모두 보존한다. 정책에는 현재 요청과 이전 요청, 현재 캐시만 제공하며 작업 경계·템플릿 ID·미래·평가 통계는 제공하지 않는다.

## 정책과 동점 처리

|정책|교체 규칙|검증 선택|
|---|---|---|
|LRU|가장 오래 전에 사용한 모델|없음|
|Frequency|현재 요청까지 최근 W개에서 횟수×모델 비용이 최소인 상주 모델|W∈{5,10,20}|
|Predictor|학습 데이터의 최근 2요청 문맥으로 다음 요청 확률×비용 최소 모델 퇴출|없음|
|Q|현재 요청, 교체 전 최근성 순 캐시, 현재 요청 직전 2요청 상태|γ∈{0,0.9,0.99}|
|Q_no_history|Q 상태에서 명시적 2요청 기록만 제거|같은 γ 후보군|
|Oracle|고정 요청열의 정확한 후방 DP|배포 가능한 온라인 정책 아님|

Predictor는 교체 시 현재 요청까지 문맥을 갱신하며 미관측 문맥은 1요청→전체 빈도로 대체한다. 확률 분모는 두 행동에 공통이므로 원시 횟수×비용으로 비교한다. 작업 경계는 사용하지 않고 에피소드 경계에서는 문맥을 재설정한다.

Q의 행동은 자동 행동 −1 또는 퇴출 모델 ID이다. 모든 요청을 한 스텝으로 처리하며 보상은 −지연/100, 종료 미래 가치는 0이다. 학습률과 ε 일정은 [PROTOCOL.md](PROTOCOL.md)에 고정했다. 평가에서는 탐험·업데이트가 없다. 미방문 Q는 0, Q와 휴리스틱의 동점은 A→B→C로 처리한다. γ=0에서 현재 미스 비용은 퇴출 행동과 무관하므로 임의 동점 규칙에 유리한 비용 배치가 생길 수 있다. 이를 똑똑한 선택으로 해석하지 않는다. 최적 DP는 비용 차이를 반영하며 다음 사용이 가장 먼 모델을 내리는 규칙으로 대체하지 않는다.

명시적 기록을 제거해도 캐시 최근성 순서가 과거 정보를 가진다. 따라서 비교 대상은 **명시적 요청 기록의 추가 효과**이다. 검증으로 γ를 독립 선택한 비교와 γ를 고정한 비교를 모두 공개한다.

## 통계와 산출물

파일럿은 시드 0~2, 본실험·민감도는 시드 10~19이다. 각 반복은 학습 160, 검증 12, 평가 30에피소드이며 모든 정책에 같은 평가 요청열을 적용한다. 먼저 각 시드에서 30에피소드 평균을 만들고, 그 10개 평균/정책 간 차이에 95% t 구간을 적용한다. 개별 요청을 독립 표본으로 세지 않는다. CI가 0을 포함하는 비교는 우열이 명확하지 않다고 기록한다. 여러 구간을 제시하지만 다중 비교 보정은 하지 않았으므로 확증적 검정으로 과장하지 않는다.

|파일|내용|
|---|---|
|`results/*/metrics.csv`|시드·에피소드·정책별 비용, 적중률, A/B/C 미스 비용, 최적 대비 차이|
|`seed_means.csv`, `summary.csv`|시드 내 평균과 시드 간 95% CI, 절대 비용과 최적 대비 차이|
|`paired_comparisons.csv`|시드별 정책 차이의 95% t CI, γ 고정 기록 비교 포함|
|`history_interaction.csv`|기록 추가 효과의 순서 유지−섞기 차이와 CI|
|`selection.csv`, `learning_curves.csv`|검증 후보 전체 점수, 선택 여부, 검증 학습 곡선|
|`workloads.csv`|학습·검증·평가의 순서 유지/섞기 요청열 짝|
|`q_tables/`|선택된 Q 및 기록 제거 Q표, 방문 횟수, γ|
|`examples/`, `cases.csv`|사전 고정 사례의 전체 상세 로그와 첫 교체 차이|
|`metadata.json`, `timing.csv`|설정, Python/CPU 정보, 경과·프로세스 CPU 시간, 소스 해시|
|`validation.json`|저장 요청열·비용·선택 검증 및 저장 Q표로 전체 평가 재실행 검사|
|`figures/`|그림 1~3 및 학습 곡선 PNG/SVG|
|`report.md`|CSV로 재생성되는 수치표와 사례표|

Oracle은 미래를 아는 비용 하한이므로 배포 정책처럼 적중률·모델별 미스 분해를 비교하지 않는다. 본 결과의 해석은 [ANALYSIS.md](ANALYSIS.md), 발표 초안은 [slides_draft.md](slides_draft.md), 재현 실행 기록은 [EXECUTION.md](EXECUTION.md)를 참조한다.

## 주장 범위

3모델·2슬롯·고정 비용·특정 합성 템플릿에서의 통제된 실험이다. 실제 메모리 관리, Q표 메모리/CPU 오버헤드, I/O 변동, 모델 크기 차이, 추론 시간, 사용자 지연은 측정하지 않았다. 학습량은 CPU 예산으로 정했으며 수렴 증명이 아니다. Q가 강한 예측/빈도 휴리스틱에 지는 경우도 그대로 보고한다. 결과로 실기기 성능 향상을 주장하거나 모든 합성 워크로드로 일반화하지 않는다.
#   c a c h e _ R L _ q l e a r n i n g  
 