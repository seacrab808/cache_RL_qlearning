# 🧠 합성 AI 모델 캐시에서의 Q-learning 캐시 교체

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![Dependencies](https://img.shields.io/badge/experiment-stdlib%20only-2a9d8f)
![Tests](https://img.shields.io/badge/tests-18%20passed-success)
![CPU](https://img.shields.io/badge/compute-CPU%20only-lightgrey)

> 서강대학교 강화학습개론 파이널 프로젝트

작은 메모리(슬롯 2개)를 가상 AI 모델 3개가 나눠 쓸 때, 캐시가 가득 찬 상태에서 **어떤 모델을 내보낼지**를 표 기반 Q-learning으로 학습한다. 이 정책을 LRU, 빈도×비용, 다음 요청 예측, 비용 전용 규칙, 학습 요청 전체의 빈도×비용, 같은 정보의 계획 정책, Oracle(최적 하한)과 비교한다. 주 지표는 **요청당 합성 재로딩 비용**이다.

| | 링크 |
|---|---|
| 🎮 인터랙티브 시연 | [seacrab808.github.io/cache_RL_qlearning/demo](https://seacrab808.github.io/cache_RL_qlearning/demo/) |
| 📊 전체 결과 보고서 | [seacrab808.github.io/cache_RL_qlearning/reports/report.html](https://seacrab808.github.io/cache_RL_qlearning/reports/report.html) |
| 📁 학습된 Q표 | `results/main/q_tables/`, `results/sensitivity/q_tables/` (JSON) |

표 기반 Q-learning이므로 Q표 외의 별도 모델 파일은 없다.

## 📌 문제 설정

| 항목 | 내용 |
|---|---|
| 모델 | A(음성 인식), B(언어 모델), C(음성 합성) 역할의 가상 모델 3개, 크기 동일 |
| 캐시 | 슬롯 2개, 에피소드마다 빈 캐시에서 시작 |
| 요청열 | ABC·AB·BC 묶음을 같은 확률로 이어 붙인 500요청. 같은 요청열의 순서를 섞은 짝(모델별 요청 수 동일)도 함께 평가 |
| 비용 | 동일 100/100/100, 차등 50/150/300, 뒤집기 300/150/50 (합성 단위) |
| 상태 | 현재 요청, 캐시의 최근성 순서(LRU→MRU), 직전 두 요청 |
| 행동 | 가득 찬 미스에서 내보낼 상주 모델. 적중·빈 슬롯은 자동 처리 |
| 보상 | −(재로딩 비용)/100 |

가득 찬 미스에서는 어느 모델을 내보내도 **지금** 지불하는 비용은 같다. 선택의 차이는 다음 요청부터 나타나므로, 미래 비용을 고려하는 강화학습 문제가 된다.

```
캐시 [C, A] 에 B 요청 (A=50, B=150, C=300)
  C를 내보냄 → 현재 비용 150, 이후 3요청 포함 450
  A를 내보냄 → 현재 비용 150, 이후 3요청 포함 350
```

### 왜 실제 모델이 아니라 합성 모델·합성 비용인가

실제 모델을 적재해 측정하면 디스크·OS 페이지 캐시에 따른 로딩 시간 변동, 모델 크기 차이, 실행 환경 차이가 함께 섞인다. 그러면 정책 간 차이가 **비용 차이** 때문인지 **요청 순서**를 학습했기 때문인지 나누기 어렵다. 이 프로젝트는 두 요인을 따로 조작하도록 환경을 합성했다.
- 같은 요청열에 비용 매핑만 바꾼다(동일·차등·뒤집기) → 비용의 영향
- 같은 요청열의 순서만 섞는다(모델별 요청 수 유지) → 순서의 영향

대신 결과는 실제 기기의 지연 시간으로 옮길 수 없다.

## ⚖️ 비교 정책

| 정책 | 교체 규칙 |
|---|---|
| LRU | 가장 오래전에 쓴 모델을 내보낸다 |
| Frequency | 최근 W개 요청의 등장 횟수 × 비용이 가장 작은 모델 (W는 검증으로 선택) |
| Predictor | 학습 요청열에서 추정한 다음 요청 확률 × 비용이 가장 작은 모델 |
| CostOnly | 재로딩 비용이 가장 낮은 모델 (동점은 LRU) |
| TrainFreq | 학습 요청열 전체에서 센 요청 횟수 × 비용이 가장 작은 모델 |
| **Q** | 표 기반 Q-learning, γ ∈ {0, 0.9, 0.99} 중 검증으로 선택 |
| Q_no_history | Q에서 직전 두 요청을 상태에서 뺀 버전 |
| Plan3_d1 – d3 | Q와 같은 요청 정보로 다음 1–3요청의 기대 비용을 계산하는 계획 정책 |
| Oracle | 미래 요청을 모두 아는 동적 계획법. 최적 비용 하한 |

정책들은 쓰는 정보와 내다보는 범위로 나눌 수 있다.

| 범위 | 정책 |
|---|---|
| 요청 정보를 쓰지 않음 | LRU, CostOnly |
| 요청 통계만 사용 | Frequency(최근 W개), TrainFreq(학습 전체) |
| 다음 1요청 기대 비용 | Predictor, Plan3_d1 |
| 다음 2–3요청 기대 비용 (전이 확률 추정) | Plan3_d2, Plan3_d3 |
| 할인된 장기 보상을 경험으로 학습 (모델 프리) | Q |
| 미래 요청을 모두 앎 | Oracle |

Q-learning은 직접 구현했다. 하이퍼파라미터는 다음과 같다.
- 학습률 α = max(0.05, n<sup>−0.6</sup>)
- 탐험률 ε = max(0.05, 0.4·(1 − (e−1)/N))
- 미방문 Q값은 0, 동점은 A→B→C 순으로 깬다.

## 🧪 실험 설계

- 시드 10–19를 쓰고, 시드마다 학습 160 / 검증 12 / 평가 30 에피소드를 돌렸다. 파일럿은 시드 0–2이다.
- 학습·검증·평가 요청열은 서로 겹치지 않는다. 같은 시드·조건의 모든 정책은 같은 평가 요청열을 쓴다.
- 시드마다 30에피소드 평균을 낸 뒤, 10개 시드의 평균 또는 짝지은 차이에 95% t 신뢰구간을 적용했다.
- 비용 전용 정책, γ=0 행동 분석, 계획 깊이 비교, 학습 빈도 기준선은 주 실험 결과를 확인한 뒤 추가했다. 이 실험들은 같은 평가 요청열을 그대로 쓰며, Q는 다시 학습하지 않았다.

## 📈 주요 결과

> **한 줄 요약.** Q는 LRU보다 비용을 크게 줄였다. 하지만 학습 데이터에서 빈도를 추정하는 TrainFreq와 비교하면, 이 실험의 6개 조건 중 Q의 비용이 뚜렷하게 더 낮은 조건은 없었다. 이번 요청 생성기에서 Q 이익의 상당 부분은 **비용 차이**와 **모델별 요청 빈도**로 설명된다.

순서 유지 요청열의 요청당 평균 비용 (시드 10개 평균, 낮을수록 좋음)

| 정책 | 동일 비용 | A50/B150/C300 | A300/B150/C50 |
|---|---:|---:|---:|
| LRU | 57.523 | 95.794 | 95.930 |
| Frequency (최근 W개) | 40.309 | 58.337 | 60.439 |
| Predictor | 39.741 | 67.271 | 57.765 |
| CostOnly | 57.523 | 57.370 | 57.976 |
| **TrainFreq (학습 전체 빈도×비용)** | **38.508** | **57.370** | **57.976** |
| Plan3_d2 (2단계 계획) | 38.508 | 67.271 | 57.976 |
| **Q (검증 선택)** | **39.199** | **57.369** | **57.896** |
| Q (γ=0) | 56.966 | 57.370 | 127.817 |
| Oracle | 32.577 | 46.642 | 46.877 |

![순서 유지 조건의 정책별 비용](results/followup/figures/fig1_main_ordered_costs.png)

1. **차등 비용(A50/B150/C300)**
   - Q의 비용은 LRU보다 40.1%, Predictor보다 14.7% 낮았다.
   - 가장 싼 모델을 내보내는 CostOnly와의 차이는 −0.001 [−0.012, 0.010]으로 뚜렷하지 않았다.
   - 이 조건의 Q 이점은 비싼 C를 캐시에 남기는 비용 규칙으로 거의 재현된다.
2. **동일 비용: 학습 요청 전체의 빈도 기준선**
   - 동일 비용에서는 CostOnly가 LRU와 같아진다. Q는 LRU보다 18.324 [17.962, 18.686] 낮았다.
   - 하지만 학습 요청 전체에서 센 모델별 빈도 × 비용이 가장 작은 모델을 내보내는 TrainFreq와 비교하면 Q − TrainFreq = **+0.691 [0.337, 1.046]** 으로, TrainFreq 규칙의 비용이 더 낮았다. 섞은 요청열에서는 +0.085 [−0.123, 0.294]로 뚜렷하지 않았다.
   - 이유는 요청 생성기에 있다. B는 ABC·AB·BC 모든 묶음에 들어 있어 학습 요청의 약 43%를 차지하고, A와 C는 각각 약 28–29%다. 자주 요청되는 B를 우선 남기는 것만으로 같은 수준의 비용이 나온다.
   - TrainFreq는 2단계 계획 정책(Plan3_d2)과 순서 유지·동일 비용의 평가 에피소드 300개 전부에서 행동과 캐시 상태까지 같았다.
   - 차등·뒤집기 비용에서는 빈도 차이(약 1.5배)보다 비용 차이(최대 6배)가 커서 TrainFreq가 CostOnly와 같은 행동을 한다.
3. **γ=0의 동작**
   - 학습 후 가득 찬 미스에서 두 행동의 Q값이 정확히 −비용/100으로 같아진다.
   - 그래서 동점 규칙대로 ID가 앞선 모델을 내보낸다. 평가의 가득 찬 미스에서 100% 일치했다.
   - A가 가장 싼 매핑에서는 이것이 CostOnly와 같다. 비용을 뒤집으면 가장 비싼 A를 내보내 비용이 127.817로 커진다.
4. **비용 뒤집기(A300/B150/C50)**: 차이가 뚜렷하지 않았다.
   - Q − CostOnly: −0.080 [−0.243, 0.082]
   - Q − Predictor: 0.131 [−0.007, 0.269]
5. **명시적 요청 기록**
   - 직전 두 요청을 상태에 추가한 효과는 여섯 조건 모두에서 뚜렷하지 않았다.
   - 요청을 처리하면 그 모델이 캐시의 MRU가 되므로, 가득 찬 미스 상태에서 「직전 요청」은 항상 캐시의 MRU와 같다. Q_no_history도 캐시 순서를 보므로 직전 요청을 이미 알고 있다. 따라서 이 비교는 명시적 기록의 **추가** 효과(한 요청 더 앞의 정보)를 측정한다.

![동일 비용에서의 강한 기준선 비교](results/followup/figures/fig6_equal_cost_baselines.png)

> 모든 비용은 합성 값이며, 실제 기기의 지연 시간으로 해석할 수 없다. 비용 전용·γ=0 분석·계획 깊이·학습 빈도 기준선은 주 실험 결과를 확인한 뒤 추가한 사후 비교다. 구간에 0이 포함된 비교는 "차이가 뚜렷하지 않다"로만 해석하며 통계적 동등성을 뜻하지 않는다. 세부 표·그림·신뢰구간은 [보고서](https://seacrab808.github.io/cache_RL_qlearning/reports/report.html)를 참고한다.

### 발표에서 구분할 두 효과

**순서가 있을 때 Q가 LRU보다 더 유리해지는가?** 동일 비용에서 Q의 요청당 절감액은 순서 유지에서 18.324, 섞기에서 3.042였다. 그러나 전체 학습 빈도를 이용하는 TrainFreq를 기준으로 하면 Q가 오히려 순서 유지에서 0.691, 섞기에서 0.085 더 비쌌다. B가 세 템플릿에 모두 등장해 전체 빈도만으로도 B를 우선 보존할 수 있다.

**직전 두 요청을 상태에 추가한 덕분인가?** 최근성 순 캐시를 그대로 둔 기록 제거 Q와 비교하면, 명시적 기록의 이익이 순서 유지에서 더 크다는 근거는 세 비용 매핑 모두 명확하지 않았다.

| 비교 기준 | 동일 비용 | C가 비쌈 | A가 비쌈 |
|---|---:|---:|---:|
| LRU | +15.282 [14.851, 15.713] | +19.646 [19.297, 19.996] | +19.283 [18.650, 19.916] |
| TrainFreq | −0.606 [−1.062, −0.150] | +0.001 [−0.010, 0.012] | +0.079 [−0.084, 0.242] |
| 기록 제거 Q | −0.098 [−0.665, 0.469] | +0.005 [−0.005, 0.014] | +0.062 [−0.105, 0.229] |

표는 각 시드에서 **(기준 비용 − Q 비용)의 순서 유지 값에서 섞기 값을 뺀 차이**다. 양수면 순서를 유지할 때 Q의 상대적 절감폭이 더 크다. 괄호는 10개 시드의 짝지은 95% t 구간이다. 순서를 섞으면 인접 반복도 달라지므로 예측 가능성만의 인과 효과로 해석하기 어렵다. 기존 평가 결과를 재사용한 탐색적 분석이며 다중 비교 보정은 하지 않았다. `python order_effect.py`로 [예측 정책을 포함한 전체 표](results/order_effect.csv)를 재생성할 수 있다.

## 🎮 인터랙티브 시연

[`demo/index.html`](demo/index.html)은 실험에 실제로 쓴 요청열과 저장된 Q표를 브라우저에서 재생한다.

- **조건 선택**: 요청 순서 2가지 × 비용 3가지
- **에피소드 재생**: 시드 10, 평가 에피소드 0(500요청)
  - LRU, 비용 전용, 학습 빈도×비용, 다음 요청 예측, 선택 Q, Q γ=0, Oracle의 캐시 상태와 누적 비용을 한 걸음씩 비교한다.
  - "다음 갈림길" 버튼은 정책의 선택이 갈리는 지점으로 이동한다.
- **재현 확인**: 재생한 일곱 정책의 총비용이 `metrics.csv`의 저장값과 같은지 페이지가 직접 확인한다.
- **Q표 들여다보기**: 현재 상태에서 각 퇴출 행동의 Q값과 실제 선택을 보여 준다.
- **브라우저 학습**: 같은 학습 요청열로 γ를 바꿔 Q-learning을 처음부터 돌리고 검증 비용 곡선을 그린다.
  - 난수 생성기가 Python과 달라 결과가 저장된 Q표와 똑같지는 않다.

로컬에서 볼 때는 `demo/index.html`을 브라우저로 바로 열거나, 저장소 루트에서 `python -m http.server`를 실행한 뒤 `http://localhost:8000/demo/`로 접속한다. 시연 데이터(`demo/data.js`)는 `python build_demo.py`로 다시 만든다.

## ▶️ 실행 방법

Python 3.12 이상이 필요하다. 실험과 테스트는 표준 라이브러리만 쓰고, 그림 생성에만 matplotlib이 필요하다. 모든 명령은 저장소 루트에서 실행한다.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### 실험 재현

`run`은 이미 결과가 있는 폴더를 덮어쓰지 않으므로 새 폴더를 지정한다.

```powershell
python cache_rl.py run --config configs/pilot.json --out results/pilot_new
python cache_rl.py run --config configs/main.json --out results/main_new
python cache_rl.py run --config configs/sensitivity.json --out results/sensitivity_new
python validate_results.py --out results/main_new
python validate_results.py --out results/sensitivity_new
python plot_results.py --out results/main_new
python plot_results.py --out results/sensitivity_new
```

추가 실험(CostOnly, TrainFreq, γ=0 행동 분석, 계획 깊이)은 주 실험 결과 폴더의 요청열과 Q표를 사용한다. `--main`, `--sensitivity`를 생략하면 저장소의 `results/main`, `results/sensitivity`를 쓴다.

```powershell
python followup.py run --out results/followup_new --main results/main_new --sensitivity results/sensitivity_new
python followup.py validate --out results/followup_new
python plot_followup.py --out results/followup_new
```

`run_pipeline.ps1`은 위 과정을 한 번에 실행한다.

### 저장된 결과에서 표·그림·보고서·시연 다시 만들기

```powershell
python cache_rl.py summarize --out results/main
python plot_results.py --out results/main
python plot_followup.py --out results/followup
python derive_diagnostics.py
python build_report.py
python build_demo.py
```

### ⏱️ 실행 시간 (노트북 CPU)

| 실험 | 경과 시간 |
|---|---:|
| 파일럿 | 94.4초 |
| 본실험 | 578.8초 |
| 비용 민감도 | 324.5초 |
| 추가 실험 | 156.0초 |

## ✅ 검증

- 자동 테스트 18개가 모두 통과했다 (기록: `tests/verification.txt`).
  - 5단계 수기 검산: LRU 총비용 650(미스 4회), Oracle 500
  - 길이 1–7인 요청열 3,279개 전부에서 동적 계획법 결과 = 완전탐색 결과, 모든 정책의 비용 ≥ 최적 비용
  - 캐시 불변식, 잘못된 행동 거부, 미래 요청에 대한 인과성, 평가 중 Q표 불변, 시드 재현성
  - CostOnly·TrainFreq의 퇴출·동점 규칙, 동일 비용에서 CostOnly = LRU, γ=0의 Q값과 동점 처리
- `validate_results.py`는 저장된 결과를 다시 확인한다.
  - 요청열을 다시 생성하고, 분할 간 중복이 없는지 확인한다.
  - 모델별 미스 비용의 합이 총비용과 같은지, Oracle을 다시 계산해도 같은지 확인한다.
  - 저장된 Q표로 평가 결과를 재현한다 (본실험 2,400 · 민감도 1,200 에피소드).
- `followup.py validate`의 확인 결과:
  - 추가 정책 중 비용이 Oracle보다 낮은 행: 0개
  - 미스 비용 합 불일치: 0개
  - 동일 비용에서 CostOnly와 LRU: 300,000요청 모두 일치
  - 순서 유지·동일 비용에서 TrainFreq와 Plan3_d2: 평가 에피소드 300개 모두 행동·캐시 일치
- 원본 결과 폴더 경로는 POSIX 형식으로 저장하고, 해시는 줄바꿈(CRLF/LF)을 통일해 비교한다. Windows와 Linux 복제본 모두에서 같은 검증이 통과하도록 하기 위함이다.

## 🗂️ 프로젝트 구조

```
cache_RL_qlearning/
├── 🐍 cache_rl.py             환경, 정책(LRU·Frequency·Predictor·Q), Oracle, 실험 실행·요약
├── 🐍 followup.py             추가 실험: CostOnly, TrainFreq, 계획 정책, γ=0 행동 분석, 검증
├── 🐍 validate_results.py     저장된 결과 검증
├── 🐍 plot_results.py         주 실험 그림
├── 🐍 plot_followup.py        추가 실험 그림
├── 🐍 derive_diagnostics.py   요청열 엔트로피, γ별 비교, 사례 비용 등 보조 CSV
├── 🐍 build_report.py         reports/report.html 생성
├── 🐍 build_demo.py           demo/data.js 생성
├── 📜 run_pipeline.ps1        전체 실험·검증·그림 일괄 실행
├── 📄 PROTOCOL.md             평가 전에 고정한 실험 사양
├── 📁 configs/                파일럿·본실험·민감도 설정
├── 📁 tests/                  단위 테스트와 실행 기록
├── 📁 results/
│   ├── 📁 pilot/ main/ sensitivity/
│   │       metrics.csv(에피소드별), summary.csv, paired_comparisons.csv,
│   │       q_tables/, figures/, workloads.csv, validation.json 등
│   └── 📁 followup/           추가 실험 지표, 행동 분석 CSV, γ=0 Q표, 그림
├── 📁 reports/                결과 보고서(report.html)와 템플릿
└── 📁 demo/                   인터랙티브 시연 페이지(index.html, data.js)
```

## ⚠️ 한계

- 3모델·2슬롯, 동일한 모델 크기, 고정 합성 비용, 한 종류의 요청 생성기에서 얻은 결과다.
- 실제 메모리 관리, 모델 로딩 시간, I/O 변동, 사용자 지연, 정책 실행 오버헤드는 측정하지 않았다.
- 학습량은 CPU 예산에 맞춰 정했으며, 수렴을 보장하지 않는다.
- 여러 비교의 신뢰구간을 보고하지만, 다중 비교 보정은 하지 않았다.
- 요청 생성기에서 B가 모든 묶음에 등장해 전역 인기도 차이가 크다. 이 차이만으로 동일 비용 조건의 이익 대부분을 설명할 수 있었다. 요청 순서 자체의 가치는 전역 빈도가 같은 요청열에서 따로 확인해야 한다.
  - 후속 실험 후보: 3모델·2슬롯을 유지하고, 에피소드 전체의 A/B/C 요청 수는 같지만 구간마다 자주 쓰는 모델 쌍이 바뀌는 요청열(과 섞기 짝)을 새 시드에서 만들어 TrainFreq·Predictor·Plan3_d2·Q를 비교한다.
- **표 기반 Q-learning을 쓴 이유**
  - 상태는 (요청, 캐시 순서, 직전 두 요청)이다. 도달 가능한 상태는 75개이고, 그중 행동을 고르는 가득 찬 미스 상태는 18개다.
  - 저장된 선택 Q표 60개(6조건 × 10시드)는 상태 22–75개, 가득 찬 미스 상태 8–18개를 방문했다.
  - 그래서 함수 근사 없이 모든 상태–행동 값을 표에 정확히 저장할 수 있다.
  - 표의 값을 직접 읽을 수 있어서 γ=0에서 Q값이 −비용/100으로 같아지는 동작을 확인할 수 있었다.
  - DQN 같은 신경망 근사는 이 규모에서는 필요하지 않다고 판단했다. 대신 모델 수·슬롯 수가 커져 상태를 열거하기 어려운 환경에서 검토할 후속 과제로 남긴다. 이번 실험에서는 비교하지 않았다.
