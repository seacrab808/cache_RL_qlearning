# 실제 실행 기록

날짜: 2026-12-01 (Asia/Seoul). 기존 저장소가 비어 있음을 확인한 뒤 파일을 생성했다. 모델 다운로드·GPU·Pi·외부 추론 API를 사용하지 않았다. 알고리즘은 직접 구현했다.

실제 Python 실행 파일: `C:\Users\YUNA\AppData\Local\Python\bin\python.exe` (Python 3.14.7). 기본 `python`은 Windows Store 별칭으로 실패했으므로 실제 실행 파일을 사용했다. matplotlib은 저장소 `.deps`에 설치했다. 첫 네트워크 설치 시 DNS 제한으로 실패했고 승인된 네트워크 실행에서 설치가 완료됐다. 패키지 버전은 environment.txt에 있다.

## 실제 실행한 주요 명령

아래 `$TaskPython`은 실제 사용한 긴 실행 파일 경로를 읽기 쉽게 표기한 변수다. 같은 명령을 PowerShell에서 실행할 수 있다. 이미 생성된 결과 폴더는 새 이름으로 바꿔야 한다.

```powershell
$TaskPython = 'C:\Users\YUNA\AppData\Local\Python\bin\python.exe'
& $TaskPython -m pip install --target .deps -r requirements.txt
& $TaskPython -m unittest discover -s tests -v
& $TaskPython cache_rl.py run --config configs/pilot.json --out results/pilot
& $TaskPython plot_results.py --out results/pilot
& $TaskPython cache_rl.py run --config configs/main.json --out results/main *> results/main_execution.txt
& $TaskPython validate_results.py --out results/main
& $TaskPython plot_results.py --out results/main
& $TaskPython cache_rl.py run --config configs/sensitivity.json --out results/sensitivity *> results/sensitivity_execution.txt
& $TaskPython validate_results.py --out results/sensitivity
& $TaskPython cache_rl.py summarize --out results/main
& $TaskPython cache_rl.py summarize --out results/sensitivity
& $TaskPython plot_results.py --out results/sensitivity
& $TaskPython build_discussion.py
& $TaskPython -m py_compile cache_rl.py plot_results.py validate_results.py build_discussion.py
& $TaskPython -m pip list --path .deps --format=freeze > environment.txt
```

## 측정 시간

|실험|경과 시간(초)|프로세스 CPU 시간(초)|
|---|---:|---:|
|pilot|94.398|별도 미측정|
|main|578.848|568.344|
|sensitivity|324.458|316.891|

세 실험 엔진의 경과 시간 합: 997.704초 (16.63분). 설치·테스트·그림·사후 검증·문서 작성 시간은 이 합에 포함하지 않는다. 메타데이터의 실험 시간은 결과 수집까지이며 표 생성 이후 작업을 포함하지 않는다.

## 검증 결과

최종 unittest 12개 모두 통과. 기록: tests/final_verification.txt. 기본 검산 LRU=650/4미스, Oracle=500. 세 비용 매핑의 길이 1~7 전체 요청열에서 DP=독립 완전탐색, 온라인 정책 비용≥최적. γ=0/종료 보상, 불변식·불가능 행동, 미래 접미부 인과성, 평가 Q표 불변, 동일 시드 파이프라인 CSV 재현, 예측기와 빈도 정책 경계 처리 검사를 포함한다.

- main: PASS, 지표 14,400행, 요청열 짝 2,020개, 선택 Q표 재실행 2,400에피소드 일치. 저장 요청열의 시드 재생성·모델 수·분할 중복·최적 비용 재계산·검증 선택도 확인.
- sensitivity: PASS, 지표 7,200행, 요청열 짝 2,020개, 선택 Q표 재실행 1,200에피소드 일치. 저장 요청열의 시드 재생성·모델 수·분할 중복·최적 비용 재계산·검증 선택도 확인.

그림 1~3의 PNG를 직접 열어 축·범례·CI·정책 라벨이 읽히는지 확인했다. 상세 수치·세 효과의 해석·한계는 ANALYSIS.md, 9장 발표 초안은 slides_draft.md에 있다.
