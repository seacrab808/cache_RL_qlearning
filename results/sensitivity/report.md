# 실험 결과 (CSV에서 자동 생성)

단위: 합성 재로딩 비용/요청. CI는 독립 학습 시드의 평균에 대한 95% t 구간. 음의 Q−비교정책 차이는 Q의 비용이 낮음을 뜻한다.

|조건|정책|평균 [95% CI]|최적 대비 차이|
|---|---|---:|---:|
|ordered_reversed|Frequency|60.439 [60.051, 60.827]|13.563|
|ordered_reversed|LRU|95.930 [95.572, 96.289]|49.054|
|ordered_reversed|Oracle|46.877 [46.730, 47.024]|0.000|
|ordered_reversed|Predictor|57.765 [57.493, 58.038]|10.889|
|ordered_reversed|Q|57.896 [57.613, 58.179]|11.019|
|ordered_reversed|Q_no_history|57.961 [57.667, 58.255]|11.085|
|shuffled_reversed|Frequency|40.526 [40.320, 40.732]|10.509|
|shuffled_reversed|LRU|53.668 [53.214, 54.122]|23.651|
|shuffled_reversed|Oracle|30.017 [29.868, 30.167]|0.000|
|shuffled_reversed|Predictor|34.919 [34.655, 35.183]|4.902|
|shuffled_reversed|Q|34.917 [34.654, 35.181]|4.900|
|shuffled_reversed|Q_no_history|34.921 [34.659, 35.182]|4.903|

|조건|짝지은 비교|평균 차이 [95% CI]|판정|
|---|---|---:|---|
|ordered_reversed|Q - LRU|-38.034 [-38.423, -37.646]|Q 비용 낮음|
|ordered_reversed|Q - Frequency|-2.543 [-2.760, -2.326]|Q 비용 낮음|
|ordered_reversed|Q - Predictor|0.131 [-0.007, 0.269]|우열 불명확|
|ordered_reversed|Q - Q_no_history|-0.065 [-0.231, 0.101]|우열 불명확|
|ordered_reversed|Q - Q_gamma0|-69.921 [-70.707, -69.135]|Q 비용 낮음|
|ordered_reversed|Q - Q_gamma0.9|-0.008 [-0.026, 0.010]|우열 불명확|
|ordered_reversed|Q - Q_gamma0.99|0.000 [0.000, 0.000]|우열 불명확|
|ordered_reversed|fixed gamma 0: Q - Q_no_history|0.000 [0.000, 0.000]|우열 불명확|
|ordered_reversed|fixed gamma 0.9: Q - Q_no_history|-0.072 [-0.236, 0.091]|우열 불명확|
|ordered_reversed|fixed gamma 0.99: Q - Q_no_history|0.007 [-0.009, 0.023]|우열 불명확|
|shuffled_reversed|Q - LRU|-18.751 [-19.269, -18.233]|Q 비용 낮음|
|shuffled_reversed|Q - Frequency|-5.609 [-5.844, -5.373]|Q 비용 낮음|
|shuffled_reversed|Q - Predictor|-0.002 [-0.005, 0.002]|우열 불명확|
|shuffled_reversed|Q - Q_no_history|-0.003 [-0.011, 0.004]|우열 불명확|
|shuffled_reversed|Q - Q_gamma0|-42.218 [-43.002, -41.433]|Q 비용 낮음|
|shuffled_reversed|Q - Q_gamma0.9|-0.002 [-0.005, 0.002]|우열 불명확|
|shuffled_reversed|Q - Q_gamma0.99|-7.267 [-11.764, -2.770]|Q 비용 낮음|
|shuffled_reversed|fixed gamma 0: Q - Q_no_history|0.000 [0.000, 0.000]|우열 불명확|
|shuffled_reversed|fixed gamma 0.9: Q - Q_no_history|0.000 [0.000, 0.000]|우열 불명확|
|shuffled_reversed|fixed gamma 0.99: Q - Q_no_history|6.478 [2.204, 10.752]|Q 비용 높음|

## 고정 예시 사례

|조건|단계(0부터)|주변 요청(앞뒤 최대 3)|정책|처리 전|퇴출|처리 후|현재 비용|동일 시작 캐시|
|---|---:|---|---|---|---|---|---:|---|
|ordered_reversed|2|BCABAB|LRU|BC|B|CA|300|True|
|ordered_reversed|2|BCABAB|Q|BC|C|BA|300|True|
|shuffled_reversed|14|CABCAAC|LRU|AB|A|BC|50|True|
|shuffled_reversed|14|CABCAAC|Q|AB|B|AC|50|True|
