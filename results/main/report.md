# 실험 결과 (CSV에서 자동 생성)

단위: 합성 재로딩 비용/요청. CI는 독립 학습 시드의 평균에 대한 95% t 구간. 음의 Q−비교정책 차이는 Q의 비용이 낮음을 뜻한다.

|조건|정책|평균 [95% CI]|최적 대비 차이|
|---|---|---:|---:|
|ordered_equal|Frequency|40.309 [40.134, 40.483]|7.732|
|ordered_equal|LRU|57.523 [57.301, 57.745]|24.947|
|ordered_equal|Oracle|32.577 [32.452, 32.702]|0.000|
|ordered_equal|Predictor|39.741 [39.518, 39.964]|7.165|
|ordered_equal|Q|39.199 [38.808, 39.591]|6.623|
|ordered_equal|Q_no_history|39.011 [38.583, 39.440]|6.435|
|ordered_weighted|Frequency|58.337 [58.041, 58.633]|11.695|
|ordered_weighted|LRU|95.794 [95.412, 96.175]|49.151|
|ordered_weighted|Oracle|46.642 [46.467, 46.818]|0.000|
|ordered_weighted|Predictor|67.271 [67.001, 67.540]|20.628|
|ordered_weighted|Q|57.369 [57.118, 57.620]|10.727|
|ordered_weighted|Q_no_history|57.374 [57.123, 57.625]|10.731|
|shuffled_equal|Frequency|31.107 [30.822, 31.391]|9.344|
|shuffled_equal|LRU|32.059 [31.814, 32.304]|10.296|
|shuffled_equal|Oracle|21.763 [21.631, 21.894]|0.000|
|shuffled_equal|Predictor|28.929 [28.692, 29.166]|7.167|
|shuffled_equal|Q|29.017 [28.715, 29.318]|7.254|
|shuffled_equal|Q_no_history|28.927 [28.687, 29.167]|7.164|
|shuffled_weighted|Frequency|39.301 [39.020, 39.582]|9.259|
|shuffled_weighted|LRU|53.603 [53.194, 54.013]|23.562|
|shuffled_weighted|Oracle|30.042 [29.848, 30.235]|0.000|
|shuffled_weighted|Predictor|34.825 [34.540, 35.110]|4.783|
|shuffled_weighted|Q|34.825 [34.540, 35.110]|4.783|
|shuffled_weighted|Q_no_history|34.825 [34.540, 35.110]|4.783|

|조건|짝지은 비교|평균 차이 [95% CI]|판정|
|---|---|---:|---|
|ordered_equal|Q - LRU|-18.324 [-18.686, -17.962]|Q 비용 낮음|
|ordered_equal|Q - Frequency|-1.109 [-1.527, -0.692]|Q 비용 낮음|
|ordered_equal|Q - Predictor|-0.542 [-1.012, -0.072]|Q 비용 낮음|
|ordered_equal|Q - Q_no_history|0.188 [-0.352, 0.728]|우열 불명확|
|ordered_equal|Q - Q_gamma0|-17.767 [-18.259, -17.274]|Q 비용 낮음|
|ordered_equal|Q - Q_gamma0.9|-0.113 [-0.368, 0.142]|우열 불명확|
|ordered_equal|Q - Q_gamma0.99|-1.815 [-4.507, 0.876]|우열 불명확|
|ordered_equal|fixed gamma 0: Q - Q_no_history|0.000 [0.000, 0.000]|우열 불명확|
|ordered_equal|fixed gamma 0.9: Q - Q_no_history|-0.099 [-0.665, 0.468]|우열 불명확|
|ordered_equal|fixed gamma 0.99: Q - Q_no_history|1.733 [-0.945, 4.411]|우열 불명확|
|ordered_weighted|Q - LRU|-38.425 [-38.841, -38.008]|Q 비용 낮음|
|ordered_weighted|Q - Frequency|-0.968 [-1.136, -0.800]|Q 비용 낮음|
|ordered_weighted|Q - Predictor|-9.902 [-10.234, -9.570]|Q 비용 낮음|
|ordered_weighted|Q - Q_no_history|-0.005 [-0.014, 0.005]|우열 불명확|
|ordered_weighted|Q - Q_gamma0|-0.001 [-0.012, 0.010]|우열 불명확|
|ordered_weighted|Q - Q_gamma0.9|-1.500 [-3.992, 0.992]|우열 불명확|
|ordered_weighted|Q - Q_gamma0.99|-2.137 [-4.813, 0.540]|우열 불명확|
|ordered_weighted|fixed gamma 0: Q - Q_no_history|0.000 [0.000, 0.000]|우열 불명확|
|ordered_weighted|fixed gamma 0.9: Q - Q_no_history|0.607 [-0.428, 1.642]|우열 불명확|
|ordered_weighted|fixed gamma 0.99: Q - Q_no_history|1.213 [-2.498, 4.924]|우열 불명확|
|shuffled_equal|Q - LRU|-3.042 [-3.317, -2.767]|Q 비용 낮음|
|shuffled_equal|Q - Frequency|-2.090 [-2.417, -1.763]|Q 비용 낮음|
|shuffled_equal|Q - Predictor|0.087 [-0.115, 0.290]|우열 불명확|
|shuffled_equal|Q - Q_no_history|0.090 [-0.112, 0.292]|우열 불명확|
|shuffled_equal|Q - Q_gamma0|-5.416 [-5.694, -5.138]|Q 비용 낮음|
|shuffled_equal|Q - Q_gamma0.9|0.000 [0.000, 0.000]|우열 불명확|
|shuffled_equal|Q - Q_gamma0.99|-2.665 [-3.260, -2.069]|Q 비용 낮음|
|shuffled_equal|fixed gamma 0: Q - Q_no_history|0.000 [0.000, 0.000]|우열 불명확|
|shuffled_equal|fixed gamma 0.9: Q - Q_no_history|0.090 [-0.112, 0.292]|우열 불명확|
|shuffled_equal|fixed gamma 0.99: Q - Q_no_history|0.966 [-0.553, 2.485]|우열 불명확|
|shuffled_weighted|Q - LRU|-18.778 [-19.213, -18.344]|Q 비용 낮음|
|shuffled_weighted|Q - Frequency|-4.476 [-4.667, -4.284]|Q 비용 낮음|
|shuffled_weighted|Q - Predictor|0.000 [0.000, 0.000]|우열 불명확|
|shuffled_weighted|Q - Q_no_history|0.000 [0.000, 0.000]|우열 불명확|
|shuffled_weighted|Q - Q_gamma0|0.000 [0.000, 0.000]|우열 불명확|
|shuffled_weighted|Q - Q_gamma0.9|0.000 [0.000, 0.000]|우열 불명확|
|shuffled_weighted|Q - Q_gamma0.99|-7.862 [-11.699, -4.024]|Q 비용 낮음|
|shuffled_weighted|fixed gamma 0: Q - Q_no_history|0.000 [0.000, 0.000]|우열 불명확|
|shuffled_weighted|fixed gamma 0.9: Q - Q_no_history|0.000 [0.000, 0.000]|우열 불명확|
|shuffled_weighted|fixed gamma 0.99: Q - Q_no_history|7.134 [3.525, 10.743]|Q 비용 높음|

## 고정 예시 사례

|조건|단계(0부터)|주변 요청(앞뒤 최대 3)|정책|처리 전|퇴출|처리 후|현재 비용|동일 시작 캐시|
|---|---:|---|---|---|---|---|---:|---|
|ordered_equal|2|BCABAB|LRU|BC|B|CA|100|True|
|ordered_equal|2|BCABAB|Q|BC|C|BA|100|True|
|ordered_weighted|3|BCABABC|LRU|CA|C|AB|150|True|
|ordered_weighted|3|BCABABC|Q|CA|A|CB|150|True|
|shuffled_equal|8|BBACAAC|LRU|BA|B|AC|100|True|
|shuffled_equal|8|BBACAAC|Q|BA|A|BC|100|True|
|shuffled_weighted|8|BBACAAC|LRU|BA|B|AC|300|True|
|shuffled_weighted|8|BBACAAC|Q|BA|A|BC|300|True|
