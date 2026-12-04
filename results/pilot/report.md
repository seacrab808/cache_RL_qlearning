# 실험 결과 (CSV에서 자동 생성)

단위: 합성 재로딩 비용/요청. CI는 독립 학습 시드의 평균에 대한 95% t 구간. 음의 Q−비교정책 차이는 Q의 비용이 낮음을 뜻한다.

|조건|정책|평균 [95% CI]|최적 대비 차이|
|---|---|---:|---:|
|ordered_equal|Frequency|40.356 [39.651, 41.060]|7.772|
|ordered_equal|LRU|57.317 [56.993, 57.640]|24.733|
|ordered_equal|Oracle|32.583 [32.312, 32.855]|0.000|
|ordered_equal|Predictor|39.972 [39.416, 40.528]|7.389|
|ordered_equal|Q|39.417 [36.982, 41.851]|6.833|
|ordered_equal|Q_no_history|39.500 [36.917, 42.083]|6.917|
|ordered_weighted|Frequency|58.753 [56.728, 60.778]|11.806|
|ordered_weighted|LRU|95.444 [94.837, 96.052]|48.497|
|ordered_weighted|Oracle|46.947 [46.129, 47.765]|0.000|
|ordered_weighted|Predictor|67.003 [66.514, 67.492]|20.056|
|ordered_weighted|Q|57.764 [56.565, 58.963]|10.817|
|ordered_weighted|Q_no_history|57.778 [56.600, 58.955]|10.831|
|shuffled_equal|Frequency|31.483 [30.179, 32.788]|9.533|
|shuffled_equal|LRU|32.417 [29.682, 35.151]|10.467|
|shuffled_equal|Oracle|21.950 [20.321, 23.579]|0.000|
|shuffled_equal|Predictor|29.022 [27.715, 30.329]|7.072|
|shuffled_equal|Q|29.644 [27.335, 31.953]|7.694|
|shuffled_equal|Q_no_history|29.017 [27.702, 30.331]|7.067|
|shuffled_weighted|Frequency|39.475 [36.361, 42.589]|8.894|
|shuffled_weighted|LRU|54.103 [49.116, 59.089]|23.522|
|shuffled_weighted|Oracle|30.581 [28.722, 32.439]|0.000|
|shuffled_weighted|Predictor|35.150 [34.167, 36.133]|4.569|
|shuffled_weighted|Q|35.150 [34.167, 36.133]|4.569|
|shuffled_weighted|Q_no_history|35.150 [34.167, 36.133]|4.569|

|조건|짝지은 비교|평균 차이 [95% CI]|판정|
|---|---|---:|---|
|ordered_equal|Q - LRU|-17.900 [-20.127, -15.673]|Q 비용 낮음|
|ordered_equal|Q - Frequency|-0.939 [-2.861, 0.984]|우열 불명확|
|ordered_equal|Q - Predictor|-0.556 [-2.434, 1.323]|우열 불명확|
|ordered_equal|Q - Q_no_history|-0.083 [-0.442, 0.275]|우열 불명확|
|ordered_equal|Q - Q_gamma0|-17.950 [-20.451, -15.449]|Q 비용 낮음|
|ordered_equal|Q - Q_gamma0.9|0.000 [0.000, 0.000]|우열 불명확|
|ordered_equal|Q - Q_gamma0.99|-5.478 [-13.681, 2.725]|우열 불명확|
|ordered_weighted|Q - LRU|-37.681 [-39.362, -36.000]|Q 비용 낮음|
|ordered_weighted|Q - Frequency|-0.989 [-1.820, -0.158]|Q 비용 낮음|
|ordered_weighted|Q - Predictor|-9.239 [-10.843, -7.635]|Q 비용 낮음|
|ordered_weighted|Q - Q_no_history|-0.014 [-0.074, 0.046]|우열 불명확|
|ordered_weighted|Q - Q_gamma0|-0.014 [-0.074, 0.046]|우열 불명확|
|ordered_weighted|Q - Q_gamma0.9|-2.847 [-15.080, 9.385]|우열 불명확|
|ordered_weighted|Q - Q_gamma0.99|-12.817 [-26.979, 1.345]|우열 불명확|
|shuffled_equal|Q - LRU|-2.772 [-5.559, 0.014]|우열 불명확|
|shuffled_equal|Q - Frequency|-1.839 [-3.663, -0.015]|Q 비용 낮음|
|shuffled_equal|Q - Predictor|0.622 [-0.771, 2.015]|우열 불명확|
|shuffled_equal|Q - Q_no_history|0.628 [-0.742, 1.997]|우열 불명확|
|shuffled_equal|Q - Q_gamma0|-5.089 [-7.082, -3.096]|Q 비용 낮음|
|shuffled_equal|Q - Q_gamma0.9|0.000 [0.000, 0.000]|우열 불명확|
|shuffled_equal|Q - Q_gamma0.99|-3.706 [-5.859, -1.553]|Q 비용 낮음|
|shuffled_weighted|Q - LRU|-18.953 [-22.971, -14.935]|Q 비용 낮음|
|shuffled_weighted|Q - Frequency|-4.325 [-6.495, -2.155]|Q 비용 낮음|
|shuffled_weighted|Q - Predictor|0.000 [0.000, 0.000]|우열 불명확|
|shuffled_weighted|Q - Q_no_history|0.000 [0.000, 0.000]|우열 불명확|
|shuffled_weighted|Q - Q_gamma0|0.000 [0.000, 0.000]|우열 불명확|
|shuffled_weighted|Q - Q_gamma0.9|0.000 [0.000, 0.000]|우열 불명확|
|shuffled_weighted|Q - Q_gamma0.99|-8.628 [-14.380, -2.876]|Q 비용 낮음|

## 고정 예시 사례

|조건|단계(0부터)|주변 요청(앞뒤 최대 3)|정책|처리 전|퇴출|처리 후|현재 비용|동일 시작 캐시|
|---|---:|---|---|---|---|---|---:|---|
|ordered_equal|3|ABCABBC|LRU|BC|B|CA|100|True|
|ordered_equal|3|ABCABBC|Q|BC|C|BA|100|True|
|ordered_weighted|2|ABCABB|LRU|AB|A|BC|300|True|
|ordered_weighted|2|ABCABB|Q|AB|B|AC|300|True|
|shuffled_equal|8|BBACBBC|LRU|BA|B|AC|100|True|
|shuffled_equal|8|BBACBBC|Q|BA|A|BC|100|True|
|shuffled_weighted|2|CBABBB|LRU|CB|C|BA|50|True|
|shuffled_weighted|2|CBABBB|Q|CB|B|CA|50|True|
