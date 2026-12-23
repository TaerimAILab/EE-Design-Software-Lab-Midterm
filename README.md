# 4b 확장 전략 백테스트 코드

변동성 예측(GARCH)으로 델타를 조절하는 **엔진**과, 종목을 고르고 바꾸는 **하네스**(그린라이트 · 손절/횡보 탈출 · 퍼플라이트 재진입 · 교체)로 된 급등주 운용 전략의 백테스트입니다.
과거 데이터 시뮬레이션이며 투자 권유가 아닙니다.

## 파일

| 파일 | 역할 |
|---|---|
| `locust.py` | **엔진 + 하네스 본체.** `run()` 한 함수가 백테스트 전체를 돌린다. 슬롯 4개, 그린라이트 선별, 델타 조절, 손절, 횡보 탈출(vx), 재진입 관문(reentry_ok), 교체(swap), 현금 규칙(pool) |
| `pocket.py` | **최종 모델.** 델타 상한 2 + 현금 주머니. 중간발표 모델·딥러닝 대조군·QQQ와 비교하고 발표 숫자와 대조 |
| `final/` | 딥러닝(GRU) 대조군, 봉인·워크포워드·가상 시장 검증, 데이터 출처 증명 |
| `garch_panel.py` | 종목별 GARCH(1,1) 예측 변동성 패널 생성 (매년 말 재추정, t일 종가 → t+1 예측) |
| `locust_layers.py` | 방향 보정(σ̂⁻ = σ̂·√clip(2·하락제곱합/전체, 0.25, 2))과 20일선 추세 배수(1.25/0.75) 정의. 비교 전략 1~4b |
| `locust_volexit.py` | 횡보 탈출 규칙(변동성 크기+방향)과 그 판별 검증 |
| `locust_4b_ab.py` | 4b-a(횡보 탈출) × 4b-b(재진입 관문) 조합 비교. 추세 3중(TREND_OK) 정의 |
| `locust_4b_c.py`, `locust_4b_c_sell.py` | 4b-c 교체 규칙: 사 오는 범위(C1 판 종목만 / C2 전체), 파는 조건 비교 |
| `locust_compare_all.py` | 최종 비교표: 전략 1~4b·4b 확장 vs QQQ·균등. 무작위 매수 30회, 상위 종목 제외, 명단 70% |
| `locust_4b_validate.py` | 강건성: 파라미터 15개 변형, 거래비용, 알파·베타(HAC), 기간 분할 |
| `locust_cashpool.py` | 현금 규칙 비교: 슬롯 격리 vs 슬롯 풀 균등화 |
| `export_replay.py` | 소개 페이지 시뮬레이션용 일별 상태(JSON) 내보내기 |
| `fetch_data.py` | yfinance로 가격 수집 (이미 받은 CSV를 `data/`에 동봉) |

## 실행

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python pocket.py                    # 최종 모델 + 발표 숫자 대조 (약 10초)
python locust_compare_all.py        # 중간발표 최종 비교표 (4개 병렬, 수 분)
python locust_4b_validate.py        # 강건성 검증
```

`data/`에 미국 후보 180종목 종가(`universe_us.csv`), GARCH 패널(`garch_panel_us.csv`), QQQ, IRX(13주 T-bill)가 들어 있어 인터넷 없이 재현됩니다.

## 핵심 설정 (4b 확장 = a2 · B2 · C1)

```python
LC.run(px, rf, cost=0.0005, mode="volstop", sig=SIG_DIR, mult=MULT_DIR,
       sigma_star=0.60, stop=0.40, cap=1.0,
       vx=dict(rv=RV, ref=REF, retN=RETN, upshare=UPSHARE, k=0.6, up_th=0.6, stag=None, min_hold=20),
       reentry_ok=TREND_OK,
       swap=dict(ok=TREND_OK & (px/px.shift(20)-1 >= 0.5), only_former=True, min_hold=20))
```

- 신호는 종가로 판단, 체결은 다음날 종가. 편도 비용 0.05%. 빚 없음(델타 상한 1).
- 코드 안 거래 사유 문자열 `모멘텀 소실(...)`은 문서의 **횡보 탈출**과 같은 뜻입니다.

## 재현 결과 (4b 확장, 2019-01 ~ 2026-10)

`python locust_compare_all.py` 의 4b 확장 행:

| CAGR | 최대낙폭 | 샤프 | 알파(균등 대비) · t | 상위 1종목 제외 | 상위 2종목 제외 |
|---|---|---|---|---|---|
| 85.4% | −55.3% | 1.33 | +41.0% · 2.47 | 78.1% | 70.7% |

## 한계

- 후보 180종목은 2026년 시점에 고른 명단이라 생존 편향이 있습니다.
- 규칙은 결과를 보며 설계했고 여러 조합을 시험했습니다(사후 설계·다중검정).
- 편도 비용 0.05%만 반영했고 슬리피지·세금은 없습니다.

## 데이터 출처

가격 데이터는 Yahoo Finance(yfinance)에서 받았습니다. 교육·연구 목적의 재현용으로 동봉했습니다.
