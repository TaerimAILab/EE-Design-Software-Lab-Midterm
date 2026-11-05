"""
후보 종목 전체의 GARCH(1,1) 내일 변동성 예측 패널(연율). 행 t = t일 종가까지의 정보로 만든 t+1일 예측.
- 매년 말 그때까지의 수익률(최소 500일)로 재추정, 그 사이는 고정 파라미터로 매일 재귀 갱신. 500일 미만 구간은 EWMA(0.94)로 대체.
산출: data/garch_panel_{us,kr}.csv
"""
import sys, warnings
import numpy as np, pandas as pd
from arch import arch_model
import locust as LC
warnings.filterwarnings("ignore")

def forecast(r):
    x = r.to_numpy() * 100; n = len(x); out = np.full(n, np.nan)
    ew = np.empty(n); prev = np.nanvar(x[:20]) if n >= 20 else np.nanvar(x)
    for t in range(n):
        prev = 0.94 * prev + 0.06 * x[t] ** 2; ew[t] = prev
    out[:] = ew
    years = sorted(set(r.index.year))
    for y in years:
        end = (r.index.year <= y - 1).sum()                     # y-1년 말까지의 데이터로 추정
        if end < 500: continue
        seg = (r.index.year == y)
        try:
            p = arch_model(x[:end], mean="Zero", vol="GARCH", p=1, q=1, rescale=False).fit(disp="off", options={"maxiter": 300}).params
            om, a, b = p["omega"], p["alpha[1]"], p["beta[1]"]
            if a + b >= 0.999: continue
        except Exception:
            continue
        s2 = x[:end].var(); idx = np.where(seg)[0]
        for t in range(end):                                     # 재귀 상태를 y년 시작 시점까지 진행
            s2 = om + a * x[t] ** 2 + b * s2
        for t in idx:
            s2 = om + a * x[t] ** 2 + b * s2; out[t] = s2       # t일 수익을 반영한 뒤 = t 종가 기준 t+1일 예측 (EWMA 구간과 같은 정렬)
    return pd.Series(np.sqrt(out * 252) / 100, index=r.index)

if __name__ == "__main__":
    for mkt, cfg in LC.MKT.items():
        if len(sys.argv) > 1 and mkt not in sys.argv[1:]: continue
        px = LC.panel(mkt, cfg); cols = {}
        for i, t in enumerate(px.columns):
            r = px[t].dropna().pct_change().dropna()
            if len(r) < 60: continue
            cols[t] = forecast(r)
        P = pd.DataFrame(cols).reindex(px.index); P.to_csv(LC.DATA / f"garch_panel_{'us' if mkt == '미국' else 'kr'}.csv")
        print(f"{mkt}: {P.shape[1]}종목 σ̂ 패널 저장, 중앙 σ̂ {np.nanmedian(P.loc[LC.START:].values):.0%}")
