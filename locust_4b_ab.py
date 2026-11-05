"""
4b 확장 두 축 (미국, σ* 60%, 주가 −40% 손절, 상한 1):
  4b-a 횡보 시 매도 조건: 없음 / 크기+정체(k 0.6) / 크기+방향(k 0.6, 상승비중 u 0.6)
  4b-b 탈출 종목 재진입 쿨다운:
    B0 모든 탈출 63일 금지(기존)
    B1 횡보 탈출만 즉시 허용, 손절은 63일
    B2 추세 3중 유지(단기: 주가>20일선 & 20일선 상승, 중기: 주가>50일선, 장기: 50일선>200일선)면 손절·횡보 모두 즉시 허용, 아니면 63일
    B3 B2 + 판 종목 재진입 우선(신호 순위보다 먼저)
사용: python locust_4b_ab.py [무작위 횟수]   산출: data/locust_4b_ab.csv
"""
import sys, warnings
import numpy as np, pandas as pd
import locust as LC
from locust_volexit import px, rf, cfg, BASE, RV, REF, RETN, UPSHARE
warnings.filterwarnings("ignore"); pd.set_option("display.width", 250)
NR = int(sys.argv[1]) if len(sys.argv) > 1 else 10
cagr = lambda n: (n.iloc[-1] / n.iloc[0]) ** (252 / (len(n) - 1)) - 1
mdd = lambda n: (n / n.cummax() - 1).min()
s20, s50, s200 = px.rolling(20).mean(), px.rolling(50).mean(), px.rolling(200).mean()
TREND_OK = (px > s20) & (s20 > s20.shift(5)) & (px > s50) & (s50 > s200)
A = {"a0 없음": None,
     "a1 크기+정체": dict(rv=RV, ref=REF, retN=RETN, k=0.6, stag=0.0, min_hold=20),
     "a2 크기+방향": dict(rv=RV, ref=REF, retN=RETN, upshare=UPSHARE, k=0.6, stag=None, up_th=0.6, min_hold=20)}
B = {"B0 63일": dict(),
     "B1 횡보만 즉시": dict(cooldown_mo=0),
     "B2 추세유지 즉시": dict(reentry_ok=TREND_OK),
     "B3 추세유지 즉시+우선": dict(reentry_ok=TREND_OK, reprio=True)}
if __name__ == "__main__":
    ewc = cagr((1 + px.pct_change().mean(axis=1).loc[LC.START:LC.END].fillna(0)).cumprod()); rows = {}
    for an, vx in A.items():
        for bn, kw in B.items():
            nav, ex, tr = LC.run(px, rf, cfg["cost"], vx=vx, **BASE, **kw); p = LC.perf(nav, rf)
            rep = tr.groupby("종목").size(); g = tr[tr["종목"] == "GME"]
            rc = np.array([cagr(LC.run(px, rf, cfg["cost"], vx=vx, pick="random", topk=5, seed=sd, **BASE, **kw)[0]) for sd in range(NR)])
            rows[(an, bn)] = {"CAGR": p["CAGR"], "MDD": p["MDD"], "샤프": p["샤프"], "거래 수": len(tr), "재진입 거래": int((rep - 1).clip(lower=0).sum()),
                              "무작위 중앙": np.median(rc), "동일가중 이길 확률": (rc > ewc).mean(),
                              "GME": " / ".join(f"{r.진입:%y.%m}→{r.청산:%y.%m} {r.수익률:+.0%}" if r.청산 else f"{r.진입:%y.%m}→ {r.수익률:+.0%}" for r in g.itertuples())}
            print(f"  {an} × {bn} 완료", flush=True)
    T = pd.DataFrame(rows).T; T.to_csv(LC.DATA / "locust_4b_ab.csv")
    for c in ("CAGR", "무작위 중앙"): T[c] = T[c].map(lambda x: f"{x:.1%}")
    T["MDD"] = T["MDD"].map(lambda x: f"{x:.0%}"); T["샤프"] = T["샤프"].map(lambda x: f"{x:.2f}"); T["동일가중 이길 확률"] = T["동일가중 이길 확률"].map(lambda x: f"{x:.0%}")
    print(f"\n■ 4b-a(횡보 매도) × 4b-b(재진입 쿨다운)  무작위 {NR}회, 동일가중 {ewc:.1%}"); print(T.to_string())
