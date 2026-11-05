"""
4b-c 교체 시 '파는 조건' 비교 (C1 판 종목만, 재폭발 = 추세 3중 & 20일 +SURGE, 재진입 B2):
  신호 꺼짐 / a2 횡보(변동성 < 0.6×진입 & 상승 비중 < 0.6) / 신호 꺼짐 AND a2
사용: python locust_4b_c_sell.py [무작위 N] [SURGE]   산출: data/locust_4b_c_sell.csv
"""
import sys, warnings
NR = int(sys.argv[1]) if len(sys.argv) > 1 else 10
SURGE = float(sys.argv[2]) if len(sys.argv) > 2 else 0.50
sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
import locust as LC
from locust_4b_ab import px, rf, cfg, BASE, A, TREND_OK
from locust_volexit import RV, REF, UPSHARE
warnings.filterwarnings("ignore"); pd.set_option("display.width", 250)
cagr = lambda n: (n.iloc[-1] / n.iloc[0]) ** (252 / (len(n) - 1)) - 1
OK = TREND_OK & (px / px.shift(20) - 1 >= SURGE)
SELL = {"신호 꺼짐": "off", "a2 횡보": "a2", "신호 꺼짐 AND a2": "and"}
if __name__ == "__main__":
    ewc = cagr((1 + px.pct_change().mean(axis=1).loc[LC.START:LC.END].fillna(0)).cumprod()); rows = {}
    for an, vx in A.items():
        for sn, sm in SELL.items():
            sw = dict(ok=OK, only_former=True, min_hold=20, sell=sm, rv=RV, ref=REF, upshare=UPSHARE, k=0.6, u=0.6)
            kw = dict(vx=vx, reentry_ok=TREND_OK, swap=sw, **BASE)
            nav, ex, tr = LC.run(px, rf, cfg["cost"], **kw); p = LC.perf(nav, rf)
            st = tr[tr["사유"] == "교체(재폭발 종목)"]; g = tr[tr["종목"] == "GME"]
            rc = np.array([cagr(LC.run(px, rf, cfg["cost"], pick="random", topk=5, seed=sd, **kw)[0]) for sd in range(NR)])
            rows[(an, sn)] = {"CAGR": f"{p['CAGR']:.1%}", "MDD": f"{p['MDD']:.0%}", "샤프": f"{p['샤프']:.2f}", "교체 횟수": len(st),
                              "무작위 중앙": f"{np.median(rc):.1%}", "동일가중 이길 확률": f"{(rc > ewc).mean():.0%}",
                              "GME": " / ".join(f"{r.진입:%y.%m.%d}→{(r.청산 and f'{r.청산:%y.%m}') or '보유'} {r.수익률:+.0%}" for r in g.itertuples() if r.진입.year in (2020, 2021))}
            print(f"  {an} × {sn} 완료", flush=True)
    T = pd.DataFrame(rows).T; T.to_csv(LC.DATA / "locust_4b_c_sell.csv")
    print(f"\n■ 4b-c 교체 시 파는 조건 비교 (C1, 재폭발 20일 +{SURGE:.0%})  무작위 {NR}회, 동일가중 {ewc:.1%}"); print(T.to_string())
