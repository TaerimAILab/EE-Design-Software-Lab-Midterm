"""
4b-c 교체 규칙 (미국, σ* 60%, 주가 −40% 손절, 상한 1, 재진입은 4b-b B2 = 추세 3중 유지면 즉시):
  4슬롯이 모두 찼을 때 '재폭발' 종목(추세 3중 유지 & 최근 20일 수익 ≥ SURGE)이 신호 후보에 있으면,
  보유 중 신호가 꺼진 종목(최소 20일 보유) 중 63일 수익률이 가장 낮은 것을 팔고 맞바꾼다.
  C0 교체 없음 / C1 판 종목만 교체 대상 / C2 모든 신호 종목
사용: python locust_4b_c.py [무작위 N] [SURGE]   산출: data/locust_4b_c.csv
"""
import sys, warnings
NR = int(sys.argv[1]) if len(sys.argv) > 1 else 10
SURGE = float(sys.argv[2]) if len(sys.argv) > 2 else 0.30
sys.argv = sys.argv[:1]                                                   # locust_volexit 의 인자 해석과 충돌 방지
import numpy as np, pandas as pd
import locust as LC
from locust_4b_ab import px, rf, cfg, BASE, A, TREND_OK
warnings.filterwarnings("ignore"); pd.set_option("display.width", 250)
cagr = lambda n: (n.iloc[-1] / n.iloc[0]) ** (252 / (len(n) - 1)) - 1
OK = TREND_OK & (px / px.shift(20) - 1 >= SURGE)
C = {"C0 교체 없음": None, "C1 판 종목만": dict(ok=OK, only_former=True, min_hold=20), "C2 모든 신호 종목": dict(ok=OK, only_former=False, min_hold=20)}
if __name__ == "__main__":
    ewc = cagr((1 + px.pct_change().mean(axis=1).loc[LC.START:LC.END].fillna(0)).cumprod()); rows = {}
    for an, vx in A.items():
        for cn, sw in C.items():
            kw = dict(vx=vx, reentry_ok=TREND_OK, swap=sw, **BASE)
            nav, ex, tr = LC.run(px, rf, cfg["cost"], **kw); p = LC.perf(nav, rf)
            sw_tr = tr[tr["사유"] == "교체(재폭발 종목)"]; g = tr[tr["종목"] == "GME"]
            rc = np.array([cagr(LC.run(px, rf, cfg["cost"], pick="random", topk=5, seed=sd, **kw)[0]) for sd in range(NR)])
            rows[(an, cn)] = {"CAGR": p["CAGR"], "MDD": p["MDD"], "샤프": p["샤프"], "교체 횟수": len(sw_tr),
                              "교체로 판 종목 수익(중앙)": sw_tr["수익률"].median() if len(sw_tr) else np.nan,
                              "무작위 중앙": np.median(rc), "동일가중 이길 확률": (rc > ewc).mean(),
                              "GME": " / ".join(f"{r.진입:%y.%m.%d}→{(r.청산 and f'{r.청산:%y.%m}') or '보유'} {r.수익률:+.0%}" for r in g.itertuples())}
            print(f"  {an} × {cn} 완료", flush=True)
    T = pd.DataFrame(rows).T; T.to_csv(LC.DATA / "locust_4b_c.csv")
    for c in ("CAGR", "무작위 중앙"): T[c] = T[c].map(lambda x: f"{x:.1%}")
    for c in ("MDD", "교체로 판 종목 수익(중앙)"): T[c] = T[c].map(lambda x: "" if pd.isna(x) else f"{x:+.0%}")
    T["샤프"] = T["샤프"].map(lambda x: f"{x:.2f}"); T["동일가중 이길 확률"] = T["동일가중 이길 확률"].map(lambda x: f"{x:.0%}")
    print(f"\n■ 4b-c 교체 (재폭발 = 추세 3중 & 20일 +{SURGE:.0%}, 재진입 B2)  무작위 {NR}회, 동일가중 {ewc:.1%}"); print(T.to_string())
