"""현금 규칙 비교 (a2·B2·C1): 칸 격리(기존) vs 진입 시 현금 풀로 칸 자본을 NAV/4 에 맞춤. 산출: data/locust_cashpool.csv"""
import sys; sys.argv = sys.argv[:1]
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, locust as LC
from locust_compare_all import setup
NR = 10
LC_, px, rf, cfg, kw = setup("4b확장")
cagr = lambda n: (n.iloc[-1] / n.iloc[0]) ** (252 / (len(n) - 1)) - 1
ewc = cagr((1 + px.pct_change().mean(axis=1).loc[LC.START:LC.END].fillna(0)).cumprod())
rows = {}
for name, pool in (("칸 격리 (기존)", False), ("진입 시 현금 풀 균등화", True)):
    nav, ex, tr, SV = LC.run(px, rf, cfg["cost"], return_slots=True, pool=pool, **kw); p = LC.perf(nav, rf)
    share = SV.div(SV.sum(axis=1), axis=0)
    P = px.copy(); ex2 = []
    for k in range(2):
        t_ = LC.run(P, rf, cfg["cost"], pool=pool, **kw)[2]; P = P.drop(columns=[t_.groupby("종목")["수익률"].apply(lambda x: (1 + x).prod() - 1).idxmax()]); ex2.append(cagr(LC.run(P, rf, cfg["cost"], pool=pool, **kw)[0]))
    rc = np.array([cagr(LC.run(px, rf, cfg["cost"], pick="random", topk=5, seed=sd, pool=pool, **kw)[0]) for sd in range(NR)])
    rows[name] = {"CAGR": f"{p['CAGR']:.1%}", "MDD": f"{p['MDD']:.0%}", "샤프": f"{p['샤프']:.2f}", "평균 현금": f"{1 - ex.mean():.0%}",
                  "최대 칸 비중 중앙": f"{share.max(axis=1).median():.2f}", "최종 칸 비중": " / ".join(f"{v:.2f}" for v in share.iloc[-1]),
                  "상위1 제외": f"{ex2[0]:.1%}", "상위2 제외": f"{ex2[1]:.1%}", "무작위 중앙": f"{np.median(rc):.1%}", "균등 이김": f"{(rc > ewc).mean():.0%}", "거래 수": len(tr)}
    print(f"  {name} 완료", flush=True)
T = pd.DataFrame(rows).T; T.to_csv(LC.DATA / "locust_cashpool.csv"); pd.set_option("display.width", 250); print(T.to_string())
