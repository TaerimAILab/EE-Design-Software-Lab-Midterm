"""
후보 세팅 a2·B2·C1 추가 검증 (원래 4b 비교):
  ① 무작위 매수 30회 ② 파라미터 한 개씩 흔들기(k, u, 재폭발, σ*, 손절, 최소 보유) ③ 거래비용 0.2%·0.5%
  ④ 후보 명단 30% 무작위 제외 20회 ⑤ 알파·베타(QQQ, 180종목 균등; HAC), 기간 분할
산출: data/locust_4b_validate.csv
"""
import sys; sys.argv = sys.argv[:1]
import warnings; warnings.filterwarnings("ignore")
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # 병렬 작업마다 스레드를 따로 띄우지 않게(메모리 절약)
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

BASE_P = dict(set="a2·B2·C1", k=0.6, u=0.6, surge=0.5, sigma_star=0.6, stop=0.4, min_hold=20, cost=None)


def work(job):
    group, label, over, nr, drops = job
    import warnings; warnings.filterwarnings("ignore")
    import statsmodels.api as sm
    import locust as LC
    from locust_4b_ab import px, rf, cfg, BASE, TREND_OK
    from locust_volexit import RV, REF, RETN, UPSHARE
    P_ = {**BASE_P, **over}; cost = P_["cost"] if P_["cost"] is not None else cfg["cost"]
    cg = lambda n: (n.iloc[-1] / n.iloc[0]) ** (252 / (len(n) - 1)) - 1
    base = {**BASE, "sigma_star": P_["sigma_star"], "stop": P_["stop"]}
    if P_["set"] == "원래 4b":
        kw = {}
    else:
        OK = TREND_OK & (px / px.shift(20) - 1 >= P_["surge"])
        kw = dict(vx=dict(rv=RV, ref=REF, retN=RETN, upshare=UPSHARE, k=P_["k"], stag=None, up_th=P_["u"], min_hold=P_["min_hold"]),
                  reentry_ok=TREND_OK, swap=dict(ok=OK, only_former=True, min_hold=20))
    out = {"그룹": group, "설정": label}
    if drops:                                                                # ④ 명단 30% 무작위 제외
        rng = np.random.default_rng(0); cs = []
        for d in range(drops):
            keep = rng.choice(px.columns, size=int(len(px.columns) * 0.7), replace=False); Px = px[keep]
            nav = LC.run(Px, rf, cost, **base, **kw)[0]
            ewd = (1 + Px.pct_change().mean(axis=1).loc[LC.START:LC.END].fillna(0)).cumprod()
            cs.append((cg(nav), cg(ewd)))
        cs = np.array(cs)
        out.update({"CAGR": np.median(cs[:, 0]), "명단제외 하위": cs[:, 0].min(), "명단제외 균등 중앙": np.median(cs[:, 1]),
                    "명단제외 균등 이긴 비율": (cs[:, 0] > cs[:, 1]).mean()})
        return out
    nav = LC.run(px, rf, cost, **base, **kw)[0]; p = LC.perf(nav, rf); r = nav.pct_change().dropna()
    out.update({"CAGR": p["CAGR"], "MDD": p["MDD"], "샤프": p["샤프"], "2019~22": cg(nav.loc[:"2022-12-31"]), "2023~26": cg(nav.loc["2023-01-01":])})
    if group == "기준":
        q = pd.read_csv(LC.DATA / "QQQ.csv", index_col="Date", parse_dates=True)["Close"].reindex(px.index).ffill().pct_change()
        for nm, m in (("QQQ", q), ("균등", px.pct_change().mean(axis=1))):
            df = pd.concat([r, m, rf], axis=1, keys=["r", "m", "rf"]).dropna()
            f = sm.OLS(df["r"] - df["rf"], sm.add_constant(df["m"] - df["rf"])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
            out[f"α_{nm}"] = f.params.iloc[0] * 252; out[f"t_{nm}"] = f.tvalues.iloc[0]; out[f"β_{nm}"] = f.params.iloc[1]
    if nr:
        ewc = cg((1 + px.pct_change().mean(axis=1).loc[LC.START:LC.END].fillna(0)).cumprod())
        rc = np.array([cg(LC.run(px, rf, cost, pick="random", topk=5, seed=sd, **base, **kw)[0]) for sd in range(nr)])
        out.update({"무작위 중앙": np.median(rc), "무작위 하위10%": np.quantile(rc, 0.1), "무작위 균등 이긴 비율": (rc > ewc).mean()})
    return out


if __name__ == "__main__":
    J = [("기준", "원래 4b", dict(set="원래 4b"), 30, 0), ("기준", "a2·B2·C1", {}, 30, 0)]
    for k_, vals in (("k", (0.5, 0.7, 0.8)), ("u", (0.5, 0.7)), ("surge", (0.3, 0.4, 0.6)), ("sigma_star", (0.5, 0.7)),
                     ("stop", (0.35, 0.45, 0.5)), ("min_hold", (10, 40))):
        for v in vals: J.append(("파라미터", f"{k_}={v}", {k_: v}, 10, 0))
    for c in (0.002, 0.005):
        J += [("비용", f"원래 4b 비용 {c:.1%}", dict(set="원래 4b", cost=c), 10, 0), ("비용", f"a2·B2·C1 비용 {c:.1%}", dict(cost=c), 10, 0)]
    J += [("명단", "원래 4b 명단 70%", dict(set="원래 4b"), 0, 20), ("명단", "a2·B2·C1 명단 70%", {}, 0, 20)]
    J.sort(key=lambda j: -(j[3] + j[4] * 1.2))
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as ex: rows = list(ex.map(work, J))
    import locust as LC
    T = pd.DataFrame(rows); T.to_csv(LC.DATA / "locust_4b_validate.csv", index=False)
    pct = lambda x: "" if pd.isna(x) else f"{x:.1%}"
    for g in ("기준", "파라미터", "비용", "명단"):
        t = T[T["그룹"] == g].dropna(axis=1, how="all").set_index("설정").drop(columns="그룹")
        for c in t.columns:
            t[c] = t[c].map((lambda x: f"{x:.2f}") if c.startswith(("샤프", "β", "t_")) else pct)
        print(f"\n■ {g}"); print(t.to_string())
