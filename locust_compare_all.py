"""
전략 비교표 (미국, 2019-01 ~ 2026-10, σ* 60%, 주가 −40% 손절, 상한 1): 같은 잣대로 재측정.
  1 모멘텀 동일가중 / 2 모멘텀 손절 메뚜기 / 3 GARCH 손절 / 4b / 4b 확장(a2·B2·C1) / QQQ / 180종목 균등
지표: CAGR, MDD, 샤프, 균등 대비 알파 t, 무작위 30회(중앙·하위10%·MDD 중앙), 상위 1·2개 제외, 명단 70% × 20회(중앙·최악)
산출: data/locust_compare_all.csv
"""
import sys; sys.argv = sys.argv[:1]
import warnings; warnings.filterwarnings("ignore")
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # 병렬 작업마다 스레드를 따로 띄우지 않게(메모리 절약)
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
NR, ND = 30, 20


def setup(name):
    import locust as LC
    from locust_layers import SIG, SIG_DIR, MULT_DIR
    from locust_4b_ab import px, rf, cfg, BASE, TREND_OK
    from locust_volexit import RV, REF, RETN, UPSHARE
    base = dict(mode="volstop", stop=0.40, cap=1.0)
    if name == "2": kw = dict(sig=SIG, sigma_star=99, mult=None)
    elif name == "3": kw = dict(sig=SIG, sigma_star=0.6, mult=None)
    elif name == "4b": kw = dict(sig=SIG_DIR, sigma_star=0.6, mult=MULT_DIR)
    else:
        OK = TREND_OK & (px / px.shift(20) - 1 >= 0.5)
        kw = dict(sig=SIG_DIR, sigma_star=0.6, mult=MULT_DIR, vx=dict(rv=RV, ref=REF, retN=RETN, upshare=UPSHARE, k=0.6, stag=None, up_th=0.6, min_hold=20),
                  reentry_ok=TREND_OK, swap=dict(ok=OK, only_former=True, min_hold=20))
    return LC, px, rf, cfg, {**base, **kw}


def mom_ew(LC, P, rf, cost, k=5):
    R = P.pct_change(); r63 = P / P.shift(63) - 1; sc = r63.where((r63 >= 0.5) & (P > P.rolling(50).mean()))
    dates = P.loc[LC.START:LC.END].index; W = pd.DataFrame(0.0, index=dates, columns=P.columns)
    for d in dates:
        top = sc.loc[d].dropna().nlargest(k).index
        if len(top): W.loc[d, top] = 1.0 / k
    W = W.shift(2).fillna(0.0); turn = W.diff().abs().sum(axis=1).fillna(0)
    ret = (W * R.loc[dates].fillna(0)).sum(axis=1) + (1 - W.sum(axis=1)) * rf.loc[dates] - turn * cost
    return (1 + ret).cumprod()


def work(job):
    name, part = job
    import warnings; warnings.filterwarnings("ignore")
    import statsmodels.api as sm
    LC, px, rf, cfg, kw = setup(name)
    cg = lambda n: (n.iloc[-1] / n.iloc[0]) ** (252 / (len(n) - 1)) - 1
    md = lambda n: (n / n.cummax() - 1).min()
    run = (lambda P, **x: mom_ew(LC, P, rf, cfg["cost"])) if name == "1" else (lambda P, **x: LC.run(P, rf, cfg["cost"], **kw, **x)[0])
    out = {"전략": name}
    if part == "main":
        nav = run(px); p = LC.perf(nav, rf); r = nav.pct_change().dropna(); m = px.pct_change().mean(axis=1)
        df = pd.concat([r, m, rf], axis=1, keys=["r", "m", "rf"]).dropna()
        f = sm.OLS(df["r"] - df["rf"], sm.add_constant(df["m"] - df["rf"])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        out.update({"CAGR": p["CAGR"], "MDD": p["MDD"], "샤프": p["샤프"], "α_균등": f.params.iloc[0] * 252, "t_균등": f.tvalues.iloc[0]})
        if name != "1":
            P = px.copy()
            for k in range(2):
                tr = LC.run(P, rf, cfg["cost"], **kw)[2]
                P = P.drop(columns=[tr.groupby("종목")["수익률"].apply(lambda x: (1 + x).prod() - 1).idxmax()])
                out[f"상위{k + 1} 제외"] = cg(run(P))
    elif part == "rand":
        cs = np.array([(lambda n: (cg(n), md(n)))(run(px, pick="random", topk=5, seed=sd)) for sd in range(NR)])
        out.update({"무작위 중앙": np.median(cs[:, 0]), "무작위 하위10%": np.quantile(cs[:, 0], 0.1), "무작위 MDD 중앙": np.median(cs[:, 1])})
    else:
        rng = np.random.default_rng(0); cs = []
        for _ in range(ND):
            P = px[rng.choice(px.columns, size=int(len(px.columns) * 0.7), replace=False)]; cs.append(cg(run(P)))
        out.update({"명단70% 중앙": np.median(cs), "명단70% 최악": np.min(cs)})
    return out


if __name__ == "__main__":
    J = [(n, p) for n in ("1", "2", "3", "4b", "4b확장") for p in ("main", "rand", "list") if not (n == "1" and p == "rand")]
    J.sort(key=lambda j: {"rand": 0, "list": 1, "main": 2}[j[1]])
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as ex: res = list(ex.map(work, J))
    T = pd.DataFrame(res).groupby("전략").first()
    import locust as LC
    from locust_4b_ab import px, rf
    cg = lambda n: (n.iloc[-1] / n.iloc[0]) ** (252 / (len(n) - 1)) - 1
    qqq = pd.read_csv(LC.DATA / "QQQ.csv", index_col="Date", parse_dates=True)["Close"].reindex(px.index).ffill().loc[LC.START:LC.END]
    ew = (1 + px.pct_change().mean(axis=1).loc[LC.START:LC.END].fillna(0)).cumprod()
    rng = np.random.default_rng(0); ewl = [cg((1 + px[rng.choice(px.columns, size=int(len(px.columns) * 0.7), replace=False)].pct_change().mean(axis=1).loc[LC.START:LC.END].fillna(0)).cumprod()) for _ in range(ND)]
    for nm, s in (("QQQ", qqq), ("균등", ew)):
        p = LC.perf(s, rf); T.loc[nm, ["CAGR", "MDD", "샤프"]] = [p["CAGR"], p["MDD"], p["샤프"]]
    T.loc["균등", ["명단70% 중앙", "명단70% 최악"]] = [np.median(ewl), np.min(ewl)]
    T.to_csv(LC.DATA / "locust_compare_all.csv")
    sh = T.copy()
    for c in sh.columns:
        sh[c] = sh[c].map(lambda x: "" if pd.isna(x) else (f"{x:.2f}" if c in ("샤프", "t_균등") else f"{x:.1%}"))
    print(sh.to_string())
