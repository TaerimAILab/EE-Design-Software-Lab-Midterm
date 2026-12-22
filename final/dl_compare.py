"""딥러닝(GRU) vs GARCH 맞대결 정리.
1) 예측 정확도: 날짜마다 종목 평균 QLIKE 차이 → Diebold–Mariano 검정(Newey–West, 시차 20)
2) 전략 성과: panels(px, sig)의 sig만 바꿔 같은 하네스(중간발표 규칙)로 실행
산출: final/out/dl_compare.json
"""
import sys, json, hashlib, pathlib
import numpy as np, pandas as pd
from scipy.stats import norm
HERE = pathlib.Path(__file__).resolve().parent; OUT = HERE / "out"; DATA = HERE / "data"
sys.path.insert(0, str(HERE))
import common as C

def dm(d, lag=20):
    d = d[~np.isnan(d)]; n = len(d); m = d.mean(); e = d - m
    v = e @ e / n + 2 * sum((1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lag + 1))
    t = m / np.sqrt(v / n); return float(t), float(2 * (1 - norm.cdf(abs(t))))

if __name__ == "__main__":
    px, sig, b, rf = C.load()
    nn_ = pd.read_csv(DATA / "dl_long.csv", index_col=0, parse_dates=True).reindex(px.index)[px.columns]
    R = px.pct_change(fill_method=None); R = R.where((R < 1.0) & (R > -0.95))
    r2n = (R.shift(-1) ** 2)
    def lv(s): x = np.log(s ** 2 / 252); return x.where(np.isfinite(x))
    Lg, Ln = lv(sig), lv(nn_)
    ql = lambda L: L + r2n / np.exp(L)
    qg, qn = ql(Lg), ql(Ln)
    ok = qg.notna() & qn.notna(); qg, qn = qg.where(ok), qn.where(ok)
    out = dict(periods={}, years=[])
    for nm, (a, z) in {"2005~2018 (설계 전)": ("2005-01-01", "2018-12-31"), "2019~2026 (표본 외)": ("2019-01-01", "2026-12-17"), "2005~2026 전체": ("2005-01-01", "2026-12-17")}.items():
        g, n = qg.loc[a:z], qn.loc[a:z]; d = (n - g).mean(axis=1).to_numpy()
        t, p = dm(d)
        out["periods"][nm] = dict(garch=float(np.nanmean(g.to_numpy())), nn=float(np.nanmean(n.to_numpy())), nn_win_cells=float(np.nanmean((n < g).to_numpy()[ok.loc[a:z].to_numpy()])),
                                  nn_win_days=float(np.nanmean(d < 0)), dm_t=t, dm_p=p, cells=int(ok.loc[a:z].to_numpy().sum()))
        print(f"■ {nm}: QLIKE GARCH {out['periods'][nm]['garch']:.4f} · 딥러닝 {out['periods'][nm]['nn']:.4f} · 딥러닝 이긴 날 {np.nanmean(d<0):.1%} · DM t={t:.2f} p={p:.3g}")
    by = pd.read_csv(OUT / "dl_qlike_by_year.csv"); out["years"] = by.to_dict("records")
    # 전략
    P_g = C.panels(px, sig); P_n = C.panels(px, nn_)
    seal = json.loads((OUT / "seal.json").read_text(encoding="utf-8"))["params"]
    out["strategy"] = {}
    for nm, (a, z) in {"2019-01 ~ 2026-10": C.TEST, "2005 ~ 2026-12": ("2005-01-03", "2026-12-18")}.items():
        row = {}
        for sn, P, p in (("GARCH 엔진", P_g, C.BASE), ("딥러닝 엔진", P_n, C.BASE), ("엔진 없이", P_g, {**C.BASE, "sigma_star": 99.0})):
            nav = C.run(p, px, P, rf, a, z)[0].loc[a:z]; s = C.stats(nav, rf)
            s["calmar"] = s["CAGR"] / abs(s["MDD"]); s["curve"] = [[str(d.date()), round(float(v), 4)] for d, v in (nav / nav.iloc[0]).resample("W").last().items()]
            row[sn] = s; print(f"  [{nm}] {sn:7s} CAGR {s['CAGR']:7.1%}  낙폭 {s['MDD']:5.0%}  샤프 {s['Sharpe']:.2f}  칼마 {s['calmar']:.2f}")
        q = b["QQQ"].loc[a:z]; s = C.stats(q, rf); s["calmar"] = s["CAGR"] / abs(s["MDD"]); s["curve"] = [[str(d.date()), round(float(v), 4)] for d, v in (q / q.iloc[0]).resample("W").last().items()]; row["QQQ"] = s
        out["strategy"][nm] = row
    # 예시 종목 한 개: 같은 기간 두 엔진의 σ̂ (발표용)
    tk = "TSLA" if "TSLA" in px.columns else px.columns[0]
    ex = pd.DataFrame({"garch": sig[tk], "nn": nn_[tk], "rv": R[tk].rolling(20).std().shift(-20) * np.sqrt(252)}).loc["2020-01-01":"2021-06-30"].resample("W").last()
    out["example"] = dict(ticker=tk, rows=[[str(d.date()), *(None if np.isnan(v) else round(float(v), 4) for v in r)] for d, r in zip(ex.index, ex.to_numpy())])
    # 왜: 두 엔진의 예민함과 국면별 성과 (2019-01 ~ 2026-10)
    a, z = C.TEST; ph = {}
    runs = {sn: C.run(C.BASE, px, P, rf, a, z) for sn, P in (("GARCH 엔진", P_g), ("딥러닝 엔진", P_n))}
    for lab, (p0, p1) in {"상승장 2019-01 ~ 2021-02": ("2019-01-02", "2021-02-17"), "하락장 2021-02 ~ 2023-06": ("2021-02-17", "2023-06-23"), "회복 2023-06 ~ 2026-10": ("2023-06-23", "2026-10-23")}.items():
        ph[lab] = {sn: dict(ret=float(r[0].loc[p0:p1].iloc[-1] / r[0].loc[p0:p1].iloc[0] - 1), expo=float(r[1].loc[p0:p1].mean())) for sn, r in runs.items()}
    jit = {sn: float(np.log(s.loc[a:z]).diff().abs().stack().median()) for sn, s in (("GARCH 엔진", sig), ("딥러닝 엔진", nn_))}
    out["why"] = dict(phases=ph, jitter=jit); print("국면:", ph, "\n하루 σ̂ 변화 중앙값:", jit)
    seal_body = (OUT / "dl_seal.json").read_text(encoding="utf-8"); out["seal"] = dict(json.loads(seal_body), hash=hashlib.sha256(seal_body.encode("utf-8")).hexdigest())
    (OUT / "dl_compare.json").write_text(json.dumps(out, ensure_ascii=False, default=float), encoding="utf-8"); print("저장: final/out/dl_compare.json")
