"""최종발표 공통 모듈: 긴 데이터 로드, 엔진·하네스 패널 계산, 파라미터 → 백테스트 실행.
원본 locust.run()을 그대로 쓰고, 패널 정의도 원본(locust_layers / locust_volexit / locust_4b_ab)과 같은 식이다.
"""
import sys, pathlib, warnings
if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")   # 한글 윈도 기본 인코딩(cp949)에서도 기호가 깨지거나 멈추지 않게
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import locust as LC
D = pathlib.Path(__file__).resolve().parent / "data"

TRAIN = ("2001-01-02", "2018-12-31")        # 탐색에 쓰는 구간 (봉인 전)
TEST = ("2019-01-02", "2026-10-23")         # 중간발표 설계 구간 = 봉인 후 한 번만 연다
FWD = ("2026-10-26", "2026-12-18")          # 중간발표 이후

def load():
    px = pd.read_csv(D / "px_long.csv", index_col=0, parse_dates=True)
    sig = pd.read_csv(D / "garch_long.csv", index_col=0, parse_dates=True).reindex(px.index)[px.columns]
    b = pd.read_csv(D / "bench_long.csv", index_col=0, parse_dates=True).reindex(px.index).ffill()
    rf = (b["^IRX"] / 100 / 252).shift(1).bfill()
    return px, sig, b, rf

def panels(px, sig, nwin=20):
    R = px.pct_change(fill_method=None)
    dn = (R.clip(upper=0) ** 2).rolling(20).sum(); up = (R.clip(lower=0) ** 2).rolling(20).sum()
    share = (2 * dn / (dn + up)).clip(0.25, 2.0)
    ma20 = px.rolling(20).mean(); s50 = px.rolling(50).mean(); s200 = px.rolling(200).mean()
    P = dict(R=R, SIG=sig, SIG_DIR=sig * np.sqrt(share),
             MULT_DIR=pd.DataFrame(np.where((px > ma20) & (ma20 > ma20.shift(5)), 1.25, 0.75), index=px.index, columns=px.columns).where(ma20.notna()),
             TREND_OK=(px > ma20) & (ma20 > ma20.shift(5)) & (px > s50) & (s50 > s200),
             RV=R.rolling(nwin).std() * np.sqrt(252), REF=R.rolling(20).std() * np.sqrt(252), RETN=px / px.shift(nwin) - 1)
    _u, _d = (R.clip(lower=0) ** 2).rolling(nwin).sum(), (R.clip(upper=0) ** 2).rolling(nwin).sum(); P["UPSHARE"] = _u / (_u + _d)
    P["R20"] = px / px.shift(20) - 1
    return P

# 중간발표 4b 확장과 같은 값
BASE = dict(N=4, thr=0.50, sigma_star=0.60, stop=0.40, cap=1.0, k=0.6, up_th=0.6, min_hold=20, cooldown=63, surge=0.50, trend_up=1.25, trend_dn=0.75, dir_on=1, cost=0.0005)

def kwargs(p, px, P):
    mult = P["MULT_DIR"]
    if (p["trend_up"], p["trend_dn"]) != (1.25, 0.75):
        mult = mult.replace({1.25: p["trend_up"], 0.75: p["trend_dn"]})
    sig = P["SIG_DIR"] if p["dir_on"] else P["SIG"]
    ok = P["TREND_OK"] & (P["R20"] >= p["surge"])
    return dict(cost=p["cost"], mode="volstop", N=int(p["N"]), thr=p["thr"], sig=sig, mult=mult, sigma_star=p["sigma_star"], stop=p["stop"], cap=p["cap"],
                cooldown=int(p["cooldown"]),
                vx=dict(rv=P["RV"], ref=P["REF"], retN=P["RETN"], upshare=P["UPSHARE"], k=p["k"], up_th=p["up_th"], stag=None, min_hold=int(p["min_hold"])),
                reentry_ok=P["TREND_OK"], swap=dict(ok=ok, only_former=True, min_hold=int(p["min_hold"])))

def run(p, px, P, rf, start, end, **extra):
    LC.START, LC.END = start, end
    return LC.run(px, rf, **kwargs(p, px, P), **extra)

def stats(nav, rf):
    r = nav.pct_change().dropna(); n = len(r)
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (252 / max(n, 1)) - 1
    ex = r - rf.reindex(r.index).fillna(0)
    sh = ex.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0.0
    return dict(CAGR=cagr, MDD=float((nav / nav.cummax() - 1).min()), Sharpe=float(sh), vol=float(r.std() * np.sqrt(252)), n=n,
                skew=float(r.skew()), kurt=float(r.kurt() + 3))
