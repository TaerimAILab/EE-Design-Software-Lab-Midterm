"""봉인 해제. 봉인 파일의 SHA-256을 확인한 뒤, 봉인 규칙을 2019~2026(처음 보는 구간)에 딱 한 번 돌린다.
같은 파이프라인의 중간발표 규칙·엔진 없이·QQQ·균등과 비교하고, 탐색 시도 횟수를 보정한 Deflated Sharpe를 계산한다.
산출: final/out/unseal.json
"""
import sys, json, hashlib, pathlib
import numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common as C
OUT = pathlib.Path(__file__).resolve().parent / "out"

def dsr(sr_best, sr_all, T, skew, kurt):
    """Bailey & López de Prado (2014). 입력 샤프는 연율 → 일간으로 바꿔 계산."""
    sr = sr_best / np.sqrt(252); v = np.var(np.asarray(sr_all) / np.sqrt(252)); N = len(sr_all); g = 0.5772156649
    sr0 = np.sqrt(v) * ((1 - g) * norm.ppf(1 - 1 / N) + g * norm.ppf(1 - 1 / (N * np.e)))
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    return float(norm.cdf(z)), float(sr0 * np.sqrt(252))

if __name__ == "__main__":
    body = (OUT / "seal.json").read_text(encoding="utf-8"); h = hashlib.sha256(body.encode("utf-8")).hexdigest()
    sealed_h = (OUT / "seal.sha256").read_text().strip(); assert h == sealed_h, "봉인 파일이 바뀌었다"
    seal = json.loads(body); sp = {**C.BASE, **seal["params"]}
    px, sig, b, rf = C.load(); P = C.panels(px, sig)
    tr = pd.read_csv(OUT / "seal_trials.csv"); tr = tr[tr["score"] > -5]
    best = seal["train_result"]
    p_dsr, sr0 = dsr(best["Sharpe"], tr["Sharpe"], best["n"], best["skew"], best["kurt"])
    mid_tr = tr.iloc[0]   # 0세대 첫 줄 = 중간발표 규칙 그대로
    res = dict(hash=h, created=seal["created"], n_trials=int(len(tr)), dsr=p_dsr, sr0=sr0, params=seal["params"], periods={})
    for nm, (a, z) in {"설계 구간 2001~2018": C.TRAIN, "봉인 해제 2019~2026.10": C.TEST, "중간발표 이후 2026.10~12": C.FWD, "전체 2001~2026": ("2001-01-02", "2026-12-18")}.items():
        row = {}
        for sn, p in (("봉인 규칙", sp), ("중간발표 규칙", C.BASE), ("엔진 없이", {**C.BASE, "sigma_star": 99.0})):
            nav = C.run(p, px, P, rf, "2019-01-02" if "이후" in nm else a, z)[0].loc[a:z]
            row[sn] = C.stats(nav, rf); row[sn]["curve"] = [[str(d.date()), round(float(v), 4)] for d, v in (nav / nav.iloc[0]).resample("W").last().items()]
        q = b["QQQ"].loc[a:z]; e = (1 + P["R"].loc[a:z].mean(axis=1).fillna(0)).cumprod()
        for bn, s in (("QQQ", q), ("균등", e)):
            row[bn] = C.stats(s, rf); row[bn]["curve"] = [[str(d.date()), round(float(v), 4)] for d, v in (s / s.iloc[0]).resample("W").last().items()]
        res["periods"][nm] = row
        print(f"\n■ {nm}")
        for k, v in row.items(): print(f"  {k:8s} CAGR {v['CAGR']:7.1%}  MDD {v['MDD']:5.0%}  샤프 {v['Sharpe']:.2f}")
    print(f"\nDeflated Sharpe (시도 {len(tr)}회 보정): {p_dsr:.3f}  · 우연 기준 샤프 {sr0:.2f}")
    (OUT / "unseal.json").write_text(json.dumps(res, ensure_ascii=False, default=float), encoding="utf-8")
