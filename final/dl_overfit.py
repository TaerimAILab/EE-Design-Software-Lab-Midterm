"""과적합 검사: 해마다 만든 딥러닝 모델이 '배운 데이터'와 '다음 해'에서 얼마나 다르게 맞히는가.
  python final/dl_overfit.py      (walk와 같은 설정·같은 시드로 해마다 다시 학습, 약 6분)
기준선은 EWMA(아무것도 학습하지 않는 식)다.
  학습 구간 개선 = 그 모델이 학습한 마지막 3년(y-3 ~ y-1)에서 EWMA보다 QLIKE를 얼마나 낮췄나
  다음 해 개선   = 처음 보는 y년에서 EWMA보다 얼마나 낮췄나
  과적합 격차    = 학습 구간 개선 − 다음 해 개선  (클수록 배운 데이터에만 잘 맞음)
GARCH도 같은 두 구간에서 EWMA 대비 개선을 잰다. GARCH 숫자는 모두 표본 외라서, GARCH 격차는 '시기 차이만으로 생기는 격차'의 기준선이다.
"""
import sys, json, time, hashlib, pathlib
import numpy as np, pandas as pd
HERE = pathlib.Path(__file__).resolve().parent; OUT = HERE / "out"; sys.path.insert(0, str(HERE))
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
import dl_vol as M

px, sig, b, rf, R, F, valid, le = M.build(); dates = px.index
G = M.garch_lv(sig); G = np.where(np.isfinite(G), G, np.nan)
body = (OUT / "dl_seal.json").read_text(encoding="utf-8")
assert hashlib.sha256(body.encode("utf-8")).hexdigest() == (OUT / "dl_seal.sha256").read_text().strip(), "봉인 불일치"
cfg = json.loads(body)["cfg"]; yr = dates.year

def q(lv, rows, m, r2): return float(np.mean((lv[rows] + r2 / np.exp(lv[rows]))[m]))

log = []
for y in range(2005, int(yr.max()) + 1):
    t0 = time.time()
    a = int(np.searchsorted(dates, pd.Timestamp(f"{y}-01-01"))); z = int(np.searchsorted(dates, pd.Timestamp(f"{y+1}-01-01")))
    i0 = int(np.searchsorted(dates, pd.Timestamp(f"{y-3}-01-01")))
    net = M.train(F, le, R, valid, cfg, a, seed=y)                     # walk와 똑같은 모델
    lv = M.predict(net, F, le, R, valid, cfg["L"], i0, z)
    res = {}
    for name, rows in (("in", np.arange(i0, a - 1)), ("out", np.arange(a, min(z, len(R) - 1)))):
        r2 = R[rows + 1] ** 2
        m = ~np.isnan(lv[rows]) & ~np.isnan(G[rows]) & ~np.isnan(le[rows]) & ~np.isnan(r2)
        qe, qn, qg = q(le, rows, m, r2), q(lv, rows, m, r2), q(G, rows, m, r2)
        res[name] = dict(nn=qe - qn, garch=qe - qg, n=int(m.sum()))             # EWMA 대비 개선(클수록 좋음)
    row = dict(year=y, nn_in=res["in"]["nn"], nn_out=res["out"]["nn"], g_in=res["in"]["garch"], g_out=res["out"]["garch"])
    row["nn_gap"] = row["nn_in"] - row["nn_out"]; row["g_gap"] = row["g_in"] - row["g_out"]; log.append(row)
    print(f"  {y}  딥러닝 개선 학습 {row['nn_in']:+.4f} → 다음 해 {row['nn_out']:+.4f} (격차 {row['nn_gap']:+.4f})"
          f"  |  GARCH {row['g_in']:+.4f} → {row['g_out']:+.4f} (격차 {row['g_gap']:+.4f})  {time.time()-t0:.0f}초", flush=True)

df = pd.DataFrame(log); df.to_csv(OUT / "dl_overfit_by_year.csv", index=False)
def summ(d):
    ex = d.nn_gap - d.g_gap
    se = ex.std(ddof=1) / np.sqrt(len(ex)); t = ex.mean() / se if se > 0 else float("nan")
    from math import erf, sqrt
    p = 2 * (1 - 0.5 * (1 + erf(abs(t) / sqrt(2))))
    return dict(years=len(d), nn_in=d.nn_in.mean(), nn_out=d.nn_out.mean(), g_in=d.g_in.mean(), g_out=d.g_out.mean(),
                nn_gap=d.nn_gap.mean(), g_gap=d.g_gap.mean(), excess=ex.mean(), excess_t=t, excess_p=p,
                share_nn_gap_pos=float((d.nn_gap > 0).mean()), share_excess_pos=float((ex > 0).mean()),
                keep=float(d.nn_out.mean() / d.nn_in.mean()) if d.nn_in.mean() else float("nan"))
S = {"2005~2026": summ(df), "2005~2018": summ(df[df.year <= 2018]), "2019~2026": summ(df[df.year >= 2019])}
(OUT / "dl_overfit.json").write_text(json.dumps(dict(cfg=cfg, years=log, summary=S), ensure_ascii=False, indent=1), encoding="utf-8")
for k, s in S.items():
    print(f"■ {k}: 딥러닝 EWMA 대비 개선 학습 {s['nn_in']:+.4f} → 다음 해 {s['nn_out']:+.4f} (유지율 {s['keep']:.0%})"
          f" · GARCH {s['g_in']:+.4f} → {s['g_out']:+.4f} · 초과 격차 {s['excess']:+.4f} (t={s['excess_t']:.2f}, p={s['excess_p']:.3f}, 양수인 해 {s['share_excess_pos']:.0%})")
print("저장: final/out/dl_overfit.json, dl_overfit_by_year.csv")
