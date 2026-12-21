import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common as C
px, sig, b, rf = C.load(); P = C.panels(px, sig)
for a, z in (C.TEST, C.TRAIN, ("2019-01-02", "2026-12-18")):
    nav = C.run(C.BASE, px, P, rf, a, z)[0]; s = C.stats(nav, rf)
    q = b["QQQ"].loc[a:z]; e = (1 + P["R"].loc[a:z].mean(axis=1).fillna(0)).cumprod()
    print(a, z, f"4b확장 {s['CAGR']:.1%} MDD {s['MDD']:.0%} Sh {s['Sharpe']:.2f} | QQQ {C.stats(q, rf)['CAGR']:.1%} | 균등 {C.stats(e, rf)['CAGR']:.1%}")
