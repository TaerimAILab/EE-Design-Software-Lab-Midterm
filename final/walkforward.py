"""기둥 1-b · 워크포워드: '과거로 계속 다시 맞춘다'(중간발표 25장 A안)를 그대로 구현.
해마다 Y-1년 말까지의 데이터로만 진화 탐색 → 고른 규칙으로 Y년 1년만 운용. 2010~2026년 전 구간이 표본 외.
Y년 성과는 규칙을 Y-2년 초부터 돌려 보유 상태를 자연스럽게 만든 뒤 Y년 수익만 잘라 이어 붙인다.
사용: python final/walkforward.py [세대=10] [인구=32]
산출: final/out/walkforward.json
"""
import sys, json, time, pathlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common as C, search as S

if __name__ == "__main__":
    gens = int(sys.argv[1]) if len(sys.argv) > 1 else 10; pop = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    px, sig, b, rf = C.load(); P = C.panels(px, sig); t0 = time.time()
    rets, rets_mid, chosen = [], [], {}
    with ProcessPoolExecutor(max_workers=14, initializer=S.init) as ex:
        for Y in range(2010, 2027):
            best, res, trials = S.search(gens, pop, "2001-01-02", f"{Y-1}-12-31", Y, ex, log=lambda *_: None)
            chosen[Y] = dict(params=best, train_score=res["score"], train_cagr=float(res["CAGR"]))
            end = f"{Y}-12-31" if Y < 2026 else "2026-12-18"
            for p, store in (({**C.BASE, **best}, rets), (C.BASE, rets_mid)):
                nav = C.run(p, px, P, rf, f"{Y-2}-01-01", end)[0]
                store.append(nav.pct_change().loc[f"{Y}-01-01":end].dropna())
            print(f"  {Y}: 탐색 {len(trials)}회 · 고른 규칙 N={best['N']} σ*={best['sigma_star']:.2f} 손절={best['stop']:.2f} · "
                  f"그해 {(1+rets[-1]).prod()-1:+.1%} (고정 중간규칙 {(1+rets_mid[-1]).prod()-1:+.1%}) · {time.time()-t0:.0f}초", flush=True)
    wf = (1 + pd.concat(rets)).cumprod(); mid = (1 + pd.concat(rets_mid)).cumprod()
    idx = wf.index; q = b["QQQ"].reindex(idx); e = (1 + P["R"].loc[idx[0]:idx[-1]].mean(axis=1).fillna(0)).cumprod().reindex(idx)
    res = {nm: C.stats(s, rf) for nm, s in (("워크포워드", wf), ("중간규칙 고정", mid), ("QQQ", q), ("균등", e))}
    for k, v in res.items(): print(k, {a: round(float(x), 3) for a, x in v.items() if a in ("CAGR", "MDD", "Sharpe")})
    yr = lambda s: {int(y): float(g.iloc[-1] / g.iloc[0] - 1) for y, g in pd.concat([s.iloc[:1], s]).groupby(pd.concat([s.iloc[:1], s]).index.year)}
    m = lambda s: [[str(d.date()), round(float(v), 4)] for d, v in (s / s.iloc[0]).resample("W").last().items()]
    out = dict(chosen={str(k): v for k, v in chosen.items()}, stats={k: {a: float(x) for a, x in v.items()} for k, v in res.items()},
               curves={"워크포워드": m(wf), "중간규칙 고정": m(mid), "QQQ": m(q), "균등": m(e)})
    (pathlib.Path(__file__).resolve().parent / "out" / "walkforward.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
