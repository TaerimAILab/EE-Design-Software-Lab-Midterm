"""기둥 3 · 역설계 표. 투자자가 고를 손잡이(σ*, 슬롯 수 N, 손절폭) 격자를 평행우주에서 돌려,
설정마다 CAGR·최대낙폭 분포와 자산 경로 분위수(월별)를 저장한다. 웹 시뮬레이터가 이 표에서
'낙폭 한도를 95% 확률로 지키면서 중앙 수익이 가장 큰 설정'을 찾는다.
사용: python final/inverse.py [U=250] [λ=0.06] [기반=midterm|seal]
산출: final/out/inverse.json
"""
import sys, json, time, pathlib, itertools
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common as C, universe as UV
OUT = pathlib.Path(__file__).resolve().parent / "out"
BASEKIND = sys.argv[3] if len(sys.argv) > 3 else "midterm"
BASEP = dict(C.BASE) if BASEKIND == "midterm" else {**C.BASE, **json.loads((OUT / "seal.json").read_text(encoding="utf-8"))["params"]}
GRID = list(itertools.product([0.2, 0.3, 0.4, 0.6, 0.8, 99.0], [2, 4, 6], [0.25, 0.40, 0.55]))
MIX = [1.0, 0.75, 0.5, 0.25]   # 전략에 넣는 비율, 나머지는 국채(매일 재조정)   # σ*=99 → 엔진 끔(델타 1)
_W = {}
def init(): _W["w"] = UV.World()

def one(args):
    seed, lam = args
    px, sig, bench, rf, info = _W["w"].make(seed, lam); P = C.panels(px, sig); a, z = info["start"], info["end"]; res = []
    for s_, n_, st_ in GRID:
        nav0 = C.run({**BASEP, "sigma_star": s_, "N": n_, "stop": st_}, px, P, rf, a, z)[0]
        r = nav0.pct_change().fillna(0); rr = rf.reindex(r.index).fillna(0)
        for mx in MIX:
            nav = (1 + mx * r + (1 - mx) * rr).cumprod()
            m = nav.resample("ME").last(); m = (m / nav.iloc[0]).to_numpy()
            res.append((C.stats(nav, rf), m))
    q = bench["QQQ"].loc[a:z]; e = bench["EW"].loc[a:z]
    return seed, res, (q.resample("ME").last() / q.iloc[0]).to_numpy(), C.stats(q, rf), C.stats(e, rf)

if __name__ == "__main__":
    U = int(sys.argv[1]) if len(sys.argv) > 1 else 100; lam = float(sys.argv[2]) if len(sys.argv) > 2 else 0.06
    t0 = time.time(); allres = []
    with ProcessPoolExecutor(max_workers=14, initializer=init) as ex:
        for k, r in enumerate(ex.map(one, [(50_000 + i, lam) for i in range(U)])):
            allres.append(r)
            if (k + 1) % 25 == 0: print(f"  {k+1}/{U} 우주 · {time.time()-t0:.0f}초", flush=True)
    L = min(len(r[1][0][1]) for r in allres)
    configs = []
    for g, (s_, n_, st_, mx) in enumerate([(a, b, c, d) for a, b, c in GRID for d in MIX]):
        cg = np.array([r[1][g][0]["CAGR"] for r in allres]); md = np.array([r[1][g][0]["MDD"] for r in allres]); sh = np.array([r[1][g][0]["Sharpe"] for r in allres])
        paths = np.array([r[1][g][1][:L] for r in allres])
        configs.append(dict(sigma_star=s_, N=n_, stop=st_, mix=mx, cagr=np.round(cg, 4).tolist(), mdd=np.round(md, 4).tolist(), sharpe=np.round(sh, 3).tolist(),
                            fan=np.round(np.percentile(paths, [5, 25, 50, 75, 95], axis=0), 4).tolist()))
    qp = np.array([r[2][:L] for r in allres])
    out = dict(base=BASEKIND, base_params=BASEP, lam=lam, U=U, months=L, configs=configs,
               qqq=dict(cagr=[round(r[3]["CAGR"], 4) for r in allres], mdd=[round(r[3]["MDD"], 4) for r in allres], fan=np.round(np.percentile(qp, [5, 25, 50, 75, 95], axis=0), 4).tolist()),
               ew=dict(cagr=[round(r[4]["CAGR"], 4) for r in allres], mdd=[round(r[4]["MDD"], 4) for r in allres]))
    (OUT / f"inverse_{BASEKIND}.json").write_text(json.dumps(out), encoding="utf-8"); print("saved", time.time() - t0)
