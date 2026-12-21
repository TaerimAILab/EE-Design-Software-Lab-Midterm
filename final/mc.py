"""기둥 2 · 평행우주 검증. 상장폐지율 λ 시나리오마다 U개 우주에서 전략들을 돌린다.
전략: 중간발표 규칙(4b 확장), 봉인 규칙(기둥 1), 엔진 없이(중간 규칙 하네스 + 델타 항상 1). 기준: QQQ, 균등.
사용: python final/mc.py [U=1000] [λ목록=0,0.03,0.06,0.10]
산출: final/out/mc.csv (우주×전략 한 줄씩)
"""
import sys, json, time, pathlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common as C, universe as UV
OUT = pathlib.Path(__file__).resolve().parent / "out"
SEAL = json.loads((OUT / "seal.json").read_text(encoding="utf-8"))["params"]
STRATS = {"중간발표 규칙": dict(C.BASE), "봉인 규칙": {**C.BASE, **SEAL}, "엔진 없이": {**C.BASE, "sigma_star": 99.0}}
_W = {}
def init(): _W["w"] = UV.World()

def one(args):
    seed, lam = args
    px, sig, bench, rf, info = _W["w"].make(seed, lam); P = C.panels(px, sig); a, z = info["start"], info["end"]; rows = []
    for nm, p in STRATS.items():
        nav, ex, tr = C.run(p, px, P, rf, a, z)
        s = C.stats(nav, rf); rows.append(dict(seed=seed, lam=lam, strat=nm, avg_expo=float(ex.mean()), trades=len(tr), **s))
    for c, nm in (("QQQ", "QQQ"), ("EW", "균등")):
        rows.append(dict(seed=seed, lam=lam, strat=nm, **C.stats(bench[c].loc[a:z], rf)))
    return rows

if __name__ == "__main__":
    U = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    lams = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "0,0.03,0.06,0.10").split(",")]
    jobs = [(10_000 + i, lam) for lam in lams for i in range(U)]; t0 = time.time(); rows = []
    with ProcessPoolExecutor(max_workers=14, initializer=init) as ex:
        for k, r in enumerate(ex.map(one, jobs, chunksize=4)):
            rows += r
            if (k + 1) % 200 == 0: print(f"  {k+1}/{len(jobs)} 우주 · {time.time()-t0:.0f}초", flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / "mc.csv", index=False)
    print(df.groupby(["lam", "strat"])[["CAGR", "MDD", "Sharpe"]].median().round(3).to_string())
