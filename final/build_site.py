"""out/*.json·csv → site/data/*.json (페이지용으로 줄인 형태)"""
import json, pathlib, subprocess, sys
import numpy as np, pandas as pd
F = pathlib.Path(__file__).resolve().parent; O = F / "out"; S = F / "site" / "data"; S.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(F)); import common as C
w = lambda n, o: (S / n).write_text(json.dumps(o, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

U = json.loads((O / "unseal.json").read_text(encoding="utf-8"))
U["periods"].pop("전체 2001~2026", None)
for p in U["periods"].values():
    for s in p.values(): s["cum"] = s["curve"][-1][1] - 1
U["mid_params"] = {k: C.BASE[k] for k in U["params"]}
U["commit"] = subprocess.run(["git", "log", "-1", "--format=%h %ci", "--", "final/out/seal.json"], capture_output=True, text=True, cwd=F.parent).stdout.strip()
U["params_read"] = "컴퓨터는 중간발표의 핵심이던 방향 보정을 껐고, 슬롯을 2개로 줄여 3개월 +100% 종목만 크게 사고, 손절은 −24%로 빨리 잘랐다. 사람이라면 고르지 않았을 규칙이다."
t = U["periods"]["봉인 해제 2019~2026.10"]
U["verdict"] = (f"규칙을 미리 잠그고 처음 보는 구간에 돌린 진짜 실력은 연 {t['봉인 규칙']['CAGR']*100:.1f}% 안팎이다. QQQ({t['QQQ']['CAGR']*100:.1f}%)보다는 높지만 180종목 균등 보유({t['균등']['CAGR']*100:.1f}%)와 비슷하다. "
                "반면 엔진의 낙폭 통제는 평행우주 3,000개, 상장폐지율과 상관없이 유지됐다. 이 전략의 가치는 수익보다 덜 무너지는 데 있고, 이 프로젝트가 만든 가장 쓸모 있는 것은 숫자를 검증하는 방법이다.")
w("unseal.json", U)

if (O / "walkforward.json").exists(): w("walkforward.json", json.loads((O / "walkforward.json").read_text(encoding="utf-8")))
if (O / "mc.csv").exists():
    df = pd.read_csv(O / "mc.csv"); lams = sorted(df.lam.unique())
    rows = {f"{l:g}": {s: dict(cagr=g.sort_values("seed").CAGR.round(4).tolist(), mdd=g.sort_values("seed").MDD.round(4).tolist()) for s, g in d.groupby("strat")} for l, d in df.groupby("lam")}
    w("mc.json", dict(lams=[float(l) for l in lams], rows=rows))
for k in ("seal", "midterm"):
    p = O / f"inverse_{k}.json"
    if p.exists(): w("inverse.json", json.loads(p.read_text(encoding="utf-8")))
print(sorted(x.name for x in S.iterdir()))
