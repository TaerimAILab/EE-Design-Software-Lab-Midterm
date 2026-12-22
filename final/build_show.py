"""HTML 발표자료용 데이터 묶음: final/show/src.html 의 /*DATA*/ 자리에 실제 결과를 넣어 final/show/index.html 을 만든다."""
import json, pathlib, numpy as np, pandas as pd
FIN = pathlib.Path(__file__).resolve().parent; OUT = FIN / "out"; SH = FIN / "show"
U = json.loads((FIN / "site" / "data" / "unseal.json").read_text(encoding="utf-8"))
SEAL = json.loads((OUT / "seal.json").read_text(encoding="utf-8"))
TR = pd.read_csv(OUT / "seal_trials.csv"); MC = pd.read_csv(OUT / "mc.csv")
WF = json.loads((OUT / "walkforward.json").read_text(encoding="utf-8"))
INV = json.loads((OUT / "inverse_midterm.json").read_text(encoding="utf-8"))
r4 = lambda v: float(f"{v:.4g}")
P = U["periods"]; names = ["봉인 규칙", "중간발표 규칙", "엔진 없이", "QQQ", "균등"]
def per(p, curve_step=1):
    return {n: {"CAGR": r4(p[n]["CAGR"]), "MDD": r4(p[n]["MDD"]), "Sharpe": r4(p[n]["Sharpe"]),
                "c": [[d, r4(v)] for d, v in p[n]["curve"][::curve_step]]} for n in names}
D = {"hash": U["hash"], "created": SEAL["created"], "commit": U["commit"], "n_trials": U["n_trials"], "dsr": r4(U["dsr"]),
     "params": U["params"], "mid": U["mid_params"],
     "train": per(P["설계 구간 2001~2018"], 4), "test": per(P["봉인 해제 2019~2026.10"]), "fwd": per(P["중간발표 이후 2026.10~12"])}
# 진화 탐색
g = TR.groupby("gen").score.max().cummax()
D["trials"] = [[int(r.gen), round(float(r.score), 3)] for r in TR.itertuples() if r.score > -0.5]
D["best"] = [round(float(v), 3) for v in g.values]
gb0 = TR[TR.gen == 0].sort_values("score").iloc[-1]; gbl = TR.sort_values("score").iloc[-1]
D["evo"] = {"start": round(float(TR.score.iloc[0]), 3), "cagr0": r4(gb0.CAGR), "cagr1": r4(gbl.CAGR), "gens": int(TR.gen.max()) + 1}
# 워크포워드
cur = {k: [[d, r4(v)] for d, v in c] for k, c in WF["curves"].items()}
yr = {}
wfc = WF["curves"]["워크포워드"]; prev = 1.0
for y in sorted({d[:4] for d, _ in wfc}):
    last = [v for d, v in wfc if d[:4] == y][-1]; yr[y] = r4(last / prev - 1); prev = last
D["wf"] = {"stats": {k: {m: r4(v[m]) for m in ("CAGR", "MDD", "Sharpe")} for k, v in WF["stats"].items()}, "c": cur,
           "years": [{"y": y, "ret": yr.get(y), "N": c["params"]["N"], "s": r4(c["params"]["sigma_star"]), "stop": r4(c["params"]["stop"])} for y, c in sorted(WF["chosen"].items())]}
# 평행우주
m6 = MC[MC.lam == 0.06]
D["mc"] = {n: {"cagr": [round(float(v), 3) for v in m6[m6.strat == n].sort_values("seed").CAGR],
               "mdd": [round(float(v), 3) for v in m6[m6.strat == n].sort_values("seed").MDD]} for n in names}
q = m6[m6.strat == "QQQ"].set_index("seed").CAGR; e = m6[m6.strat == "균등"].set_index("seed").CAGR; d0 = m6[m6.strat == "중간발표 규칙"].set_index("seed").CAGR
D["beat"] = {"qqq": r4((d0 > q).mean()), "ew": r4((d0 > e).mean())}
med = MC.groupby(["lam", "strat"])[["CAGR", "MDD"]].median()
D["lam"] = [{"lam": float(l), **{n: {"cagr": r4(med.loc[(l, n), "CAGR"]), "mdd": r4(med.loc[(l, n), "MDD"])} for n in names}} for l in sorted(MC.lam.unique())]
D["n_univ"] = int(len(MC[["seed", "lam"]].drop_duplicates()))
# 역설계
def pick(Dd, conf=0.9):
    rows = [(c, float(np.mean(np.array(c["mdd"]) < Dd)), float(np.median(c["cagr"]))) for c in INV["configs"]]
    ok = [r for r in rows if r[1] <= 1 - conf]
    return rows, (max(ok, key=lambda r: r[2]) if ok else None)
def cfg(c): return {"s": c["sigma_star"], "N": c["N"], "stop": c["stop"], "mix": c.get("mix", 1)}
rows, best = pick(-0.5)
D["inv"] = {"U": INV["U"], "lam": INV["lam"], "months": INV["months"], "n": len(INV["configs"]),
            "pts": [[round(r[1], 3), round(r[2], 3), int(r is best)] for r in rows],
            "qqq_med": r4(float(np.median(INV["qqq"]["cagr"]))), "qqq_fan": [[r4(v) for v in f] for f in INV["qqq"]["fan"]]}
three = []
for who, Dd in [("신중한 투자자", -0.35), ("균형 투자자", -0.5), ("공격적 투자자", -0.7)]:
    _, b = pick(Dd)
    three.append({"who": who, "D": Dd, "cfg": cfg(b[0]), "viol": round(b[1], 3), "med": r4(b[2]), "fan": [[r4(v) for v in f] for f in b[0]["fan"]]})
D["inv"]["three"] = three
sweep = []
for Dd in np.round(np.arange(-0.25, -0.801, -0.05), 2):
    _, b = pick(float(Dd)); sweep.append({"D": float(Dd), **({"cfg": cfg(b[0]), "med": r4(b[2])} if b else {})})
D["inv"]["sweep"] = sweep
js = json.dumps(D, ensure_ascii=False, separators=(",", ":"))
src = (SH / "src.html").read_text(encoding="utf-8")
(SH / "index.html").write_text(src.replace("/*DATA*/null", js), encoding="utf-8")
print("data", len(js) // 1024, "KB ·", {k: D["inv"]["three"][i]["cfg"] for i, k in enumerate("abc")}, D["beat"], D["n_univ"])
print([ (y["y"], y["ret"]) for y in D["wf"]["years"]][:4], D["evo"])

import merge_dl
merge_dl.run()
