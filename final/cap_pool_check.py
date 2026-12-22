"""델타 상한(1·2) × 현금 풀(끔·켬) 2×2 비교. 하네스의 나머지 손잡이는 중간발표 규칙(C.BASE) 그대로.
  python final/cap_pool_check.py   → final/out/cap_pool.json
현금 풀 = locust.run(pool=True): 새로 진입하는 칸의 자본을 다른 칸의 현금으로 NAV/N에 맞춘다(주식은 건드리지 않음).
2001~2018은 '델타 2 + 현금 풀' 설계(2019~2026을 보며 고름)에 처음 보는 구간이다.
"""
import sys, json, warnings, pathlib
warnings.filterwarnings("ignore")
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
import common as C

px, sig, b, rf = C.load(); P = C.panels(px, sig); out = []
for lab, (a, z) in {"2001~2018": C.TRAIN, "2019~2026.10": C.TEST}.items():
    for cap in (1.0, 2.0):
        for pool in (False, True):
            nav, ex, tr = C.run(dict(C.BASE, cap=cap), px, P, rf, a, z, pool=pool); nav = nav.loc[a:z]; s = C.stats(nav, rf)
            r = dict(period=lab, cap=cap, pool=pool, CAGR=s["CAGR"], MDD=s["MDD"], Sharpe=s["Sharpe"], calmar=s["CAGR"] / abs(s["MDD"]),
                     expo=float(ex.loc[a:z].mean()), trades=len(tr),
                     curve=[[d.strftime("%Y-%m-%d"), round(float(v), 4)] for d, v in (nav / nav.iloc[0]).resample("W").last().dropna().items()]); out.append(r)
            print(f"{lab:13s} 상한 {cap:.0f} 현금풀 {'켬' if pool else '끔'}  연 {r['CAGR']:6.1%}  낙폭 {r['MDD']:5.0%}  샤프 {r['Sharpe']:.2f}  칼마 {r['calmar']:.2f}", flush=True)
(HERE / "out" / "cap_pool.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("저장: final/out/cap_pool.json")
