"""데이터 출처·처리 사슬 증명 (VS Code 터미널에서 실행)
  python final/data_proof.py            # 1~5단계 (오프라인, 약 1분)
  python final/data_proof.py --live     # + 6단계: Yahoo Finance에서 지금 다시 받아 저장본과 대조 (인터넷 필요)
단계: 1 받은 코드 · 2 원본 파일 지문(SHA-256) · 3 처리 사슬 · 4 실제 값 샘플 · 5 파일에서 결과 다시 계산 · (6 원천 대조)
"""
import sys, hashlib, json, time, datetime as dt
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; D = HERE / "data"; OUT = HERE / "out"
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))
B, Y, G, V, R, Z = "\033[1m", "\033[33m", "\033[32m", "\033[35m", "\033[31m", "\033[0m"
LIVE = "--live" in sys.argv

def head(n, t): print(f"\n{Y}{B}[{n}] {t}{Z}")
import unicodedata
def pad(t, n): return t + " " * max(0, n - sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in t))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def show(p, df=None):
    df = pd.read_csv(p, index_col=0, parse_dates=True) if df is None else df
    m = dt.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    print(f"  {B}{p.relative_to(ROOT).as_posix():32s}{Z} {df.shape[0]:>6,}일 × {df.shape[1]:>3}열  {df.index.min().date()} ~ {df.index.max().date()}  "
          f"저장 {m}  SHA-256 {G}{sha(p)[:16]}…{Z}")
    return df

print(f"{B}데이터 출처 · 처리 사슬 증명{Z}   (실행 {dt.datetime.now():%Y-%m-%d %H:%M})")

head(1, "어디서 받았나: 코드 그대로")
src = (HERE / "fetch_long.py").read_text(encoding="utf-8").splitlines()
for i, l in enumerate(src, 1):
    if "yf.download" in l or "END =" in l or l.startswith("import pandas"):
        print(f"  final/fetch_long.py:{i:<3} {V}{l.strip()[:120]}{Z}")
print("  → 출처: Yahoo Finance (yfinance 라이브러리), 수정주가(auto_adjust=True: 분할·배당 반영 종가)")

head(2, "원본 파일 지문: 한 글자만 바뀌어도 SHA-256이 완전히 바뀐다")
px = show(D / "px_long.csv"); bench = show(D / "bench_long.csv")
print(f"  종목 {px.shape[1]}개 · 벤치마크 {', '.join(bench.columns)}")

head(3, "처리 사슬: 원본 → 예측표 → 결과")
gl = show(D / "garch_long.csv"); dl = show(D / "dl_long.csv")
chain = [("px_long.csv", "fetch_long.py", "Yahoo 종가"), ("garch_long.csv", "garch_long.py", "GARCH(1,1) 해마다 추정"),
         ("dl_long.csv", "dl_vol.py walk", "GRU 해마다 재학습 (22개)"), ("out/dl_compare.json", "dl_compare.py", "정확도·전략 비교")]
print("  " + f"  {G}→{Z}  ".join(f"{B}{a}{Z}" for a, *_ in chain))
for a, s, t in chain: print(f"    {a:22s} ← {s:16s} {t}")
seal = (OUT / "dl_seal.json").read_text(encoding="utf-8")
ok = hashlib.sha256(seal.encode("utf-8")).hexdigest() == (OUT / "dl_seal.sha256").read_text().strip()
print(f"  딥러닝 설정 봉인 SHA-256 {G}{(OUT / 'dl_seal.sha256').read_text().strip()[:16]}…{Z}  일치 {G+'✔' if ok else R+'✘'}{Z}")

head(4, "실제 값 샘플: 누구나 아는 날로 확인")
q = bench["QQQ"]; qr = q.pct_change()
for d, why in (("2020-03-16", "코로나 폭락일"), ("2020-03-24", "폭락 후 반등일"), ("2022-11-10", "CPI 발표 급등일")):
    print(f"  {d} QQQ 하루 수익률 {R if qr[d] < 0 else G}{qr[d]*100:+6.2f}%{Z}   ({why})")
ex = px.loc["2024-06-07", ["AAPL", "NVDA", "MSFT"]] if "MSFT" in px.columns else px.loc["2024-06-07", ["AAPL", "NVDA"]]
print("  2024-06-07 수정종가 " + "  ".join(f"{k} {v:,.2f}" for k, v in ex.items()) + "   (NVDA 10:1 분할 직전 금요일)")
r = px.pct_change(fill_method=None)
print(f"  NVDA 2024-06-10 하루 수익률 {r.loc['2024-06-10', 'NVDA']*100:+.2f}%  ← 분할일인데 −90%가 아님 = 수정주가가 맞게 반영됨")

head(5, "파일에서 결과 다시 계산 (2019-01 ~ 2026-10, 같은 하네스)")
import common as C
t0 = time.time(); px_, sig, b_, rf = C.load()
nn_ = pd.read_csv(D / "dl_long.csv", index_col=0, parse_dates=True).reindex(px_.index)[px_.columns]
a, z = C.TEST
saved = json.loads((OUT / "dl_compare.json").read_text(encoding="utf-8"))["strategy"]["2019-01 ~ 2026-10"]
for nm, s_ in (("GARCH 엔진", sig), ("딥러닝 엔진", nn_)):
    nav = C.run(C.BASE, px_, C.panels(px_, s_), rf, a, z)[0].loc[a:z]; st = C.stats(nav, rf); cal = st["CAGR"] / abs(st["MDD"])
    same = abs(cal - saved[nm]["calmar"]) < 1e-6
    print(f"  {pad(nm, 12)} 연수익 {st['CAGR']*100:5.1f}%  낙폭 {st['MDD']*100:6.1f}%  칼마 {B}{cal:.2f}{Z}   저장된 결과와 {G+'일치 ✔' if same else R+'불일치 ✘'}{Z}")
print(f"  ({time.time()-t0:.0f}초)")

manifest = {p.name: dict(sha256=sha(p), rows=int(df.shape[0]), cols=int(df.shape[1]), start=str(df.index.min().date()), end=str(df.index.max().date()))
            for p, df in ((D / "px_long.csv", px), (D / "bench_long.csv", bench), (D / "garch_long.csv", gl), (D / "dl_long.csv", dl))}
(OUT / "data_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")

if LIVE:
    head(6, "원천 대조: Yahoo Finance에서 지금 다시 받아 저장본과 비교")
    import yfinance as yf
    tk = ["AAPL", "NVDA", "TSLA", "AMD", "QQQ"]
    try:
        now = yf.download(tk, start="2019-01-01", end="2026-10-24", auto_adjust=True, progress=False)["Close"]
        now.index = pd.to_datetime(now.index).tz_localize(None)
        for t in tk:
            old = (bench if t == "QQQ" else px)[t].loc["2019-01-01":"2026-10-23"]
            j = old.pct_change().align(now[t].pct_change(), join="inner")
            d = (j[0] - j[1]).abs().dropna()
            c = np.corrcoef(*[x.loc[d.index] for x in j])[0, 1]
            print(f"  {t:5s} 일간 수익률 {len(d):,}일 비교 · 상관 {G}{c:.6f}{Z} · 99% 날의 차이 < {d.quantile(.99)*100:.3f}%p")
        print("  → 저장본 = Yahoo 원천 (수정주가는 새 배당이 생기면 과거 값이 비율로 조금 바뀌어, 가격보다 수익률로 비교)")
    except Exception as e:
        print(f"  {R}다운로드 실패: {e}{Z}  (인터넷·Yahoo 차단 여부 확인)")

print(f"\n{G}{B}✔ 끝.{Z} 지문 목록 저장: final/out/data_manifest.json")
