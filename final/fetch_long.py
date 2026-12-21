"""2000-01-03 ~ 최신 종가: 후보 180종목 + QQQ, SPY, ^IRX. 산출: final/data/px_long.csv, bench_long.csv"""
import sys, pathlib
import pandas as pd, yfinance as yf
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import locust as LC
OUT = pathlib.Path(__file__).resolve().parent / "data"; OUT.mkdir(exist_ok=True)
END = "2026-12-19"
px = yf.download(LC.US, start="2000-01-01", end=END, auto_adjust=True, progress=False, threads=True)["Close"]
px = px.dropna(axis=1, how="all"); px.index = pd.to_datetime(px.index).tz_localize(None)
px.to_csv(OUT / "px_long.csv")
b = yf.download(["QQQ", "SPY", "^IRX"], start="2000-01-01", end=END, auto_adjust=True, progress=False)["Close"]
b.index = pd.to_datetime(b.index).tz_localize(None); b.to_csv(OUT / "bench_long.csv")
print(px.shape, px.index.min().date(), px.index.max().date())
print("2001-01 시점 상장 종목 수:", int(px.loc["2001-01-02":"2001-01-31"].notna().any().sum()))
print("2010-01 시점:", int(px.loc["2010-01-04":"2010-01-31"].notna().any().sum()))
print("missing:", sorted(set(LC.US) - set(px.columns)))
