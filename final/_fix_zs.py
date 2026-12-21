import pandas as pd, yfinance as yf, sys
p = sys.argv[1]
px = pd.read_csv(p+"/px_long.csv", index_col=0, parse_dates=True)
z = yf.download("ZS", start="2000-01-01", end="2026-12-19", auto_adjust=True, progress=False)["Close"]
z.index = pd.to_datetime(z.index).tz_localize(None)
px["ZS"] = z.iloc[:,0] if hasattr(z, "columns") else z
px = px.reindex(sorted(px.columns), axis=1); px.to_csv(p+"/px_long.csv")
old = pd.read_csv(sys.argv[2], index_col=0, parse_dates=True)
print("orig cols", old.shape[1], "new", px.shape[1], "only in orig:", sorted(set(old.columns)-set(px.columns)))
a = old.loc["2019-01-02":"2026-10-23"].pct_change(); b = px.reindex(a.index)[old.columns.intersection(px.columns)].pct_change()
d = (a[b.columns]-b).abs()
print("max abs daily-return diff (median over tickers):", float(d.max().median()), "worst:", d.max().nlargest(5).round(4).to_dict())
