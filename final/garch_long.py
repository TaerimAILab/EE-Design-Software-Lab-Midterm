"""긴 기간(2000~) GARCH(1,1) 패널. 원본 garch_panel.forecast를 그대로 씀(매년 말 재추정, 500일 미만은 EWMA)."""
import sys, pathlib, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
D = pathlib.Path(__file__).resolve().parent / "data"

def one(args):
    t, s = args
    import garch_panel as G
    r = s.dropna().pct_change().dropna()
    return t, (G.forecast(r) if len(r) >= 60 else None)

if __name__ == "__main__":
    px = pd.read_csv(D / "px_long.csv", index_col=0, parse_dates=True)
    with ProcessPoolExecutor(max_workers=12) as ex:
        res = dict(ex.map(one, [(t, px[t]) for t in px.columns]))
    P = pd.DataFrame({t: v for t, v in res.items() if v is not None}).reindex(px.index)
    P.to_csv(D / "garch_long.csv")
    old = pd.read_csv(ROOT / "data" / "garch_panel_us.csv", index_col=0, parse_dates=True)
    a = old.loc["2020-01-02":"2026-10-23"]; b = P.reindex(a.index)[a.columns]
    print(P.shape, "2020~ 원본 대비 중앙 상대차:", float(((b - a).abs() / a).median().median()))
