"""소개 페이지 리플레이용 데이터: a2·B2·C1 일별 NAV, QQQ, 균등, 슬롯 상태(종목·비중), 거래, 보유했던 종목 종가. 산출: report/replay.json"""
import sys; sys.argv = sys.argv[:1]
import warnings; warnings.filterwarnings("ignore")
import json, numpy as np, pandas as pd, locust as LC
from locust_compare_all import setup
LC_, px, rf, cfg, kw = setup("4b확장")
nav, ex, tr, SV, state = LC.run(px, rf, cfg["cost"], return_slots=True, return_state=True, **kw)
dates = nav.index
qqq = pd.read_csv(LC.DATA / "QQQ.csv", index_col="Date", parse_dates=True)["Close"].reindex(px.index).ffill().loc[dates]
ew = (1 + px.pct_change().mean(axis=1).loc[dates].fillna(0)).cumprod()
held = sorted({t for day in state for t, _ in day if t})
P = px.loc[dates, held]
r = lambda v: None if pd.isna(v) else round(float(v), 2)
# 그린라이트(신호) 상태와 대기 후보: 종가 기준(그날 신호 → 다음날 체결)
r63 = px / px.shift(63) - 1; sma50 = px.rolling(50).mean(); score = r63.where((r63 >= 0.5) & (px > sma50))
s20, s200 = px.rolling(20).mean(), px.rolling(200).mean()
surge = ((px > s20) & (s20 > s20.shift(5)) & (px > sma50) & (sma50 > s200) & (px / px.shift(20) - 1 >= 0.5)).loc[dates]
SC = score.loc[dates]; first_exit = {}
for _, x in tr.sort_values("청산").iterrows():
    if x["청산"] is not None and x["종목"] not in first_exit: first_exit[x["종목"]] = pd.Timestamp(x["청산"])
cand = []
for k, dt in enumerate(dates):
    held_now = {t for t, _ in state[k] if t}
    row = SC.iloc[k].dropna().sort_values(ascending=False)
    cand.append([[t, round(float(v), 2), int(t in first_exit and first_exit[t] <= dt), int(bool(surge.at[dt, t]))] for t, v in row.items() if t not in held_now][:10])
sig = {t: "".join("1" if pd.notna(v) else "0" for v in SC[t]) for t in held}
TR = ((px > s20) & (s20 > s20.shift(5)) & (px > sma50) & (sma50 > s200)).loc[dates]          # 재진입 관문(추세 3중)
trend = {t: "".join("1" if bool(v) else "0" for v in TR[t]) for t in held}
surg = {t: "".join("1" if bool(v) else "0" for v in surge[t]) for t in held}
r63s = {t: [None if pd.isna(v) else round(float(v), 2) for v in r63.loc[dates, t]] for t in held}
first_exit_i = {t: int(dates.get_indexer([first_exit[t]])[0]) for t in first_exit if t in held}
SVn = SV / SV.iloc[0]
out = {"trend": trend, "surge": surg, "r63": r63s, "firstExit": first_exit_i, "sv": [[round(float(v), 4) for v in row] for row in SVn.values], "cand": cand, "sig": sig, "dates": [d.strftime("%Y-%m-%d") for d in dates],
       "nav": [round(float(v), 3) for v in nav / nav.iloc[0]], "qqq": [round(float(v), 3) for v in qqq / qqq.iloc[0]], "ew": [round(float(v), 3) for v in ew / ew.iloc[0]],
       "slots": [[[t, w] for t, w in day] for day in state],
       "tickers": held, "px": {t: [r(v) for v in P[t]] for t in held},
       "trades": [{"tk": x["종목"], "slot": int(x["슬롯"]), "in": str(x["진입"]), "out": None if x["청산"] is None else str(x["청산"]), "ret": round(float(x["수익률"]), 3), "why": x["사유"]} for _, x in tr.iterrows()]}
(LC.ROOT / "report").mkdir(exist_ok=True); json.dump(out, open(LC.ROOT / "report" / "replay.json", "w"), ensure_ascii=False, separators=(",", ":"))
import os; print(len(dates), "일,", len(held), "종목,", len(tr), "거래,", os.path.getsize(LC.ROOT / "report" / "replay.json") // 1024, "KB")
print(tr.groupby("종목")["수익률"].apply(lambda x: (1 + x).prod() - 1).sort_values(ascending=False).head(8).round(2).to_dict())
