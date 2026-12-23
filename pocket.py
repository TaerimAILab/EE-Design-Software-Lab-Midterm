"""
최종 모델: 중간발표 모델(4b 확장) + 델타 상한 2 + 현금 주머니.
델타가 1을 넘는 몫은 그날 다른 슬롯이 놀리는 현금에서만 가져온다. 현금이 모자라면 비례로 줄인다 → 계좌 전체 투자 비율은 100% 이하(빚 없음).
발표 HTML(4b확장_소개.html) 안의 규칙 엔진 ENG.run 을 파이썬으로 옮긴 것. 상한 1에서는 locust.py 의 중간발표 모델과 같은 규칙이다.

사용: python pocket.py             # 비교표 + 딥러닝 대조군 + 발표 숫자 대조 (약 10초)
산출: data/pocket_result.csv, data/pocket_nav.csv
"""
import pathlib, sys
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent; DATA = ROOT / "data"
START, END, COST = "2019-01-02", "2026-10-23", 0.0005


def load():
    """종가, GARCH 예측 변동성, 일간 무위험금리, QQQ"""
    import locust as LC
    from locust_4b_ab import px, rf
    sig = pd.read_csv(DATA / "garch_panel_us.csv", index_col=0, parse_dates=True).reindex(index=px.index, columns=px.columns)
    qqq = pd.read_csv(DATA / "QQQ.csv", index_col="Date", parse_dates=True)["Close"].reindex(px.index).ffill()
    return px, sig, rf, qqq


def indicators(px, sig):
    R = px.pct_change(fill_method=None); s20, s50, s200 = (px.rolling(n).mean() for n in (20, 50, 200))
    up2, dn2 = (R.where(R > 0, 0.0) ** 2).where(R.notna()).rolling(20).sum(), (R.where(R <= 0, 0.0) ** 2).where(R.notna()).rolling(20).sum()
    r63, r20 = px / px.shift(63) - 1, px / px.shift(20) - 1
    green20 = (px > s20) & (s20 > s20.shift(5))
    a = dict(R=R.fillna(0.0), r63=r63, r20=r20, rv=R.rolling(20).std() * np.sqrt(252), up=up2 / (up2 + dn2),
             s_dir=sig * np.sqrt((2 * dn2 / (up2 + dn2)).clip(0.25, 2)),             # 하방 보정한 예측 변동성
             mu=pd.DataFrame(np.where(green20, 1.25, 0.75), px.index, px.columns).where(s20.notna(), 1.0),
             trend=green20 & (px > s50) & (s50 > s200), green=(r63 >= 0.5) & (px > s50), px=px)
    return {k: v.to_numpy() for k, v in a.items()}


def run(px, sig, rf, cap=2.0, start=START, end=END, ss=0.6, stop=0.4, k=0.6, u=0.6, surge=0.5, hold=20, n=4):
    """반환: 자산 곡선(1에서 시작), 계좌 투자 비율, 매매 목록"""
    I = indicators(px, sig); dates = px.loc[start:end].index; s0 = px.index.get_loc(dates[0]); rfv = rf.reindex(px.index).to_numpy()
    P, r63 = I["px"], I["r63"]; cols = list(px.columns)
    sl = [dict(t=-1, V=1 / n, w=0.0, V0=0.0, i0=0, pk=0.0, v0=np.nan, pend=None) for _ in range(n)]
    last, trades, nav, expo = {}, [], [], []

    def target(c, a):                                                            # 델타 = 목표 변동성 / 예측 변동성 × 추세 배수, 상한 cap
        g = I["s_dir"][a, c]
        return min(ss / g * I["mu"][a, c], cap) if g > 0 else None

    for i in range(len(dates)):
        a = s0 + i
        for s in sl:                                                             # 1) 오늘 수익
            r = I["R"][a, s["t"]] if s["t"] >= 0 else 0.0
            q = s["w"] * r + (1 - s["w"]) * rfv[a]; s["V"] *= 1 + q
            if s["t"] >= 0: s["w"] = s["w"] * (1 + r) / (1 + q) if 1 + q > 0 else 0.0
        before, fresh = [s["w"] for s in sl], []
        for j, s in enumerate(sl):                                               # 2) 어제 결정을 오늘 종가에 체결
            p, s["pend"] = s["pend"], None
            if p is None: continue
            if p["y"] == "swap":
                s["V"] -= s["V"] * s["w"] * COST
                trades.append(dict(종목=cols[s["t"]], 슬롯=j, 진입=dates[s["i0"]].date(), 청산=dates[i].date(), 수익률=s["V"] / s["V0"] - 1, 사유=p["why"]))
                last[s["t"]] = i; s["t"] = -1; s["w"] = 0.0; before[j] = 0.0
            if p["y"] in ("enter", "swap") and p["new"] is not None:
                c = p["new"]; w = target(c, a); s.update(t=c, w=cap if w is None else w, i0=i, pk=P[a, c], v0=I["rv"][a, c]); fresh.append(j)
            if p["y"] == "rebal": s["w"] = p["w"]
        if cap > 1:                                                              # 현금 주머니: 필요한 돈 > 쉬는 현금이면 비례로 줄인다
            need = sum(max(s["w"] - 1, 0) * s["V"] for s in sl); idle = sum(max(1 - s["w"], 0) * s["V"] for s in sl)
            if need > idle:
                for s in sl:
                    if s["w"] > 1: s["w"] = 1 + (s["w"] - 1) * idle / need
        for j, s in enumerate(sl):
            s["V"] -= s["V"] * abs(s["w"] - before[j]) * COST
            if j in fresh: s["V0"] = s["V"]
        held = {s["t"] for s in sl}                                              # 3) 오늘 종가로 내일 할 일 결정
        cand = sorted((c for c in np.flatnonzero(I["green"][a]) if c not in held), key=lambda c: -r63[a, c])
        cand = [c for c in cand if c not in last or I["trend"][a, c] or i - last[c] >= 63]
        take = lambda: cand.pop(0) if cand else None
        for s in sl:
            if s["t"] < 0:
                c = take()
                if c is not None: s["pend"] = dict(y="enter", new=c)
                continue
            c, why = s["t"], None
            if not np.isnan(P[a, c]):
                s["pk"] = max(s["pk"], P[a, c])
                if P[a, c] <= (1 - stop) * s["pk"]: why = "손절"
            if why is None and i - s["i0"] >= hold and I["rv"][a, c] < k * s["v0"] and I["up"][a, c] < u: why = "횡보 탈출"
            if why is None:
                E = target(c, a)
                if E is not None and abs(E - s["w"]) > max(0.15 * E, 0.05): s["pend"] = dict(y="rebal", w=E)
            else: s["pend"] = dict(y="swap", new=take(), why=why)
        if all(s["t"] >= 0 and (s["pend"] is None or s["pend"]["y"] == "rebal") for s in sl):   # 교체: 판 종목이 재폭발하면 가장 약한 보유 종목과 맞바꿈
            su = next((c for c in cand if I["trend"][a, c] and I["r20"][a, c] >= surge and c in last), None)
            weak = [s for s in sl if i - s["i0"] >= hold and not I["green"][a, s["t"]]]
            if su is not None and weak:
                m = min(weak, key=lambda s: -9.0 if np.isnan(r63[a, s["t"]]) else r63[a, s["t"]]); m["pend"] = dict(y="swap", new=su, why="교체")
        V = sum(s["V"] for s in sl); nav.append(V); expo.append(sum(s["V"] * s["w"] for s in sl) / V)
    for j, s in enumerate(sl):
        if s["t"] >= 0: trades.append(dict(종목=cols[s["t"]], 슬롯=j, 진입=dates[s["i0"]].date(), 청산=None, 수익률=s["V"] / s["V0"] - 1, 사유="보유 중"))
    nav = pd.Series(nav, index=dates)
    return nav / nav.iloc[0], pd.Series(expo, index=dates), pd.DataFrame(trades)


def stats(nav, rf):
    r = nav.pct_change().dropna(); ex = r - rf.reindex(r.index); cagr = nav.iloc[-1] ** (252 / len(r)) - 1; mdd = (nav / nav.cummax() - 1).min()
    return dict(CAGR=cagr, MDD=mdd, 샤프=ex.mean() / ex.std() * np.sqrt(252), 칼마=cagr / -mdd, 배수=nav.iloc[-1])


DECK = {"중간발표 (델타 상한 1)": (0.854, -0.553, 1.33, 1.54, 123), "지금 모델 (델타 상한 2 + 현금 주머니)": (0.958, -0.517, 1.38, 1.85, 187)}   # 발표에 쓴 숫자

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")
    px, sig, rf, qqq = load(); rows, navs = {}, {}
    for name, cap in (("중간발표 (델타 상한 1)", 1.0), ("델타 상한 1.5 + 현금 주머니", 1.5), ("지금 모델 (델타 상한 2 + 현금 주머니)", 2.0)):
        nav, ex, tr = run(px, sig, rf, cap); rows[name] = {**stats(nav, rf), "평균 투자": ex.mean(), "최대 투자": ex.max(), "매매": len(tr)}; navs[name] = nav
    q = qqq.loc[START:END]; q = q / q.iloc[0]; rows["QQQ"] = {**stats(q, rf), "평균 투자": 1.0, "최대 투자": 1.0, "매매": 0}; navs["QQQ"] = q
    if (DATA / "dl_panel_us.csv").exists():                                     # 대조군: 변동성 예측표만 딥러닝(GRU)으로 바꿔 같은 엔진에 넣는다
        dl = pd.read_csv(DATA / "dl_panel_us.csv", index_col=0, parse_dates=True).reindex(index=px.index, columns=px.columns)
        for name, cap in (("대조군: 딥러닝 예측 (델타 상한 1)", 1.0), ("대조군: 딥러닝 예측 (델타 상한 2 + 현금 주머니)", 2.0)):
            nav, ex, tr = run(px, dl, rf, cap); rows[name] = {**stats(nav, rf), "평균 투자": ex.mean(), "최대 투자": ex.max(), "매매": len(tr)}; navs[name] = nav
    T = pd.DataFrame(rows).T; T.to_csv(DATA / "pocket_result.csv", encoding="utf-8-sig"); pd.DataFrame(navs).to_csv(DATA / "pocket_nav.csv", encoding="utf-8-sig")
    print(f"■ {START} ~ {END}  (편도 비용 {COST:.2%})")
    for n, r in rows.items():
        print(f"  연수익 {r['CAGR']:6.1%}  낙폭 {r['MDD']:6.1%}  샤프 {r['샤프']:.2f}  칼마 {r['칼마']:.2f}  ×{r['배수']:<5.1f} 투자 비율 평균 {r['평균 투자']:4.0%} 최대 {r['최대 투자']:6.1%}   {n}")
    print("■ 발표 숫자와 대조")
    for n, d in DECK.items():
        r = rows[n]; ok = (round(r["CAGR"], 3), round(r["MDD"], 3), round(r["샤프"], 2), round(r["칼마"], 2), round(r["배수"])) == d
        print(f"  {'일치 ✔' if ok else '차이 있음 ✘'}  {n}")
