"""
메뚜기떼 모멘텀 전략: 극단적 모멘텀 종목에 FOMO 진입 → CPPI로 하방 관리 → 하한에 닿으면 남은 돈으로 다음 모멘텀 종목으로 이동.
규칙(모두 사전 고정, 결과를 보고 고르지 않음):
  - 슬롯 N개(기본 4)에 자금 균등 배분. 각 슬롯은 한 번에 한 종목.
  - 진입 신호: 63거래일 수익률 ≥ THR(기본 +50%) 이고 종가 > 50일 이동평균. 신호 강도(63일 수익률) 순으로 빈 슬롯에 배정.
  - 보유 규칙(mode):
      cppi   E = min(m·(V−F)/V, 1), F = 0.8 × 진입 후 슬롯 고점. E < 0.05 이면 청산 후 다음 종목으로 이동.
      stop   전량 보유, 슬롯 가치가 진입 후 고점의 80% 이하로 떨어지면 청산·이동 (단순 추적 손절)
      hold   전량 보유, HOLD일 경과 시 청산·이동 (보호 없음; HOLD=21이면 매월 교체하는 고전 모멘텀)
  - 청산한 종목은 COOLDOWN일 동안 재진입 금지. 신호 종가 → 다음날 종가 체결. 밴드 리밸런싱 15%.
  - 비용: 미국 0.05%, 한국 0.15%. 현금: 미국 T-bill, 한국 연 2.5%(가정).
주의: 후보군은 2026년 현재 상장된 종목을 지금 시점에 고른 목록이라 생존 편향·사후 지식 편향이 있다(상장폐지 종목 없음, 2026 승자 포함).
산출: data/universe_{us,kr}.csv, data/locust_trades_<시장>.csv, locust.png
"""
import sys
if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")   # 한글 윈도 기본 인코딩(cp949)에서도 기호가 깨지거나 멈추지 않게
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
plt.rcParams["font.family"] = "AppleGothic"; plt.rcParams["axes.unicode_minus"] = False
pd.set_option("display.width", 230)
ROOT = Path(__file__).resolve().parent; DATA = ROOT / "data"
START, END = "2019-01-02", "2026-10-23"
US = """AAPL MSFT NVDA AMZN GOOGL META TSLA AVGO ORCL AMD MU INTC QCOM TXN ADI MRVL LRCX KLAC AMAT ASML TSM ARM SMCI DELL HPE ANET CSCO IBM
PLTR SNOW CRWD PANW ZS NET DDOG MDB NOW CRM ADBE INTU SHOP UBER ABNB DASH RBLX RDDT APP HOOD COIN MSTR SOFI AFRM UPST PYPL XYZ NFLX SPOT ROKU TTD
CVNA CELH HIMS TEM RKLB ASTS LUNR IONQ RGTI QBTS QUBT OKLO SMR NNE VST CEG NRG TLN GEV ETN VRT PWR CLS FN COHR LITE CIEN WDC STX SNDK NBIS ALAB CRDO
SOUN BBAI AI PATH U DOCU ZM TWLO OKTA MNDY GTLB ESTC NTNX PSTG LLY NVO GE BA RTX LMT NOC GD HWM AXON KTOS AVAV CAT DE UNH JNJ MRK PFE ABBV AMGN
GILD VRTX REGN WMT COST HD LOW NKE SBUX MCD KO PEP PG XOM CVX OXY JPM GS MS BAC C WFC SCHW BLK KKR APO BX V MA AXP NEM AEM FCX SCCO MARA RIOT
CLSK IREN CIFR WULF CORZ GME CRWV OPEN SERV JOBY ACHR ONDS UUUU MP LAC ALB""".split()
KR = """005930.KS 000660.KS 373220.KS 207940.KS 005380.KS 000270.KS 068270.KS 035420.KS 035720.KS 105560.KS 055550.KS 012330.KS 051910.KS 006400.KS
028260.KS 003670.KS 005490.KS 012450.KS 329180.KS 009540.KS 010140.KS 042660.KS 034020.KS 267260.KS 010120.KS 298040.KS 009150.KS 011200.KS 064350.KS
079550.KS 047810.KS 000810.KS 032830.KS 086790.KS 316140.KS 015760.KS 033780.KS 017670.KS 030200.KS 066570.KS 003550.KS 034730.KS 096770.KS 018260.KS
323410.KS 259960.KS 352820.KS 011070.KS 042700.KS 000100.KS 128940.KS 090430.KS 278470.KS 010130.KS 086280.KS 000720.KS 006800.KS 039490.KS 071050.KS
003490.KS 004020.KS 010950.KS 251270.KS 036570.KS 097950.KS 271560.KS 161390.KS 011170.KS 000250.KQ 247540.KQ 086520.KQ 196170.KQ 028300.KQ 141080.KQ
214150.KQ 145020.KQ 058470.KQ 357780.KQ 240810.KQ 039030.KQ 277810.KQ 348370.KQ 263750.KQ 293490.KQ 095340.KQ 214450.KQ 087010.KQ 298380.KQ 310210.KQ
403870.KQ 064760.KQ 222800.KQ 005290.KQ 036930.KQ 067310.KQ 140410.KQ 950160.KQ 237690.KQ 112040.KQ 035900.KQ 041510.KQ 122870.KQ 060280.KQ 108860.KQ
042000.KQ 018290.KQ 257720.KQ 454910.KS 010620.KS 443060.KS""".split()
MKT = {"미국": dict(tickers=US, file="universe_us.csv", cost=0.0005, bench="QQQ", bench_name="QQQ"),
       "한국": dict(tickers=KR, file="universe_kr.csv", cost=0.0015, bench="KS11", bench_name="코스피")}


def panel(name, cfg, refresh=False):
    path = DATA / cfg["file"]
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col=0, parse_dates=True)
    import yfinance as yf
    px = yf.download(cfg["tickers"], start="2017-06-01", end="2026-10-24", auto_adjust=True, progress=False, threads=True)["Close"]
    px = px.dropna(axis=1, how="all"); px.to_csv(path)
    return px


def rf_series(name, idx):
    if name == "한국":
        return pd.Series(0.025 / 252, index=idx)
    irx = pd.read_csv(DATA / "IRX.csv", index_col="Date", parse_dates=True)["Close"]
    return (irx / 100 / 252).reindex(idx, method="ffill").shift(1).bfill()


def run(px, rf, cost, mode, N=4, thr=0.5, m=5.0, floor=0.8, hold=126, cooldown=63, return_slots=False, pick="top", topk=5, seed=None, sig=None, sigma_star=0.6, cap=1.0, stop=0.4, mult=None, borrow_spread=0.02, vx=None, cooldown_mo=None, reentry_ok=None, reprio=False, swap=None, return_state=False, pool=False):
    R = px.pct_change(); r63 = px / px.shift(63) - 1
    score = r63.where((r63 >= thr) & (px > px.rolling(50).mean()))
    dates = px.loc[START:END].index
    slots = [dict(tk=None, V=1.0 / N, w=0.0, peak=None, V0=None, i0=None, pend=None) for _ in range(N)]
    last_exit, trades, nav, expo, slotv, state = {}, [], [], [], [], []
    rng_pick = np.random.default_rng(seed)
    for i, dt in enumerate(dates):
        rf_t = rf.loc[dt]
        for s in slots:                                                       # 1) 오늘 수익 반영
            rr = 0.0
            if s["tk"] is not None:
                rr = R.at[dt, s["tk"]]; rr = 0.0 if pd.isna(rr) else rr
            cash_rate = rf_t if s["w"] <= 1 else rf_t + borrow_spread / 252   # 비중 >1 이면 차입: 무위험금리 + 스프레드
            ret = s["w"] * rr + (1 - s["w"]) * cash_rate
            s["V"] *= 1 + ret
            if s["tk"] is not None:
                s["w"] = s["w"] * (1 + rr) / (1 + ret) if (1 + ret) > 0 else 0.0
                s["peak"] = max(s["peak"], s["V"])
        for si, s in enumerate(slots):                                        # 2) 전일 결정 체결(오늘 종가)
            p = s["pend"]; s["pend"] = None
            if p is None:
                continue
            if p["type"] in ("exit", "swap"):
                s["V"] -= s["V"] * s["w"] * cost
                trades.append({"종목": s["tk"], "슬롯": si, "진입": dates[s["i0"]].date(), "청산": dt.date(), "보유일": i - s["i0"],
                               "수익률": s["V"] / s["V0"] - 1, "청산시 고점대비": s["V"] / s["peak"] - 1, "사유": p["why"]})
                last_exit[s["tk"]] = (i, p["why"]); s.update(tk=None, w=0.0)
            if p["type"] in ("enter", "swap") and p.get("new"):
                if pool:                                                      # 현금 풀: 새로 진입하는 칸의 자본을 NAV/N 에 맞춤(다른 칸의 '현금'만 주고받음, 주식은 건드리지 않음)
                    tot = sum(o["V"] for o in slots); target = tot / N; gap = target - s["V"]; others = [o for o in slots if o is not s]
                    if gap > 0:                                               # 부족분: 다른 칸의 현금에서 비례로 가져옴
                        avail = sum(o["V"] * (1 - o["w"]) for o in others); take = min(gap, avail)
                        if take > 0:
                            for o in others:
                                c = o["V"] * (1 - o["w"]); x = take * c / avail; stock = o["V"] * o["w"]; o["V"] -= x; o["w"] = stock / o["V"] if o["V"] > 0 else 0.0
                                if o["peak"] is not None: o["peak"] = max(o["peak"] - x, o["V"]); 
                                if o["V0"] is not None: o["V0"] -= x
                            s["V"] += take
                    elif gap < 0:                                             # 초과분: 다른 칸(작은 칸부터)에 나눠 줌
                        give = -gap
                        for o in sorted(others, key=lambda o: o["V"]):
                            x = min(give, max(target - o["V"], 0.0))
                            if x <= 0: continue
                            stock = o["V"] * o["w"]; o["V"] += x; o["w"] = stock / o["V"]
                            if o["peak"] is not None: o["peak"] += x
                            if o["V0"] is not None: o["V0"] += x
                            give -= x
                        s["V"] -= (-gap - give)
                if mode == "cppi":
                    tw = min(m * (1 - floor), 1.0)
                elif mode == "volstop":                                      # GARCH 예측 변동성으로 비중 결정
                    sg = sig.at[dt, p["new"]] if p["new"] in sig.columns else np.nan
                    mu = mult.at[dt, p["new"]] if (mult is not None and p["new"] in mult.columns and pd.notna(mult.at[dt, p["new"]])) else 1.0
                    tw = min(sigma_star / sg * mu, cap) if (pd.notna(sg) and sg > 0) else cap
                else:
                    tw = 1.0
                s["V"] -= s["V"] * tw * cost
                s.update(tk=p["new"], w=tw, peak=s["V"], V0=s["V"], i0=i, pxpk=px.at[dt, p["new"]])
                if vx is not None or (swap is not None and "ref" in swap):  # 모멘텀 소실 탈출·교체 판단용: 진입 시 기준 변동성
                    s["vol0"] = (vx if vx is not None else swap)["ref"].at[dt, p["new"]]
            if p["type"] == "rebal":
                s["V"] -= s["V"] * abs(p["w"] - s["w"]) * cost; s["w"] = p["w"]
        held = {s["tk"] for s in slots if s["tk"]}                           # 3) 오늘 종가로 내일 할 일 결정
        sc = score.loc[dt].dropna().sort_values(ascending=False)
        def cool_ok(t):                                                       # 재진입 금지: 횡보(모멘텀 소실)로 판 종목은 cooldown_mo, 그 외는 cooldown
            if t not in last_exit: return True
            if reentry_ok is not None and t in reentry_ok.columns and bool(reentry_ok.at[dt, t]): return True   # 4b-b: 단기·중기·장기 추세 모두 유지면 즉시 재진입 허용
            j, why0 = last_exit[t]
            cd = cooldown_mo if (cooldown_mo is not None and str(why0).startswith("모멘텀")) else cooldown
            return i - j >= cd
        cand = [t for t in sc.index if t not in held and cool_ok(t)]
        if reprio: cand = [t for t in cand if t in last_exit] + [t for t in cand if t not in last_exit]   # 판 종목 재진입 우선
        def take():
            if not cand:
                return None
            if pick == "random":                                             # 신호 상위 topk 중 무작위 1개 (운 vs 순위 효과 분리용)
                return cand.pop(int(rng_pick.integers(0, min(topk, len(cand)))))
            return cand.pop(0)
        for s in slots:
            if s["tk"] is None:
                nw = take()
                if nw: s["pend"] = {"type": "enter", "new": nw}
                continue
            why = None
            if mode == "cppi":
                F = floor * s["peak"]; E = min(m * max(s["V"] - F, 0.0) / s["V"], 1.0)
                if E < 0.05: why = "하한 도달"
                elif abs(E - s["w"]) > max(0.15 * E, 0.05): s["pend"] = {"type": "rebal", "w": E}
            elif mode == "volstop":                                           # 주가가 보유 후 고점 대비 stop 하락 시 교체, 그 전엔 GARCH로 비중 조절
                pn = px.at[dt, s["tk"]]
                if pd.notna(pn):
                    s["pxpk"] = max(s["pxpk"], pn)
                    if pn <= (1 - stop) * s["pxpk"]:
                        why = f"손절(기초−{stop:.0%})"
                if why is None and vx is not None and i - s["i0"] >= vx.get("min_hold", 20):
                    rv_now = vx["rv"].at[dt, s["tk"]]; v0 = s.get("vol0", np.nan)
                    stag = vx.get("stag")
                    up_th = vx.get("up_th")                                  # 방향: 최근 N일 흔들림 중 상승 쪽 비중이 이보다 낮을 때만
                    up_ok = up_th is None or (pd.notna(vx["upshare"].at[dt, s["tk"]]) and vx["upshare"].at[dt, s["tk"]] < up_th)
                    if pd.notna(rv_now) and pd.notna(v0) and rv_now < vx["k"] * v0 and (stag is None or vx["retN"].at[dt, s["tk"]] < stag) and up_ok:
                        why = "모멘텀 소실(변동성 축소" + ("·정체" if stag is not None else "") + ("·상승 방향 약화" if up_th is not None else "") + ")"
                if why is None:
                    sg = sig.at[dt, s["tk"]]
                    if pd.notna(sg) and sg > 0:
                        mu = mult.at[dt, s["tk"]] if (mult is not None and pd.notna(mult.at[dt, s["tk"]])) else 1.0   # 추세 배수
                        E = min(sigma_star / sg * mu, cap)
                        if abs(E - s["w"]) > max(0.15 * E, 0.05): s["pend"] = {"type": "rebal", "w": E}
            elif mode == "stop":
                if s["V"] <= floor * s["peak"]: why = f"손절(고점−{1 - floor:.0%})"
            elif mode == "hold":
                if i - s["i0"] >= hold: why = f"{hold}일 경과"
            if why:
                s["pend"] = {"type": "swap", "new": take(), "why": why}
        if swap is not None and all(s["tk"] and (s["pend"] is None or s["pend"]["type"] == "rebal") for s in slots):   # 4b-c 교체: 슬롯이 다 찼을 때 재폭발 종목이 나오면 가장 약한 보유 종목과 맞바꿈
            surge = [t for t in cand if t in swap["ok"].columns and bool(swap["ok"].at[dt, t]) and (not swap.get("only_former", True) or t in last_exit)]
            def quiet(s):                                                    # a2식 횡보: 변동성 < k×진입 시 & 상승 비중 < u
                rv_, v0_, up_ = swap["rv"].at[dt, s["tk"]], s.get("vol0", np.nan), swap["upshare"].at[dt, s["tk"]]
                return pd.notna(rv_) and pd.notna(v0_) and pd.notna(up_) and rv_ < swap["k"] * v0_ and up_ < swap["u"]
            def weak_ok(s):
                off = pd.isna(score.at[dt, s["tk"]]); sell = swap.get("sell", "off")   # off: 신호 꺼짐 / a2: 횡보 / and: 둘 다
                return off if sell == "off" else quiet(s) if sell == "a2" else (off and quiet(s))
            weak = [s for s in slots if i - s["i0"] >= swap.get("min_hold", 20) and weak_ok(s)]
            if surge and weak:
                w0 = min(weak, key=lambda s: r63.at[dt, s["tk"]] if pd.notna(r63.at[dt, s["tk"]]) else -9.0)
                cand.remove(surge[0]); w0["pend"] = {"type": "swap", "new": surge[0], "why": "교체(재폭발 종목)"}
        nav.append(sum(s["V"] for s in slots)); expo.append(sum(s["V"] * s["w"] for s in slots) / nav[-1]); slotv.append([s["V"] for s in slots])
        state.append([(s["tk"], round(s["w"], 3)) for s in slots])                 # 리플레이용: 슬롯별 (종목, 비중)
    for si, s in enumerate(slots):
        if s["tk"]:
            trades.append({"종목": s["tk"], "슬롯": si, "진입": dates[s["i0"]].date(), "청산": None, "보유일": len(dates) - 1 - s["i0"],
                           "수익률": s["V"] / s["V0"] - 1, "청산시 고점대비": s["V"] / s["peak"] - 1, "사유": "보유 중"})
    out = (pd.Series(nav, index=dates), pd.Series(expo, index=dates), pd.DataFrame(trades))
    if return_slots: out = out + (pd.DataFrame(slotv, index=dates),)
    if return_state: out = out + (state,)
    return out


def perf(nav, rf):
    r = nav.pct_change().dropna(); yrs = len(r) / 252; ex = r - rf.reindex(r.index)
    return {"CAGR": (nav.iloc[-1] / nav.iloc[0]) ** (1 / yrs) - 1, "변동성": r.std() * np.sqrt(252),
            "MDD": (nav / nav.cummax() - 1).min(), "샤프": ex.mean() / ex.std() * np.sqrt(252), "누적": nav.iloc[-1] / nav.iloc[0] - 1}


def trade_stats(tr):
    c = tr[tr["사유"] != "보유 중"]
    if c.empty: return {}
    ex = c[c["사유"].str.startswith(("하한", "손절"))].copy()
    lvl = ex["사유"].map(lambda w: 0.20 if w.startswith("하한") else float(w.split("−")[1].rstrip("%)")) / 100)
    over = (ex["청산시 고점대비"] < -(lvl + 0.05)).mean() if len(ex) else np.nan
    return {"거래 수": len(c), "평균 보유일": c["보유일"].mean(), "승률": (c["수익률"] > 0).mean(), "평균 거래수익": c["수익률"].mean(),
            "최악 거래": c["수익률"].min(), "최고 거래": c["수익률"].max(), "손절선보다 5%p 이상 더 잃은 비율": over}


VARIANTS = {"메뚜기 CPPI(m=5)": dict(mode="cppi"), "추적손절(−20%)": dict(mode="stop"),
            "추적손절(−30%)": dict(mode="stop", floor=0.7), "추적손절(−40%)": dict(mode="stop", floor=0.6), "추적손절(−50%)": dict(mode="stop", floor=0.5),
            "6개월 보유(보호 없음)": dict(mode="hold", hold=126), "매월 교체(고전 모멘텀)": dict(mode="hold", hold=21)}

if __name__ == "__main__":
    refresh = "--refresh" in sys.argv
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
    for ax, (name, cfg) in zip(axes, MKT.items()):
        px = panel(name, cfg, refresh); rf = rf_series(name, px.index)
        bench = pd.read_csv(DATA / f"{cfg['bench']}.csv", index_col="Date", parse_dates=True)["Close"].reindex(px.index).ffill()
        ew = (1 + px.pct_change().mean(axis=1).fillna(0)).cumprod()
        print("=" * 120); print(f"■ {name}: 후보 {px.shape[1]}종목, {START} ~ {END}, 슬롯 4개, 진입 신호 63일 +50% & 50일선 위")
        rows, tstats, curves = {}, {}, {}
        for vn, kw in VARIANTS.items():
            nav, ex, tr = run(px, rf, cfg["cost"], **kw)
            rows[vn] = perf(nav, rf) | {"평균 주식비중": ex.mean()}; tstats[vn] = trade_stats(tr); curves[vn] = nav / nav.iloc[0]
            if vn.startswith("메뚜기"): tr.to_csv(DATA / f"locust_trades_{name}.csv", index=False); tr_main = tr
        for bn, s in ((cfg["bench_name"], bench.loc[START:END]), ("후보군 동일가중", ew.loc[START:END])):
            rows[bn] = perf(s, rf); curves[bn] = s / s.iloc[0]
        t = pd.DataFrame(rows).T
        for c in ("CAGR", "변동성", "MDD", "누적"): t[c] = t[c].map(lambda x: f"{x:+.0%}" if c == "누적" else f"{x:.1%}")
        t["샤프"] = t["샤프"].map(lambda x: f"{x:.2f}"); t["평균 주식비중"] = t["평균 주식비중"].map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
        print("\n[성과]"); print(t.to_string())
        ts = pd.DataFrame(tstats).T
        for c in ("승률", "평균 거래수익", "최악 거래", "최고 거래", "손절선보다 5%p 이상 더 잃은 비율"): ts[c] = ts[c].map(lambda x: f"{x:+.0%}" if "거래" in c else f"{x:.0%}")
        ts["평균 보유일"] = ts["평균 보유일"].map(lambda x: f"{x:.0f}"); ts["거래 수"] = ts["거래 수"].map(lambda x: f"{x:.0f}")
        print("\n[거래 통계]"); print(ts.to_string())
        yr = pd.DataFrame({k: v.resample("YE").last().pct_change().fillna(v.resample("YE").last().iloc[0] - 1) for k, v in curves.items()})
        yr.index = yr.index.year; print("\n[연도별 수익률]"); print(yr.map(lambda x: f"{x:+.0%}").to_string())
        best = tr_main.sort_values("수익률", ascending=False)
        print("\n[메뚜기 CPPI 상위 5 / 하위 5 거래]")
        print(pd.concat([best.head(5), best.tail(5)]).assign(수익률=lambda x: x["수익률"].map(lambda v: f"{v:+.0%}"),
              **{"청산시 고점대비": lambda x: x["청산시 고점대비"].map(lambda v: f"{v:+.0%}")}).to_string(index=False))
        for k, v in curves.items():
            ax.semilogy(v.index, v.values, lw=2 if k.startswith("메뚜기") else 1.1, label=f"{k} ({v.iloc[-1] - 1:+.0%})")
        ax.set_title(f"{name}"); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.suptitle(f"메뚜기떼 모멘텀 전략 ({START} = 1, 로그축)"); fig.tight_layout(); fig.savefig(ROOT / "locust.png", dpi=125)
    print("\n저장: locust.png, data/locust_trades_*.csv")
