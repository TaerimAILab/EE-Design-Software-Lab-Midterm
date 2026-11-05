"""
메뚜기 4개 층위 비교 (미국, σ* 60%, 주가 기준 −40% 손절, CPPI 제외):
  1  모멘텀 동일가중: 신호 상위 5종목 균등 보유, 매일 갱신, 손절 없음
  2  모멘텀 손절 메뚜기: 슬롯 4, 100% 보유, 주가 −40% → 교체
  3  GARCH 손절: 노출 = min(σ*/σ̂, 상한)
  4a GARCH + 기존 추세필터: × (0.5 + 0.75 × [가격>SMA50, EMA20>EMA50 평균])  (0.5~1.25배)
  4b GARCH + 방향성 추세필터: 노출 = min(σ*/σ̂⁻ × 추세배수, 상한)
       σ̂⁻ = σ̂ × √clip(2 × 최근20일 하락 제곱합 / 전체 제곱합, 0.25, 2)   (상승 변동성은 비중을 깎지 않음)
       추세배수 = 1.25 (가격>20일선 & 20일선이 5일 전보다 높음) / 0.75 (그 외)
  상한: 사용자 설정(기본 1, 1.5, 2배). 1배 초과분은 차입(무위험금리 + 연 2%). 기준: QQQ, 후보군 전체 동일가중.
사용: python locust_layers.py [무작위 횟수] [상한 목록, 예: 1,1.5,2]
운 분리: 2~4층은 신호 상위 5개 중 무작위 매수 N회.
주의: 후보군 생존·사후지식 편향. 연구/시뮬레이션이며 투자 권유가 아니다.
산출: locust_layers.png, data/locust_layers.csv
"""
import sys, warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import locust as LC

warnings.filterwarnings("ignore")
plt.rcParams["font.family"] = "AppleGothic"; plt.rcParams["axes.unicode_minus"] = False
pd.set_option("display.width", 240)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
CAPS = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "1").split(",")]   # 노출 상한: 사용자 설정
SIGMA, STOP = 0.60, 0.40
cfg = LC.MKT["미국"]; px = LC.panel("미국", cfg); rf = LC.rf_series("미국", px.index)
SIG = pd.read_csv(LC.DATA / "garch_panel_us.csv", index_col=0, parse_dates=True).reindex(px.index)
R = px.pct_change()
# 기존 추세필터 배수
sma50 = px.rolling(50).mean(); score = ((px > sma50).astype(float) + (px.ewm(span=20, adjust=False).mean() > px.ewm(span=50, adjust=False).mean()).astype(float)) / 2
MULT_OLD = (0.5 + 0.75 * score).where(sma50.notna())
# 방향성 변동성 + 20일선 추세
dn = (R.clip(upper=0) ** 2).rolling(20).sum(); up = (R.clip(lower=0) ** 2).rolling(20).sum()
share = (2 * dn / (dn + up)).clip(0.25, 2.0)
SIG_DIR = SIG * np.sqrt(share)
ma20 = px.rolling(20).mean(); MULT_DIR = pd.DataFrame(np.where((px > ma20) & (ma20 > ma20.shift(5)), 1.25, 0.75), index=px.index, columns=px.columns).where(ma20.notna())
cagr = lambda n: (n.iloc[-1] / n.iloc[0]) ** (252 / (len(n) - 1)) - 1
mdd = lambda n: (n / n.cummax() - 1).min()


def mom_ew(k=5):
    """신호 상위 k종목 균등 보유, 종가 신호 → 다음날 종가 체결(다다음날 수익부터 반영), 비용 반영."""
    r63 = px / px.shift(63) - 1; sc = r63.where((r63 >= 0.5) & (px > sma50))
    dates = px.loc[LC.START:LC.END].index; W = pd.DataFrame(0.0, index=dates, columns=px.columns)
    for d in dates:
        top = sc.loc[d].dropna().nlargest(k).index
        if len(top): W.loc[d, top] = 1.0 / k                                     # 종목 부족 시 남는 비중은 현금
    W = W.shift(2).fillna(0.0)
    turn = W.diff().abs().sum(axis=1).fillna(0)
    ret = (W * R.loc[dates].fillna(0)).sum(axis=1) + (1 - W.sum(axis=1)) * rf.loc[dates] - turn * cfg["cost"]
    return (1 + ret).cumprod(), W.sum(axis=1)


LAYERS = {"2 모멘텀 손절 메뚜기": dict(sig=SIG, sigma_star=99, mult=None),
          "3 GARCH 손절": dict(sig=SIG, sigma_star=SIGMA, mult=None),
          "4a GARCH + 기존 추세필터": dict(sig=SIG, sigma_star=SIGMA, mult=MULT_OLD),
          "4b GARCH + 방향성 추세필터": dict(sig=SIG_DIR, sigma_star=SIGMA, mult=MULT_DIR)}

if __name__ == "__main__":
    qqq = pd.read_csv(LC.DATA / "QQQ.csv", index_col="Date", parse_dates=True)["Close"].reindex(px.index).ffill().loc[LC.START:LC.END]
    ew = (1 + R.mean(axis=1).loc[LC.START:LC.END].fillna(0)).cumprod(); ewc = cagr(ew)
    rows, curves, rnd = {}, {}, []
    nav1, w1 = mom_ew(); p = LC.perf(nav1, rf)
    rows["1 모멘텀 동일가중 (상위5, 손절 없음)"] = {"상한": "1.00", "CAGR": p["CAGR"], "최대낙폭": p["MDD"], "샤프": p["샤프"], "평균 비중": w1.mean(),
                                          "2019~22": cagr(nav1.loc[:"2022-12-31"]), "2023~26": cagr(nav1.loc["2023-01-01":])}
    curves["1 모멘텀 동일가중"] = nav1 / nav1.iloc[0]
    for cap in CAPS:
        for nm, kw in LAYERS.items():
            if nm.startswith("2") and cap > 1: continue
            nav, ex, tr = LC.run(px, rf, cfg["cost"], mode="volstop", stop=STOP, cap=cap, **kw); p = LC.perf(nav, rf)
            stp = tr[tr["사유"].str.startswith("손절")]["청산시 고점대비"]
            cs = np.array([(lambda n: (cagr(n), mdd(n)))(LC.run(px, rf, cfg["cost"], mode="volstop", stop=STOP, cap=cap, pick="random", topk=5, seed=sd, **kw)[0]) for sd in range(N)])
            key = f"{nm}" + ("" if nm.startswith("2") else f" [상한 {cap:.2f}]")
            rows[key] = {"상한": f"{cap:.2f}", "CAGR": p["CAGR"], "최대낙폭": p["MDD"], "샤프": p["샤프"], "평균 비중": ex.mean(),
                         "손절 시 실제 손실": stp.median(), "2019~22": cagr(nav.loc[:"2022-12-31"]), "2023~26": cagr(nav.loc["2023-01-01":]),
                         "무작위 중앙 CAGR": np.median(cs[:, 0]), "무작위 중앙 MDD": np.median(cs[:, 1]), "무작위 동일가중 이길 확률": (cs[:, 0] > ewc).mean(),
                         "무작위 수익/낙폭": np.median(cs[:, 0] / -cs[:, 1])}
            rnd += [{"전략": key, "CAGR": c, "MDD": m} for c, m in cs]
            if cap == 1.00 or not nm.startswith("2"): curves[key] = nav / nav.iloc[0]
            print(f"  {key} 완료", flush=True)
    for bn, s_ in (("기준 QQQ", qqq), ("기준 후보군 전체 동일가중", ew)):
        p = LC.perf(s_, rf); rows[bn] = {"CAGR": p["CAGR"], "최대낙폭": p["MDD"], "샤프": p["샤프"],
                                         "2019~22": cagr(s_.loc[:"2022-12-31"]), "2023~26": cagr(s_.loc["2023-01-01":])}; curves[bn] = s_ / s_.iloc[0]
    T = pd.DataFrame(rows).T; T.to_csv(LC.DATA / "locust_layers.csv")
    sh = T.copy()
    for c in ("CAGR", "2019~22", "2023~26", "무작위 중앙 CAGR"): sh[c] = sh[c].map(lambda x: "" if pd.isna(x) else f"{x:.1%}")
    for c in ("최대낙폭", "손절 시 실제 손실", "무작위 중앙 MDD"): sh[c] = sh[c].map(lambda x: "" if pd.isna(x) else f"{x:.0%}")
    for c in ("샤프", "평균 비중", "무작위 수익/낙폭"): sh[c] = sh[c].map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
    sh["무작위 동일가중 이길 확률"] = sh["무작위 동일가중 이길 확률"].map(lambda x: "" if pd.isna(x) else f"{x:.0%}")
    print(f"\n■ 미국 메뚜기 층위 비교 (σ* {SIGMA:.0%}, 주가 −{STOP:.0%} 손절, 2019-01 ~ 2026-10, 무작위 매수 {N}회)"); print(sh.fillna("").to_string())
    fig, ax = plt.subplots(1, 2, figsize=(17, 5.5))
    for k, v in curves.items(): ax[0].semilogy(v.index, v.values, lw=1.8 if "4b" in k else 1.1, label=f"{k.replace('−','-')} ({v.iloc[-1] - 1:+.0%})")
    ax[0].set_title("누적 수익 (로그축)"); ax[0].legend(fontsize=7); ax[0].grid(alpha=.3)
    D = pd.DataFrame(rnd)
    for k in D["전략"].unique():
        x = D[D["전략"] == k]; ax[1].scatter(x["MDD"] * 100, x["CAGR"] * 100, s=12, alpha=.55, label=k.replace("−", "-"))
    ax[1].axhline(ewc * 100, color="k", ls="--", lw=1); ax[1].set_xlabel("최대낙폭 (%)"); ax[1].set_ylabel("CAGR (%)")
    ax[1].set_title(f"무작위 매수 {N}회: 수익 vs 낙폭 (점선 = 후보군 동일가중)"); ax[1].legend(fontsize=7); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig("locust_layers.png", dpi=120); print("\n저장: locust_layers.png, data/locust_layers.csv")
