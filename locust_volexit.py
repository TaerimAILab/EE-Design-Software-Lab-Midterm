"""
4b + '모멘텀 소실' 탈출 규칙 비교 (미국, σ* 60%, 주가 −40% 손절, 상한 1).
탈출 규칙(사용자 설정값): 진입 후 최소 보유 MIN_HOLD일이 지나고,
  최근 N일 실현변동성 < k × 진입 시점 최근 20일 실현변동성  [그리고 (선택) 최근 N일 수익률 < 정체 기준]
  이면 팔고 다음 신호 1위로 교체.
추가 점검: 모멘텀 소실로 판 종목이 이후 63거래일 동안 실제로 어땠는지(횡보/하락/재상승) vs 그 슬롯이 대신 번 것.
사용: python locust_volexit.py [무작위 횟수] [N] [최소보유]
산출: data/locust_volexit.csv
"""
import sys, warnings
import numpy as np
import pandas as pd
import locust as LC
from locust_layers import px, rf, cfg, SIG_DIR, MULT_DIR

warnings.filterwarnings("ignore")
pd.set_option("display.width", 240)
NR = int(sys.argv[1]) if len(sys.argv) > 1 else 20
NWIN = int(sys.argv[2]) if len(sys.argv) > 2 else 20
MIN_HOLD = int(sys.argv[3]) if len(sys.argv) > 3 else 20
MODE = sys.argv[4] if len(sys.argv) > 4 else "stag"          # stag: 크기+정체 / dir: 크기+방향
R = px.pct_change()
RV = R.rolling(NWIN).std() * np.sqrt(252); REF = R.rolling(20).std() * np.sqrt(252); RETN = px / px.shift(NWIN) - 1
_up, _dn = (R.clip(lower=0) ** 2).rolling(NWIN).sum(), (R.clip(upper=0) ** 2).rolling(NWIN).sum(); UPSHARE = _up / (_up + _dn)
BASE = dict(mode="volstop", sig=SIG_DIR, mult=MULT_DIR, sigma_star=0.60, stop=0.40, cap=1.0)
cagr = lambda n: (n.iloc[-1] / n.iloc[0]) ** (252 / (len(n) - 1)) - 1
mdd = lambda n: (n / n.cummax() - 1).min()
CONF = {"4b 기준 (탈출 규칙 없음)": None}
for k in (0.5, 0.6, 0.7, 0.8):
    if MODE == "stag":
        CONF[f"변동성 < {k:.1f}×진입"] = dict(rv=RV, ref=REF, retN=RETN, k=k, stag=None, min_hold=MIN_HOLD)
        CONF[f"변동성 < {k:.1f}×진입 & {NWIN}일 수익 < 0"] = dict(rv=RV, ref=REF, retN=RETN, k=k, stag=0.0, min_hold=MIN_HOLD)
    else:
        for u in (0.5, 0.6):
            CONF[f"변동성 < {k:.1f}×진입 & 상승비중 < {u:.1f}"] = dict(rv=RV, ref=REF, retN=RETN, upshare=UPSHARE, k=k, stag=None, up_th=u, min_hold=MIN_HOLD)

if __name__ == "__main__":
    ew = (1 + R.mean(axis=1).loc[LC.START:LC.END].fillna(0)).cumprod(); ewc = cagr(ew)
    rows = {}
    for name, vx in CONF.items():
        nav, ex, tr, SV = LC.run(px, rf, cfg["cost"], vx=vx, return_slots=True, **BASE)
        p = LC.perf(nav, rf); c = tr[tr["사유"] != "보유 중"]
        mo = c[c["사유"].str.startswith("모멘텀")]
        # 모멘텀 소실로 판 종목의 이후 63일 vs 슬롯이 대신 번 것
        dates = SV.index; pos = {d: i for i, d in enumerate(dates)}; after, slot = [], []
        for t in mo.itertuples():
            i1 = pos.get(pd.Timestamp(t.청산))
            if i1 is None or i1 + 63 >= len(dates): continue
            after.append(px[t.종목].reindex(dates).ffill().iloc[i1 + 63] / px[t.종목].reindex(dates).ffill().iloc[i1] - 1)
            slot.append(SV[t.슬롯].iloc[i1 + 63] / SV[t.슬롯].iloc[i1] - 1)
        after, slot = np.array(after), np.array(slot)
        rc = np.array([(lambda n: (cagr(n), mdd(n)))(LC.run(px, rf, cfg["cost"], vx=vx, pick="random", topk=5, seed=sd, **BASE)[0]) for sd in range(NR)])
        rows[name] = {"CAGR": p["CAGR"], "최대낙폭": p["MDD"], "샤프": p["샤프"], "평균 비중": ex.mean(), "거래 수": len(c), "평균 보유일": c["보유일"].mean(),
                      "모멘텀 소실 탈출": len(mo),
                      "판 종목 이후 3개월 중앙": np.median(after) if len(after) else np.nan,
                      "판 뒤 +20% 이상 재상승 비율": (after > 0.20).mean() if len(after) else np.nan,
                      "판 뒤 ±10% 횡보 비율": (np.abs(after) <= 0.10).mean() if len(after) else np.nan,
                      "슬롯이 대신 번 것(중앙)": np.median(slot) if len(slot) else np.nan,
                      "무작위 중앙 CAGR": np.median(rc[:, 0]), "무작위 중앙 MDD": np.median(rc[:, 1]), "무작위 동일가중 이길 확률": (rc[:, 0] > ewc).mean()}
        print(f"  {name} 완료", flush=True)
    T = pd.DataFrame(rows).T; T.to_csv(LC.DATA / f"locust_volexit_{MODE}.csv")
    sh = T.copy()
    for c in ("CAGR", "무작위 중앙 CAGR"): sh[c] = sh[c].map(lambda x: f"{x:.1%}")
    for c in ("최대낙폭", "무작위 중앙 MDD", "판 종목 이후 3개월 중앙", "슬롯이 대신 번 것(중앙)"): sh[c] = sh[c].map(lambda x: "" if pd.isna(x) else f"{x:+.0%}")
    for c in ("판 뒤 +20% 이상 재상승 비율", "판 뒤 ±10% 횡보 비율", "무작위 동일가중 이길 확률"): sh[c] = sh[c].map(lambda x: "" if pd.isna(x) else f"{x:.0%}")
    for c in ("샤프", "평균 비중"): sh[c] = sh[c].map(lambda x: f"{x:.2f}")
    for c in ("거래 수", "모멘텀 소실 탈출"): sh[c] = sh[c].map(lambda x: f"{x:.0f}")
    sh["평균 보유일"] = sh["평균 보유일"].map(lambda x: f"{x:.0f}")
    print(f"\n■ 4b + 모멘텀 소실 탈출 (N={NWIN}일, 최소 보유 {MIN_HOLD}일, 무작위 {NR}회; 동일가중 {ewc:.1%})"); print(sh.to_string())
