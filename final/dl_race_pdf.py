"""친구 발표 비교용: 같은 하네스에서 엔진/상한만 바꾼 2019-01~2026-10 누적 곡선 → PDF·PNG 차트 + 주간 CSV.
입력: out/dl_compare.json (GARCH·딥러닝·QQQ), out/cap_pool.json (델타 상한 2 + 현금 풀, 우리 하네스 재현)
"""
import json, csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import matplotlib.dates as mdates
import pandas as pd

HERE = Path(__file__).parent; OUT = HERE / "out"; SHARE = HERE / "share"
for f in ("malgun.ttf", "malgunbd.ttf", "consola.ttf", "consolab.ttf"):
    p = Path("C:/Windows/Fonts") / f
    if p.exists(): fm.fontManager.addfont(str(p))
KR, MONO = "Malgun Gothic", "Consolas"

S = json.loads((OUT / "dl_compare.json").read_text(encoding="utf-8"))["strategy"]["2019-01 ~ 2026-10"]
cp = [r for r in json.loads((OUT / "cap_pool.json").read_text(encoding="utf-8")) if r["period"].startswith("2019") and r["cap"] == 2.0 and r["pool"]][0]

lines = [  # 이름, 데이터, 색, 굵기, 점선
    ("델타 상한 2 + 현금 풀", cp, "#ff4d5e", 2.0, False),
    ("딥러닝 엔진 (GRU)", S["딥러닝 엔진"], "#b48cff", 2.0, False),
    ("중간발표 · GARCH", S["GARCH 엔진"], "#f2f2f2", 1.8, False),
    ("QQQ", S["QQQ"], "#8a93a3", 1.2, True),
]
def ser(d): return pd.Series({pd.Timestamp(a): v for a, v in d["curve"]})

BG, PANEL, GRID, INK, MUTE = "#0b0e14", "#121722", "#1e2532", "#e8ecf2", "#7d8797"
fig = plt.figure(figsize=(16, 9), facecolor=BG)
fig.text(0.06, 0.915, "■ 결과 · 2019-01 ~ 2026-10 · 같은 하네스에서 엔진·상한만 교체", color="#f5b400", fontsize=14, family=KR, weight="bold")
fig.text(0.06, 0.845, "딥러닝은 더 벌었지만 더 빠졌다", color=INK, fontsize=34, family=KR, weight="bold")

ax = fig.add_axes([0.06, 0.1, 0.6, 0.68], facecolor=PANEL)
last = []
for nm, d, col, lw, dash in lines:
    s = ser(d)
    dy = 0
    for v in last:
        if abs(__import__("math").log10(s.iloc[-1] / v)) < 0.06: dy = -16
    last.append(s.iloc[-1])
    ax.plot(s.index, s.values, color=col, lw=lw, ls=(0, (3, 3)) if dash else "-", zorder=3)
    ax.annotate(f"×{s.iloc[-1]:.0f}" if s.iloc[-1] >= 10 else f"×{s.iloc[-1]:.1f}", (s.index[-1], s.iloc[-1]), xytext=(8, dy), textcoords="offset points",
                va="center", color=BG, fontsize=11, family=MONO, weight="bold", bbox=dict(boxstyle="round,pad=0.25", fc=col, ec="none"))
ax.set_yscale("log"); ax.set_yticks([1, 3, 10, 30, 100]); ax.set_yticklabels(["×1", "×3", "×10", "×30", "×100"])
ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_xlim(pd.Timestamp("2019-01-01"), pd.Timestamp("2027-04-01"))
ax.tick_params(colors=MUTE, labelsize=11); [t.set_family(MONO) for t in ax.get_xticklabels() + ax.get_yticklabels()]
ax.grid(color=GRID, lw=0.6); [sp.set_visible(False) for sp in ax.spines.values()]
ax.text(0.02, 0.95, "누적 배수 · 로그축 · 주간", transform=ax.transAxes, color=MUTE, fontsize=11, family=KR, va="top")

rows = sorted([(nm, d, col) for nm, d, col, *_ in lines], key=lambda r: -ser(r[1]).iloc[-1])
for i, (nm, d, col) in enumerate(rows):
    y = 0.70 - i * 0.165
    a = fig.add_axes([0.69, y, 0.27, 0.14], facecolor=PANEL); a.set_xticks([]); a.set_yticks([])
    [sp.set_visible(False) for sp in a.spines.values()]; a.axvline(0, color=col, lw=6)
    cal = d.get("calmar", d["CAGR"] / abs(d["MDD"]))
    a.text(0.07, 0.5, str(i + 1), color=MUTE, fontsize=20, family=MONO, weight="bold", va="center")
    a.text(0.17, 0.66, nm, color=INK, fontsize=14, family=KR, weight="bold", va="center")
    a.text(0.17, 0.28, f"연 {d['CAGR']*100:.0f}%  ·  낙폭 {d['MDD']*100:.0f}%  ·  칼마 {cal:.2f}", color=MUTE, fontsize=11.5, family=KR, va="center")
    m = ser(d).iloc[-1]
    a.text(0.96, 0.5, f"×{m:.0f}" if m >= 10 else f"×{m:.1f}", color=col, fontsize=22, family=MONO, weight="bold", va="center", ha="right")
fig.text(0.69, 0.06, "모두 같은 하네스(슬롯 4 · σ* 60% · 손절 40%)에서 계산.\n중간발표 GARCH = 델타 상한 1. 델타 상한 2 + 현금 풀은\n우리 하네스 재현값이라 원본 수치와 다를 수 있음.",
         color=MUTE, fontsize=10, family=KR, va="bottom")

SHARE.mkdir(exist_ok=True)
fig.savefig(SHARE / "딥러닝_비교차트.pdf", facecolor=BG); fig.savefig(SHARE / "딥러닝_비교차트.png", facecolor=BG, dpi=120)

df = pd.DataFrame({nm: ser(d) for nm, d, *_ in lines}); df.index.name = "주(일요일 기준)"
df.to_csv(SHARE / "딥러닝_비교곡선_주간.csv", encoding="utf-8-sig", float_format="%.4f")
print("저장:", *[SHARE / f for f in ("딥러닝_비교차트.pdf", "딥러닝_비교차트.png", "딥러닝_비교곡선_주간.csv")], sep="\n  ")
for nm, d, *_ in lines: print(f"{nm:28s} ×{ser(d).iloc[-1]:7.1f}  연 {d['CAGR']*100:5.1f}%  낙폭 {d['MDD']*100:5.1f}%  칼마 {d.get('calmar', d['CAGR']/abs(d['MDD'])):.2f}")
