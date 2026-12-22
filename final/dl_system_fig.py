"""전체 시스템 아키텍처: 변동성 예측기 자리만 GARCH ↔ GRU로 교체, 나머지(델타·하네스·백테스트)는 그대로 → share/시스템_아키텍처.pdf / .png"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).parent; SHARE = HERE / "share"; SHARE.mkdir(exist_ok=True)
for f in ("malgun.ttf", "malgunbd.ttf"):
    p = Path("C:/Windows/Fonts") / f
    if p.exists(): fm.fontManager.addfont(str(p))
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "mathtext.fontset": "dejavusans"})

INK, MUTE = "#1d1d1f", "#5f6368"
NN = dict(fc="#ece9fb", ec="#5b4fc4"); GA = dict(fc="#fdf1dc", ec="#b06d0f"); FX = dict(fc="#f1f3f4", ec="#80868b"); IN = dict(fc="#e6f4ef", ec="#1f8a66")

fig = plt.figure(figsize=(14.6, 6.4), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 146); ax.set_ylim(0, 62); ax.axis("off")

def box(x, y, w, h, title, subs=(), st=FX, fs=12.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", lw=1.3, **st))
    n = len(subs); top = y + h / 2 + 1.6 * n
    ax.text(x + w / 2, top, title, ha="center", va="center", fontsize=fs, weight="bold", color=INK)
    for i, s in enumerate(subs): ax.text(x + w / 2, top - 3.3 * (i + 1), s, ha="center", va="center", fontsize=10, color=MUTE)

def frame(x, y, w, h, title, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", lw=1.3, ls=(0, (5, 3)), fc="none", ec=col))
    ax.text(x + 1.8, y + h - 2.6, title, fontsize=12, weight="bold", color=col, va="center")

def arr(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3, mutation_scale=13, shrinkA=0, shrinkB=0))
def line(pts): xs, ys = zip(*pts); ax.plot(xs, ys, color=INK, lw=1.3)

# 데이터
box(2, 23, 20, 15, "데이터", ("일간 종가", "177종목 + QQQ", "2001~2026"), IN)

# 교체한 부분
frame(27, 5, 46, 52, "① 교체한 부분: 변동성 예측기", "#5b4fc4")
box(31, 32, 38, 17, "GARCH(1,1)  · 기존", (r"$\sigma^2_{t+1}=\omega+\alpha r_t^2+\beta\sigma_t^2$", "종목마다 숫자 3개 × 177", "해마다 다시 추정"), GA)
ax.text(50, 28.6, "또는", ha="center", va="center", fontsize=11, color=MUTE, style="italic")
box(31, 8, 38, 17, "GRU  · 딥러닝", ("지난 20일 × 특징 5 (+QQQ)", "177종목 공유 · 파라미터 1,409개", "해마다 다시 학습"), NN)
line([(22, 30.5), (25.5, 30.5), (25.5, 40.5)]); arr(25.5, 40.5, 30.6, 40.5)
line([(25.5, 30.5), (25.5, 16.5)]); arr(25.5, 16.5, 30.6, 16.5)

# 출력 버스
line([(69, 40.5), (76, 40.5)]); line([(69, 16.5), (76, 16.5), (76, 46)]); arr(76, 46, 86.6, 46)
ax.text(77.6, 50, r"$\hat{\sigma}_{t+1}$", fontsize=14, color=INK, ha="left", va="center")
ax.text(77.4, 41.5, "내일 변동성", fontsize=9.5, color=MUTE, ha="left", va="center")

# 그대로 둔 부분
frame(87, 5, 56, 52, "② 그대로 둔 부분: 중간발표 규칙", "#5f6368")
box(91, 40, 48, 11, "델타(비중)", (r"$w=\min(\sigma^*/\hat{\sigma}\cdot\ldots,\ $ 상한$)$,  $\sigma^*=60\%$",), FX)
box(91, 25, 48, 11, "하네스", ("종목 선택 · 슬롯 4 · 손절 40% · 교체 규칙",), FX)
box(91, 10, 48, 11, "백테스트", ("연수익 · 최대 낙폭 · 칼마(수익 ÷ 낙폭)",), FX)
arr(115, 40, 115, 36.4); arr(115, 25, 115, 21.4)

cap = (r"그림. 전체 시스템. 데이터·델타 공식·하네스·백테스트는 중간발표 그대로 두고, 내일 변동성 $\hat{\sigma}$를 계산하는 예측기만 GARCH ↔ GRU로 교체해 비교했다.\n"
       r"결과(2019-01~2026-10): GARCH 연 82% · 낙폭 -55% · 칼마 1.50  |  GRU 연 85% · 낙폭 -64% · 칼마 1.33 → 더 잘 맞힌 GRU보다 GARCH가 칼마에서 앞섬.")
cap = cap.replace("\\n", "\n")
fig.text(0.02, -0.05, cap, fontsize=10.5, color=INK)
for ext in ("pdf", "png"):
    fig.savefig(SHARE / f"시스템_아키텍처.{ext}", dpi=160, bbox_inches="tight", facecolor="white")
print("저장: share/시스템_아키텍처.pdf / .png")
