"""논문 스타일 아키텍처 그림: GRU 변동성 엔진 (dl_vol.py 구조 그대로) → share/딥러닝_아키텍처.pdf / .png"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Circle

HERE = Path(__file__).parent; SHARE = HERE / "share"; SHARE.mkdir(exist_ok=True)
for f in ("malgun.ttf", "malgunbd.ttf"):
    p = Path("C:/Windows/Fonts") / f
    if p.exists(): fm.fontManager.addfont(str(p))
plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False; plt.rcParams["mathtext.fontset"] = "dejavusans"

INK, MUTE = "#1d1d1f", "#5f6368"
NN = dict(fc="#ece9fb", ec="#5b4fc4")      # 학습되는 층
FX = dict(fc="#f1f3f4", ec="#80868b")      # 고정 연산·데이터
IN = dict(fc="#e6f4ef", ec="#1f8a66")      # 입력

fig = plt.figure(figsize=(13, 7.2), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 130); ax.set_ylim(0, 72); ax.axis("off")

def box(x, y, w, h, title, sub=None, st=FX, dash=False, fs=12.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", lw=1.3, ls=(0, (4, 3)) if dash else "-", **st))
    cy = y + h / 2
    if sub:
        ax.text(x + w / 2, cy + 1.6, title, ha="center", va="center", fontsize=fs, weight="bold", color=INK)
        ax.text(x + w / 2, cy - 2.2, sub, ha="center", va="center", fontsize=10, color=MUTE)
    else:
        ax.text(x + w / 2, cy, title, ha="center", va="center", fontsize=fs, weight="bold", color=INK)

def arr(x1, y1, x2, y2, col=INK, ls="-", lw=1.3):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, ls=ls, mutation_scale=13, shrinkA=0, shrinkB=0))

def poly(pts, col=INK, ls="-", lw=1.3):
    xs, ys = zip(*pts); ax.plot(xs[:-1], ys[:-1], color=col, lw=lw, ls=ls); arr(xs[-2], ys[-2], xs[-1], ys[-1], col, ls, lw)

# (a) 입력 텐서 -------------------------------------------------------------
ax.text(4, 68, "(a) 입력", fontsize=12, weight="bold", color=INK)
for k in range(3): ax.add_patch(FancyBboxPatch((6 + k * 1.2, 44 - k * 1.2), 14, 16, boxstyle="round,pad=0,rounding_size=0.8", lw=1.1, **IN))
ax.text(14.4, 51.6, "X", ha="center", va="center", fontsize=18, weight="bold", color="#1f8a66", style="italic")
ax.text(13.2, 38.2, r"$X \in \mathbb{R}^{20\times 5}$", ha="center", fontsize=11.5, color=INK)
ax.text(13.2, 35.2, "지난 20일 × 특징 5", ha="center", fontsize=10, color=MUTE)
ax.text(5, 31.0, r"① $r$   ② $\log r^2$   ③ $\ell$ (EWMA)", fontsize=9.6, color=MUTE)
ax.text(5, 28.2, r"④ QQQ $r$   ⑤ QQQ $\log r^2$", fontsize=9.6, color=MUTE)

# (b) 시간축으로 펼친 GRU --------------------------------------------------
ax.text(30, 68, "(b) GRU 인코더 · 1층 · 은닉 16 · 모든 시점 가중치 공유", fontsize=12, weight="bold", color=INK)
cells = [(36, "t-19"), (52, "t-18"), (78, "t")]
ax.text(29, 52.2, r"$h_0=0$", fontsize=10.5, color=MUTE, ha="center", va="center")
arr(31.5, 52.2, 35.6, 52.2)
for x, lab in cells:
    box(x, 47, 12, 10.5, "GRU", lab, NN)
    arr(x + 6, 40, x + 6, 46.6); ax.text(x + 6, 37.6, "$x_{" + lab + "}$", ha="center", fontsize=10.5, color=INK)
arr(48, 52.2, 51.6, 52.2); ax.plot([64, 67.5], [52.2, 52.2], color=INK, lw=1.3)
ax.text(70.5, 52.2, "···", ha="center", va="center", fontsize=16, color=INK); arr(73.5, 52.2, 77.6, 52.2)
ax.text(42, 62, r"$h_t = \mathrm{GRU}(x_t,\ h_{t-1}) \in \mathbb{R}^{16}$", fontsize=11, color=INK)
ax.annotate("", (36 + 6, 40), (21.2, 40), arrowprops=dict(arrowstyle="-", color="#1f8a66", lw=1.0, ls=(0, (2, 2))))
ax.annotate("", (84, 40), (58, 40), arrowprops=dict(arrowstyle="-", color="#1f8a66", lw=1.0, ls=(0, (2, 2))))
ax.text(105, 54.6, r"$h_t \in \mathbb{R}^{16}$", fontsize=11, color=INK)
poly([(90, 52.2), (102, 52.2), (102, 30.5)])

# (c) 보정 헤드 + 잔차 출력 -------------------------------------------------
ax.text(30, 33.5, "(c) 보정 헤드와 잔차 출력", fontsize=12, weight="bold", color=INK)
y0, h = 14, 11
box(95, y0, 14, h, "concat", r"$[h_t;\ \ell_t] \in \mathbb{R}^{17}$")
box(74, y0, 15, h, "Linear", "17 → 16", NN)
box(60, y0, 10, h, "GELU", None, NN)
box(40, y0, 15, h, "Linear", r"16 → 1  ($\delta$)", NN)
arr(102, 30.5, 102, 25.4)
arr(95, y0 + h / 2, 89.4, y0 + h / 2); arr(74, y0 + h / 2, 70.4, y0 + h / 2); arr(60, y0 + h / 2, 55.4, y0 + h / 2)
ax.add_patch(Circle((32, y0 + h / 2), 2.2, fc="white", ec=INK, lw=1.3)); ax.text(32, y0 + h / 2, "+", ha="center", va="center", fontsize=15, color=INK)
arr(40, y0 + h / 2, 34.3, y0 + h / 2)
box(6, y0, 20, h, r"$\log\,\hat{\sigma}^2_{t+1}$", r"clamp $[-10.5,\ 0]$", FX)
arr(29.8, y0 + h / 2, 26.4, y0 + h / 2)
# ℓ 스킵 연결
box(112, 1.5, 16, 8.5, r"$\ell_t$  EWMA", "λ = 0.94", IN, fs=11)
poly([(120, 10), (120, 19.5), (109.4, 19.5)], col="#1f8a66")
poly([(112, 5.7), (32, 5.7), (32, y0 + h / 2 - 2.4)], col="#1f8a66", ls=(0, (5, 3)))
ax.text(72, 3.4, r"잔차(스킵) 연결: 출력 = $\ell_t + \delta$", ha="center", fontsize=10, color="#1f8a66")

# (d) 학습 / 사용 -------------------------------------------------------------
box(112, 44, 16, 10.5, "QLIKE 손실", r"$\log\hat{\sigma}^2 + r^2/\hat{\sigma}^2$", FX, dash=True, fs=11.5)
ax.text(120, 41.4, r"정답: $r^2_{t+1}$", ha="center", fontsize=10, color=MUTE)
box(112, 58, 16, 10.5, "하네스", r"델타 = $\sigma^*/\hat{\sigma}$ …", FX, fs=11.5)
ax.text(120, 69.6, "(d) 학습 · 사용", ha="center", fontsize=12, weight="bold", color=INK)

fig.text(0.04, 0.012, "", fontsize=1)
cap = ("그림. GRU 변동성 엔진. 177종목이 한 모델을 공유(패널 학습). 파라미터 1,409개 (GRU 1,104 + 보정 헤드 305). "
       "\n학습: QLIKE · AdamW(lr 0.002, wd 1e-4) · 배치 4,096 · 에폭 4×150,000. 해마다 전년 말까지로만 재학습(2005~2026, 22개).")
fig.text(0.035, -0.035, cap, fontsize=10.5, color=INK)
for ext in ("pdf", "png"):
    fig.savefig(SHARE / f"딥러닝_아키텍처.{ext}", dpi=160, bbox_inches="tight", facecolor="white")
print("저장: share/딥러닝_아키텍처.pdf / .png")
