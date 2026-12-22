"""논문 스타일 상세 아키텍처 (dl_vol.py 그대로): (a) 데이터→샘플 (b) 모델·텐서 차원 (c) GRU 셀 수식·파라미터 (d) 학습 목표·최적화 (e) 워크포워드·봉인
→ share/딥러닝_아키텍처_상세.pdf / .png"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle

HERE = Path(__file__).parent; SHARE = HERE / "share"; SHARE.mkdir(exist_ok=True)
for f in ("malgun.ttf", "malgunbd.ttf"):
    p = Path("C:/Windows/Fonts") / f
    if p.exists(): fm.fontManager.addfont(str(p))
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "mathtext.fontset": "dejavusans"})

INK, MUTE, GRN = "#1d1d1f", "#5f6368", "#1f8a66"
NN = dict(fc="#ece9fb", ec="#5b4fc4"); FX = dict(fc="#f1f3f4", ec="#80868b"); IN = dict(fc="#e6f4ef", ec=GRN)
TR, VA, PR, SEAL = "#9fb7e8", "#f2c46d", "#5b4fc4", "#d93025"

fig = plt.figure(figsize=(17, 11), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 160); ax.set_ylim(0, 104); ax.axis("off")

def panel(x, y, w, h, label):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", lw=0.9, fc="none", ec="#c4c7cc"))
    ax.text(x + 1.5, y + h - 2.4, label, fontsize=12.5, weight="bold", color=INK, va="center")

def box(x, y, w, h, title, subs=(), st=FX, fs=11.5, sfs=9.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", lw=1.2, **st))
    gap = 2.5; top = y + h / 2 + gap * len(subs) / 2
    ax.text(x + w / 2, top, title, ha="center", va="center", fontsize=fs, weight="bold", color=INK)
    for i, s in enumerate(subs): ax.text(x + w / 2, top - gap * (i + 1), s, ha="center", va="center", fontsize=sfs, color=MUTE)

def arr(x1, y1, x2, y2, col=INK, ls="-"):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2, ls=ls, mutation_scale=12, shrinkA=0, shrinkB=0))

def path(pts, col=INK, ls="-"):
    xs, ys = zip(*pts); ax.plot(xs[:-1], ys[:-1], color=col, lw=1.2, ls=ls); arr(xs[-2], ys[-2], xs[-1], ys[-1], col, ls)

def shape(x, y, s): ax.text(x, y, s, ha="center", va="bottom", fontsize=9.2, color=MUTE)

# ── (a) 데이터 → 학습 샘플 ───────────────────────────────────────────
panel(1, 56, 46, 46, "(a) 데이터 → 학습 샘플")
A = [(89.5, "가격 패널", (r"$P\in\mathbb{R}^{T\times S}$,  T = 6,782일,  S = 177",), IN),
     (79.0, "특징 텐서 (5개, 정규화·클리핑)", (r"$F\in\mathbb{R}^{T\times S\times 5}$  + QQQ 2개는 전 종목 공통",), IN),
     (68.5, "창 샘플링", (r"$(t,s)$ 무작위 150,000개 / 에폭,  $t\leq$ 학습 끝",), FX),
     (58.0, "미니배치", (r"$X\in\mathbb{R}^{B\times20\times5}$,  $\ell_T,\ r^2_{T+1}\in\mathbb{R}^{B}$,  B = 4,096",), FX)]
for y, t, s, st in A: box(4, y, 40, 8, t, s, st)
for y in (89.5, 79.0, 68.5): arr(24, y, 24, y - 2.4)

# ── (b) 모델 ────────────────────────────────────────────────────
panel(50, 56, 109, 46, "(b) 모델: GRU 인코더 + 잔차 보정 헤드   (파라미터 1,409 · 177종목 공유)")
box(53, 80, 14, 12, "입력 X", (r"$B\times20\times5$",), IN)
box(73, 80, 28, 12, "GRU · 1층 · H = 16", ("20시점 순환, 가중치 공유", "파라미터 1,104"), NN)
box(108, 80, 16, 12, r"$h_T$", ("마지막 시점", r"$B\times16$"), FX)
box(131, 80, 24, 12, "concat", (r"$[h_T;\ \ell_T]$", r"$B\times17$"), FX)
box(131, 93.5, 24, 5, r"$\ell_T$ : EWMA(0.94) 로그분산", (), IN, fs=9.6)
arr(67, 86, 72.6, 86); arr(101, 86, 107.6, 86); shape(104.3, 86.6, r"$B\!\times\!20\!\times\!16$")
arr(124, 86, 130.6, 86); arr(143, 93.5, 143, 92.4)
box(131, 61, 24, 12, r"Linear $17\to16$", ("파라미터 288",), NN)
box(112, 61, 13, 12, "GELU", (r"$B\times16$",), NN)
box(88, 61, 19, 12, r"Linear $16\to1$", ("파라미터 17",), NN)
ax.add_patch(Circle((81, 67), 2.2, fc="white", ec=INK, lw=1.2)); ax.text(81, 67, "+", ha="center", va="center", fontsize=14, color=INK)
box(53, 61, 22, 12, r"$\log\hat{\sigma}^2_{T+1}$", (r"clamp $[-10.5,\ 0]$", r"$B\times1$"), FX, fs=12)
arr(143, 80, 143, 73.4); arr(131, 67, 125.4, 67); arr(112, 67, 107.4, 67); arr(88, 67, 83.4, 67); arr(78.8, 67, 75.4, 67)
ax.text(85.6, 68.2, r"$\delta$", ha="center", va="bottom", fontsize=11, color=INK)
path([(155, 96), (157.5, 96), (157.5, 58.5), (81, 58.5), (81, 64.6)], col=GRN, ls=(0, (5, 3)))
ax.text(119, 57.2, r"잔차(스킵) 연결:  $\log\hat{\sigma}^2=\ell_T+\delta$", ha="center", va="center", fontsize=9.6, color=GRN)

# ── (c) GRU 셀 ─────────────────────────────────────────────────
panel(1, 2, 61, 51, "(c) GRU 셀 (PyTorch 정의)  ·  t = T-19 … T")
eqs = [(r"$r_t=\sigma(W_{ir}x_t+b_{ir}+W_{hr}h_{t-1}+b_{hr})$", "리셋 게이트"),
       (r"$z_t=\sigma(W_{iz}x_t+b_{iz}+W_{hz}h_{t-1}+b_{hz})$", "업데이트 게이트"),
       (r"$n_t=\tanh(W_{in}x_t+b_{in}+r_t\odot(W_{hn}h_{t-1}+b_{hn}))$", "후보 상태"),
       (r"$h_t=(1-z_t)\odot n_t+z_t\odot h_{t-1}$", "새 은닉 상태")]
for i, (e, lab) in enumerate(eqs):
    y = 44 - i * 5.6
    ax.text(4, y, e, fontsize=12, color=INK, va="center"); ax.text(59, y, lab, fontsize=9.6, color=MUTE, va="center", ha="right")
ax.text(4, 21.5, r"$\sigma$ : 시그모이드,   $\odot$ : 원소별 곱,   $h_0=0$,   $x_t\in\mathbb{R}^5,\ h_t\in\mathbb{R}^{16}$", fontsize=9.8, color=MUTE, va="center")
ax.plot([4, 59], [18.3, 18.3], color="#dadce0", lw=0.8)
rows = [("GRU 입력 가중치", r"$W_{i\ast}\in\mathbb{R}^{48\times5}$", "240"),
        ("GRU 순환 가중치", r"$W_{h\ast}\in\mathbb{R}^{48\times16}$", "768"),
        ("GRU 편향", r"$b_{i\ast},\ b_{h\ast}\in\mathbb{R}^{48}$", "96"),
        ("보정 헤드", r"$17\!\times\!16{+}16\ +\ 16\!\times\!1{+}1$", "305"),
        ("합계", "", "1,409")]
for i, (k, m, v) in enumerate(rows):
    y = 15.4 - i * 2.9; b = "bold" if k == "합계" else "normal"
    ax.text(4, y, k, fontsize=9.8, color=INK, va="center", weight=b); ax.text(22, y, m, fontsize=10, color=INK, va="center")
    ax.text(59, y, v, fontsize=10, color=INK, va="center", ha="right", weight=b)

# ── (d) 학습 목표·최적화 ─────────────────────────────────────────
panel(64, 2, 46, 51, "(d) 학습 목표 · 최적화")
ax.text(87, 42.5, r"$\mathcal{L}_{\mathrm{QLIKE}}=\frac{1}{B}\sum_{i}\left[\log\hat{\sigma}_i^2+\frac{r^2_{i,T+1}}{\hat{\sigma}_i^2}\right]$", fontsize=14, color=INK, ha="center", va="center")
ax.text(87, 35.6, r"정답 $r^2$ 하한 $10^{-6}$ (학습만) · 잡음에 강건한 변동성 손실", fontsize=9.4, color=MUTE, ha="center", va="center")
kv = [("최적화", "AdamW"), ("학습률", "0.002"), ("weight decay", r"$10^{-4}$"), ("배치", "4,096"), ("에폭", "4 × 무작위 150,000"),
      ("기울기 자르기", "1.0 (L2 노름)"), ("시드", "예측 연도 y"), ("학습 표본 (~2018)", "437,822"), ("학습 시간", "CPU 약 9초 / 모델")]
for i, (k, v) in enumerate(kv):
    y = 31 - i * 3.15
    ax.text(67, y, k, fontsize=10, color=MUTE, va="center"); ax.text(107, y, v, fontsize=10, color=INK, va="center", ha="right")

# ── (e) 워크포워드·봉인 ─────────────────────────────────────────
panel(112, 2, 47, 51, "(e) 워크포워드 재학습 · 설정 봉인")
X = lambda yr: 121 + (yr - 2001) / (2027 - 2001) * 36
def bar(y, a, b, c, h=2.0): ax.add_patch(Rectangle((X(a), y - h / 2), X(b) - X(a), h, fc=c, ec="none"))
ax.text(114, 44, "튜닝", fontsize=9.6, color=INK, va="center")
bar(44, 2001, 2015, TR); bar(44, 2015, 2019, VA)
ax.text(X(2008), 46.3, "학습", fontsize=8.6, color=MUTE, ha="center"); ax.text(X(2017), 46.3, "검증", fontsize=8.6, color=MUTE, ha="center")
for y, yr in ((37, 2005), (33.5, 2006), (25, 2019), (21.5, 2020), (16, 2026)):
    ax.text(114, y, f"{yr}", fontsize=9.6, color=INK, va="center"); bar(y, 2001, yr, TR); bar(y, yr, yr + 1, PR)
ax.text(X(2004), 29.4, r"$\vdots$", fontsize=13, color=MUTE, ha="center", va="center"); ax.text(X(2023), 19.0, r"$\vdots$", fontsize=13, color=MUTE, ha="center", va="center")
ax.plot([X(2019), X(2019)], [12.5, 48.5], color=SEAL, lw=1.2, ls=(0, (4, 3)))
ax.text(X(2019) + 0.6, 48.8, "봉인 (SHA-256)", fontsize=9, color=SEAL, va="bottom")
for yr in (2001, 2005, 2010, 2015, 2019, 2026): ax.text(X(yr) + 0.7, 10.8, f"{yr}", fontsize=8.4, color=MUTE, ha="center")
ax.plot([X(2001), X(2027)], [12.6, 12.6], color="#bdc1c6", lw=0.8)
for i, (c, t) in enumerate(((TR, "학습 구간"), (PR, "예측 연도"), (VA, "검증(튜닝)"))):
    ax.add_patch(Rectangle((115 + i * 14.5, 5.2), 2.4, 1.8, fc=c, ec="none")); ax.text(118.2 + i * 14.5, 6.1, t, fontsize=9, color=MUTE, va="center")
ax.text(114, 9.0 - 0.1, "", fontsize=1)

cap = ("그림. GRU 변동성 엔진의 상세 구조 (final/dl_vol.py). (a) 177종목 일간 종가에서 특징 5개를 만들어 20일 창으로 샘플링한다. (b) GRU가 20일을 읽어 마지막 은닉 상태를 내고, "
       "EWMA 기준값과 이어 붙인 뒤\n보정 헤드가 $\\delta$를 낸다. 출력은 기준값 + $\\delta$ (잔차 구조)이며 연율 변동성 " r"$\hat{\sigma}=\sqrt{252\cdot\exp(\cdot)}$" "로 바꿔 GARCH 자리에 넣는다. "
       "(c) GRU 셀 수식과 층별 파라미터 수. (d) QLIKE 손실과 학습 설정. (e) 매년 전년 말까지로만 재학습(2005~2026, 22개),\n설정(기억 20일·은닉 16)은 2018년까지만 보고 고른 뒤 봉인.")
fig.text(0.012, -0.045, cap, fontsize=10.4, color=INK, linespacing=1.5)
for ext in ("pdf", "png"):
    fig.savefig(SHARE / f"딥러닝_아키텍처_상세.{ext}", dpi=150, bbox_inches="tight", facecolor="white")
print("저장: share/딥러닝_아키텍처_상세.pdf / .png")
