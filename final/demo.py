"""발표 시연용: 실제 코드를 터미널에서 단계별로 돌려 보여 준다. 엔터를 누를 때마다 다음 단계.
  python final/demo.py          (단계마다 엔터)
  python final/demo.py --auto   (멈추지 않고 끝까지)
  python final/demo.py --seed=123   (평행우주 번호를 바꿔서)
1) 봉인 확인: seal.json의 SHA-256을 다시 계산해 봉인 기록과 맞춰 본다
2) 봉인 해제: 봉인 규칙을 처음 보는 2019~2026에 지금 이 자리에서 실행한다
3) 평행우주: 새 우주 하나를 즉석에서 만들고(상장폐지 연 6%) 엔진 있음/없음을 비교한다
4) 역설계: 견딜 낙폭을 입력받아 설정을 찾아 준다
"""
import sys, json, time, hashlib, pathlib, subprocess, os
if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")   # 한글 윈도 기본 인코딩(cp949)에서도 기호가 깨지거나 멈추지 않게
import numpy as np, pandas as pd
HERE = pathlib.Path(__file__).resolve().parent; OUT = HERE / "out"
sys.path.insert(0, str(HERE))
os.system("")  # 윈도 터미널 색 켜기
AUTO = "--auto" in sys.argv
R, B, Y, G, C_, M, D, W, X = ("\033[91m", "\033[94m", "\033[93m", "\033[92m", "\033[96m", "\033[95m", "\033[90m", "\033[97m", "\033[0m")
BOLD = "\033[1m"
pc = lambda v, d=1: f"{'−' if v < 0 else ''}{abs(v) * 100:.{d}f}%"

def head(n, t):
    print(f"\n{Y}{BOLD}━━━ {n} ━━━ {t} {'━' * max(4, 60 - len(t) * 2)}{X}")
def wait():
    if not AUTO: input(f"{D}  ⏎ 엔터: 다음 단계{X}")
def typeout(s, dt=0.012):
    for ch in s: print(ch, end="", flush=True); time.sleep(0 if AUTO else dt)
    print()
def spark(curves, width=70, height=14):
    """여러 자산 곡선을 로그축 아스키 차트로."""
    lo = min(np.log(c.min()) for _, c, _ in curves); hi = max(np.log(c.max()) for _, c, _ in curves)
    grid = [[" "] * width for _ in range(height)]; col = [[""] * width for _ in range(height)]
    for name, c, color in reversed(curves):
        xs = np.linspace(0, len(c) - 1, width).astype(int)
        for x, i in enumerate(xs):
            y = int((np.log(c.iloc[i]) - lo) / (hi - lo + 1e-12) * (height - 1)); y = height - 1 - y
            grid[y][x] = "●"; col[y][x] = color
    for r in range(height):
        v = np.exp(hi - (hi - lo) * r / (height - 1))
        print(f"{D}{('×' + format(v, '.1f')):>7} │{X}" + "".join(f"{col[r][x]}{grid[r][x]}{X}" if grid[r][x] != " " else " " for x in range(width)))
    print(f"{D}        └{'─' * width}{X}")
    print("         " + "   ".join(f"{color}● {name}{X}" for name, _, color in curves))

# ─────────────────────────────────────────────────────────────
print(f"""{C_}{BOLD}
   ∞  봉인된 알고리즘 · 라이브 시연 · 8조 뫼비우스
{X}{D}   같은 코드, 같은 데이터. 지금 이 컴퓨터에서 실제로 돌립니다.{X}""")
t_all = time.time()
typeout(f"{D}  데이터 불러오는 중…{X}", 0)
import common as C
px, sig, bench, rf = C.load(); P = C.panels(px, sig)
print(f"  {G}✓{X} 종목 {px.shape[1]}개 · {px.index[0].date()} ~ {px.index[-1].date()} · 거래일 {len(px):,}일")
wait()

# 1 봉인 확인 ─────────────────────────────────────────────────
head("1", "봉인 확인")
body = (OUT / "seal.json").read_text(encoding="utf-8")
h = hashlib.sha256(body.encode("utf-8")).hexdigest(); sealed = (OUT / "seal.sha256").read_text().strip()
seal = json.loads(body)
typeout(f"  지금 다시 계산한 SHA-256  {W}{h}{X}")
typeout(f"  봉인할 때 기록한 SHA-256  {W}{sealed}{X}")
print(f"  {G}{BOLD}✓ 일치 — 규칙은 봉인된 뒤 한 글자도 바뀌지 않았다{X}" if h == sealed else f"  {R}✗ 불일치{X}")
try:
    log = subprocess.run(["git", "log", "-1", "--format=%h  %ci  %s", "--", "final/out/seal.json"], cwd=HERE.parent, capture_output=True, text=True, encoding="utf-8").stdout.strip()
    if log: print(f"  {D}git 커밋{X}  {log}")
except Exception: pass
print(f"  {D}봉인 시각{X}  {seal['created']}  {D}· 시도한 규칙{X} {len(pd.read_csv(OUT / 'seal_trials.csv')):,}개")
sp = {**C.BASE, **seal["params"]}
print(f"\n  {Y}봉인된 손잡이{X}  " + "  ".join(f"{k}={v}" for k, v in seal["params"].items()))
wait()

# 2 봉인 해제 ─────────────────────────────────────────────────
head("2", "봉인 해제 · 처음 보는 2019-01 ~ 2026-10")
a, z = C.TEST; curves = []; rows = []
for nm, p, color in (("봉인 규칙", sp, Y), ("중간발표 규칙", C.BASE, B)):
    t0 = time.time(); print(f"  {color}▶ {nm}{X} 실행 중…", end="", flush=True)
    nav = C.run(p, px, P, rf, a, z)[0].loc[a:z]; s = C.stats(nav, rf)
    print(f"\r  {color}▶ {nm:8s}{X} CAGR {BOLD}{pc(s['CAGR']):>7}{X}  낙폭 {pc(s['MDD'], 0):>5}  샤프 {s['Sharpe']:.2f}  {D}({time.time() - t0:.1f}초){X}")
    curves.append((nm, nav / nav.iloc[0], color))
for nm, sr, color in (("QQQ", bench["QQQ"].loc[a:z], D), ("균등", (1 + P["R"].loc[a:z].mean(axis=1).fillna(0)).cumprod(), W)):
    s = C.stats(sr, rf); print(f"  {color}■ {nm:8s}{X} CAGR {BOLD}{pc(s['CAGR']):>7}{X}  낙폭 {pc(s['MDD'], 0):>5}  샤프 {s['Sharpe']:.2f}")
    curves.append((nm, sr / sr.iloc[0], color))
print(); spark(curves)
print(f"\n  {Y}→ 결과를 보지 않고 고른 규칙의 진짜 실력은 연 40% 안팎. 85%는 그 구간에 맞춘 효과가 컸다.{X}")
wait()

# 3 평행우주 ──────────────────────────────────────────────────
head("3", "평행우주 · 지금 새 우주 하나 만들기 (상장폐지 연 6%)")
import universe as UV
seed = next((int(a.split('=')[1]) for a in sys.argv if a.startswith('--seed=')), 10739)   # 기본: 낙폭 차이가 3,000개 중앙값과 같은 우주
t0 = time.time(); print(f"  우주 #{seed} 생성 중… (실제 날짜 묶음을 섞고 상장폐지를 넣는다)", flush=True)
w = UV.World(); upx, usig, ub, urf, info = w.make(seed, 0.06); UP = C.panels(upx, usig)
print(f"  {G}✓{X} {info['start']} ~ {info['end']} 가상의 7.8년 · 이 우주에서 상장폐지 {R}{info['n_dead']}종목{X}  {D}({time.time() - t0:.1f}초){X}")
uc = []
for nm, p, color in (("엔진 있음", C.BASE, B), ("엔진 없이", {**C.BASE, "sigma_star": 99.0}, M)):
    nav = C.run(p, upx, UP, urf, info["start"], info["end"])[0]; s = C.stats(nav, urf)
    bar = "█" * int(abs(s["MDD"]) * 40)
    print(f"  {color}{nm:6s}{X} CAGR {pc(s['CAGR']):>7}   낙폭 {pc(s['MDD'], 0):>5} {color}{bar}{X}")
    uc.append((nm, nav / nav.iloc[0], color))
spark(uc, height=10)
print(f"\n  {B}→ 같은 하네스, 다른 것은 엔진뿐. 3,000개 우주에서 이 낙폭 차이가 중앙 약 19%p로 유지됐다.{X}")
wait()

# 4 역설계 ────────────────────────────────────────────────────
head("4", "역설계 · 견딜 수 있는 낙폭을 말하면 설정이 나온다")
INV = json.loads((OUT / "inverse_midterm.json").read_text(encoding="utf-8"))
def pick(Dd, conf=0.9):
    rows = [(c, float(np.mean(np.array(c["mdd"]) < Dd)), float(np.median(c["cagr"]))) for c in INV["configs"]]
    ok = [r for r in rows if r[1] <= 1 - conf]
    return max(ok, key=lambda r: r[2]) if ok else None
while True:
    try: s = "50" if AUTO else input(f"  {M}견딜 최대 낙폭(%)을 입력하세요 (예: 35, 50, 70 · 빈칸=끝){X} > ").strip()
    except EOFError: break
    if not s: break
    try: Dd = -abs(float(s)) / 100
    except ValueError: continue
    b = pick(Dd)
    if not b: print(f"  {R}격자 216개 안에서 −{abs(Dd)*100:.0f}%를 90% 확률로 지키는 설정은 없다{X}")
    else:
        c, viol, med = b; f = c["fan"]
        cfg = ("엔진 끔" if c["sigma_star"] > 10 else f"σ* {c['sigma_star']*100:.0f}%") + f" · 슬롯 {c['N']} · 손절 {c['stop']*100:.0f}%" + (f" · 투자 {c.get('mix',1)*100:.0f}% (나머지 국채)" if c.get("mix", 1) < 1 else "")
        print(f"  {Y}{BOLD}추천 → {cfg}{X}")
        print(f"     평행우주 {INV['U']}개 중 낙폭이 −{abs(Dd)*100:.0f}%를 넘은 우주 {pc(viol,0)} · 중앙 연 {BOLD}{pc(med)}{X}")
        print(f"     1,000만 원 → {INV['months']/12:.1f}년 뒤  하위 5% {f[0][-1]*1000:,.0f}만  ·  중앙 {G}{f[2][-1]*1000:,.0f}만{X}  ·  상위 5% {f[4][-1]*1000:,.0f}만")
    if AUTO: break
print(f"\n{C_}{BOLD}  ∞ 시연 끝 · 총 {time.time() - t_all:.0f}초{X}\n")
