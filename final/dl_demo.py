"""발표 시연: 딥러닝(GRU) vs GARCH 맞대결을 터미널에서 실제로 돌린다. 단계마다 엔터.
  python final/dl_demo.py           (단계마다 엔터)
  python final/dl_demo.py --auto    (멈추지 않고 끝까지)
1) 봉인 확인   2) 그 자리에서 학습(2018년까지 데이터)   3) 처음 보는 2019년 맞대결
4) 2005~2026 해마다 재학습한 전체 결과(미리 돌린 dl_compare.json)   5) 판정(숫자로 자동 결정)
"""
import sys, json, time, hashlib, pathlib, os
import numpy as np, pandas as pd, torch, torch.nn as nn
HERE = pathlib.Path(__file__).resolve().parent; OUT = HERE / "out"
sys.path.insert(0, str(HERE)); os.system("")
AUTO = "--auto" in sys.argv
R_, B_, Y_, G_, C_, M_, D_, W_, X_, BOLD = ("\033[91m", "\033[94m", "\033[93m", "\033[92m", "\033[96m", "\033[95m", "\033[90m", "\033[97m", "\033[0m", "\033[1m")
def head(n, t): print(f"\n{Y_}{BOLD}━━━ {n} ━━━ {t} {'━' * max(4, 56 - len(t) * 2)}{X_}")
def wait():
    if not AUTO: input(f"{D_}  ⏎ 엔터: 다음 단계{X_}")
pc = lambda v, d=1: f"{'−' if v < 0 else ''}{abs(v) * 100:.{d}f}%"

print(f"""{C_}{BOLD}
   ∞  규칙 vs 학습 · GARCH(1,1) 대 딥러닝(GRU) · 8조 뫼비우스
{X_}{D_}   같은 자리(변동성 예측), 같은 일정(해마다 과거로만 재학습), 같은 하네스. 지금 이 컴퓨터에서 돌립니다.{X_}""")
t_all = time.time()
import dl_vol as M
print(f"  {D_}데이터와 입력 특징 만드는 중…{X_}")
px, sig, b, rf, R, F, valid, le = M.build(); dates = px.index
G = M.garch_lv(sig); G = np.where(np.isfinite(G), G, np.nan)
print(f"  {G_}✓{X_} {px.shape[1]}종목 · {dates[0].date()} ~ {dates[-1].date()} · 입력 텐서 {F.shape} (종목 × 날짜 × 특징 5개)")
wait()

# 1 봉인 ──────────────────────────────────────────────────────
head("1", "봉인 확인 · 설정은 2018년까지만 보고 골랐다")
body = (OUT / "dl_seal.json").read_text(encoding="utf-8"); h = hashlib.sha256(body.encode("utf-8")).hexdigest()
ok = h == (OUT / "dl_seal.sha256").read_text().strip(); seal = json.loads(body); cfg = seal["cfg"]
print(f"  SHA-256 {W_}{h}{X_}  {G_ + '✓ 일치' if ok else R_ + '✗ 불일치'}{X_}")
print(f"  {D_}규칙{X_} {seal['rule']}")
print(f"  {D_}후보 4개 (검증 2015~2018, 낮을수록 좋음){X_}")
for r in seal["grid"]:
    mark = "◀ 봉인" if all(r[k] == cfg[k] for k in ("L", "h")) else ""
    print(f"    GRU 기억 {r['L']:2d}일 · 은닉 {r['h']:2d}   QLIKE {r['qlike']:.4f}  GARCH {r['garch']:.4f}  개선 {r['garch'] - r['qlike']:+.4f}  {Y_}{mark}{X_}")
wait()

# 2 학습 ──────────────────────────────────────────────────────
head("2", "지금 학습 · 2001~2018 데이터만")
t_end = int(np.searchsorted(dates, pd.Timestamp("2019-01-01")))
torch.manual_seed(2019); rng = np.random.default_rng(2019)
t, s = M.windows(valid, cfg["L"], 0, t_end); t, s = t[t + 1 < t_end], s[t + 1 < t_end]
net = M.Net(F.shape[2], cfg["h"], cfg["layers"]); opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=1e-4)
npar = sum(p.numel() for p in net.parameters())
print(f"  모델: GRU(입력 5 → 은닉 {cfg['h']}) → 보정층 · 파라미터 {npar:,}개 · 학습 표본 {len(t):,}개 중 매 에폭 {cfg['n']:,}개")
B = 4096; n = min(cfg["n"], len(t)); steps = cfg["epochs"] * ((n + B - 1) // B); k = 0; t0 = time.time(); hist = []
for ep in range(cfg["epochs"]):
    pick = rng.choice(len(t), n, replace=False)
    for i in range(0, n, B):
        j = pick[i:i + B]; x, lel, y = M.batch(F, le, R, t[j], s[j], cfg["L"])
        loss = M.qlike(net(x, lel), y.clamp(min=M.R2_FLOOR)); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        k += 1; hist.append(loss.item())
        if k % 4 == 0 or k == steps:
            bar = "█" * int(30 * k / steps) + "░" * (30 - int(30 * k / steps))
            print(f"\r  에폭 {ep + 1}/{cfg['epochs']}  {C_}{bar}{X_}  손실(QLIKE) {np.mean(hist[-8:]):.4f}  {time.time() - t0:4.0f}초", end="", flush=True)
print(f"\n  {G_}✓{X_} 학습 끝 · 처음 손실 {np.mean(hist[:8]):.4f} → 마지막 {np.mean(hist[-8:]):.4f}")
wait()

# 3 2019 맞대결 ────────────────────────────────────────────────
head("3", "처음 보는 2019년 · 같은 날, 같은 종목으로 맞대결")
a = t_end; z = int(np.searchsorted(dates, pd.Timestamp("2020-01-01")))
lv = M.predict(net, F, le, R, valid, cfg["L"], a, z); rows = np.arange(a, z); r2 = R[rows + 1] ** 2
cn = lv[rows] + r2 / np.exp(lv[rows]); cg = G[rows] + r2 / np.exp(G[rows]); m = ~np.isnan(cn) & ~np.isnan(cg)
qn, qg = float(cn[m].mean()), float(cg[m].mean()); win = float(np.mean(cn[m] < cg[m]))
dd = np.nanmean(np.where(m, cn - cg, np.nan), axis=1); dwin = float(np.nanmean(dd < 0))
print(f"  비교 칸 {int(m.sum()):,}개 (종목 × 날짜)")
print(f"  {B_}GARCH  {X_} QLIKE {qg:.4f}")
print(f"  {M_}딥러닝 {X_} QLIKE {qn:.4f}   {D_}(낮을수록 정확){X_}")
print(f"  딥러닝이 더 정확했던 칸 {BOLD}{win:.1%}{X_} · 날짜 기준 {BOLD}{dwin:.1%}{X_}")
print(f"  {Y_}→ 2019년 예측 정확도: {'딥러닝' if qn < qg else 'GARCH'} 승{X_}")
wait()

# 4 전체 결과 ──────────────────────────────────────────────────
head("4", "2005~2026 · 해마다 과거로만 재학습한 전체 결과")
CMP = json.loads((OUT / "dl_compare.json").read_text(encoding="utf-8"))
print(f"  {D_}연도   GARCH      딥러닝     승자{X_}")
nw = 0
for r in CMP["years"]:
    w = r["nn"] < r["garch"]; nw += w
    print(f"  {r['year']}  {r['garch']:.4f}   {r['nn']:.4f}   {(M_ + '딥러닝') if w else (B_ + 'GARCH')}{X_}{'  ← 처음 보는 구간' if r['year'] == 2019 else ''}")
print(f"  딥러닝이 이긴 해 {BOLD}{nw} / {len(CMP['years'])}{X_}")
for nm, p in CMP["periods"].items():
    print(f"  {nm}: QLIKE GARCH {p['garch']:.4f} · 딥러닝 {p['nn']:.4f} · DM 검정 t = {p['dm_t']:+.2f}, p = {p['dm_p']:.3g}")
print(f"\n  {D_}전략 성과 · 같은 하네스(중간발표 규칙), 엔진만 교체{X_}")
for nm, row in CMP["strategy"].items():
    print(f"  [{nm}]")
    for sn, s in row.items():
        col = {"GARCH 엔진": B_, "딥러닝 엔진": M_, "엔진 없이": D_, "QQQ": D_}[sn]
        print(f"    {col}{sn:7s}{X_} 연 {pc(s['CAGR']):>7}  낙폭 {pc(s['MDD'], 0):>5}  샤프 {s['Sharpe']:.2f}  칼마 {s['calmar']:.2f}")
wait()

# 5 판정 ──────────────────────────────────────────────────────
head("5", "판정")
p19 = CMP["periods"]["2019~2026 (표본 외)"]; st = CMP["strategy"]["2019-01 ~ 2026-10"]
acc = "딥러닝" if p19["nn"] < p19["garch"] else "GARCH"; sig_ = p19["dm_p"] < 0.05
cal = "딥러닝" if st["딥러닝 엔진"]["calmar"] > st["GARCH 엔진"]["calmar"] else "GARCH"
print(f"  예측 정확도(2019~2026): {BOLD}{acc}{X_} 우세 · {'통계적으로 유의 (p < 0.05)' if sig_ else '통계적으로 뚜렷한 차이는 아님'}")
print(f"  전략 칼마(2019~2026): GARCH {st['GARCH 엔진']['calmar']:.2f} vs 딥러닝 {st['딥러닝 엔진']['calmar']:.2f} → {BOLD}{cal}{X_}")
print(f"\n{C_}{BOLD}  ∞ 시연 끝 · 총 {time.time() - t_all:.0f}초{X_}\n")
