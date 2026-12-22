"""최종 결과판: 규칙(GARCH) vs 딥러닝(GRU). 학습 없이 몇 초 만에 실제 결과값을 보여 준다.
  python final/dl_scoreboard.py
숫자는 모두 out/dl_compare.json(= dl_compare.py 실행 결과)에서 읽고, 승자·결론 문장도 숫자로 자동 결정한다.
실행하면 final/DL_RESULTS.md도 같은 숫자로 다시 쓴다(VS Code에서 Ctrl+Shift+V로 미리보기).
"""
import json, pathlib, unicodedata, os, re, sys
ANSI = re.compile(r"\x1b\[[0-9;]*m")
HERE = pathlib.Path(__file__).resolve().parent; OUT = HERE / "out"
os.system("")
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
R_, B_, Y_, G_, C_, M_, D_, W_, X_, BOLD = ("\033[91m", "\033[94m", "\033[93m", "\033[92m", "\033[96m", "\033[95m", "\033[90m", "\033[97m", "\033[0m", "\033[1m")
pc = lambda v, d=1: f"{'−' if v < 0 else ''}{abs(v) * 100:.{d}f}%"
def dw(s): return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in s)
def pad(s, w, right=False): return (" " * max(0, w - dw(s)) + s) if right else (s + " " * max(0, w - dw(s)))


def results(CMP=None):
    CMP = CMP or json.loads((OUT / "dl_compare.json").read_text(encoding="utf-8"))
    Y = CMP["years"]; nw = sum(r["nn"] < r["garch"] for r in Y); ng = len(Y) - nw
    pa, p19 = CMP["periods"]["2005~2026 전체"], CMP["periods"]["2019~2026 (표본 외)"]
    st, sa = CMP["strategy"]["2019-01 ~ 2026-10"], CMP["strategy"]["2005 ~ 2026-12"]
    g, n = st["GARCH 엔진"], st["딥러닝 엔진"]
    win = lambda gv, nv, low=False: "GARCH" if ((gv < nv) if low else (gv > nv)) else "딥러닝"
    sigtxt = lambda p: "유의" if p < 0.05 else "뚜렷하지 않음"
    rows = [
        ("1", "예측 정확도 · QLIKE (낮을수록 정확)", None),
        ("", "이긴 해 (2005~2026)", (f"{ng}년", f"{nw}년", "GARCH" if ng > nw else "딥러닝", "")),
        ("", "22년 전체 평균", (f"{pa['garch']:.4f}", f"{pa['nn']:.4f}", win(pa["garch"], pa["nn"], True), f"p={pa['dm_p']:.3f} {sigtxt(pa['dm_p'])}")),
        ("", "처음 보는 2019~2026", (f"{p19['garch']:.4f}", f"{p19['nn']:.4f}", win(p19["garch"], p19["nn"], True), f"p={p19['dm_p']:.2f} {sigtxt(p19['dm_p'])}")),
        ("2", "전략 성과 · 2019-01~2026-10, 같은 하네스", None),
        ("", "연수익 CAGR", (pc(g["CAGR"]), pc(n["CAGR"]), win(g["CAGR"], n["CAGR"]), "")),
        ("", "최대 낙폭 MDD", (pc(g["MDD"], 0), pc(n["MDD"], 0), win(g["MDD"], n["MDD"]), "")),
        ("", "샤프", (f"{g['Sharpe']:.2f}", f"{n['Sharpe']:.2f}", win(g["Sharpe"], n["Sharpe"]), "")),
        ("", "칼마 = 수익 ÷ 낙폭", (f"{g['calmar']:.2f}", f"{n['calmar']:.2f}", win(g["calmar"], n["calmar"]), "★ 우리 목표 지표")),
        ("", "칼마 · 22년 전체", (f"{sa['GARCH 엔진']['calmar']:.2f}", f"{sa['딥러닝 엔진']['calmar']:.2f}", win(sa["GARCH 엔진"]["calmar"], sa["딥러닝 엔진"]["calmar"]), "")),
    ]
    acc_w = win(pa["garch"], pa["nn"], True); cal_w = win(g["calmar"], n["calmar"])
    if acc_w == "딥러닝" and cal_w == "GARCH": concl = ("딥러닝은 더 잘 맞혔다.", "이긴 건 규칙이었다.")
    elif acc_w == cal_w == "GARCH": concl = ("규칙이 맞히기도, 버티기도 더 잘했다.", "")
    elif acc_w == cal_w == "딥러닝": concl = ("딥러닝이 맞히기도, 버티기도 더 잘했다.", "")
    else: concl = ("규칙이 더 잘 맞혔지만,", "전략은 딥러닝이 이겼다.")
    return dict(rows=rows, concl=concl, acc_w=acc_w, cal_w=cal_w, g=g, n=n, nw=nw, ny=len(Y), seal=CMP["seal"])


def scoreboard(CMP=None):
    r = results(CMP); W = 92; col = lambda w: (B_ if w == "GARCH" else M_)
    def line(s=""):
        fill = " " * max(0, W - dw(re.sub(ANSI, "", s)))
        print(f"  {Y_}┃{X_} {s}{fill} {Y_}┃{X_}")
    print(f"\n  {Y_}┏{'━' * (W + 2)}┓{X_}")
    line(f"{BOLD}{W_}최종 결과판{X_}  {B_}규칙 GARCH(1,1){X_} 대 {M_}딥러닝 GRU{X_}  {D_}· 실제 실행 결과 · out/dl_compare.json{X_}")
    print(f"  {Y_}┣{'━' * (W + 2)}┫{X_}")
    line(f"{D_}{pad('', 4)}{pad('', 36)}{pad('GARCH', 10, True)}{pad('딥러닝', 10, True)}   {pad('승자', 8)}{X_}")
    for no, lab, v in r["rows"]:
        if v is None:
            line(); line(f"{Y_}{BOLD}라운드 {no}{X_}  {W_}{BOLD}{lab}{X_}"); continue
        gv, nv, w, note = v; star = "★" in note
        line(f"{pad('', 4)}{pad(lab, 36)}{B_}{pad(gv, 10, True)}{X_}{M_}{pad(nv, 10, True)}{X_}   {col(w)}{BOLD}{pad(w, 8)}{X_}{(Y_ + BOLD) if star else D_}{note}{X_}")
    line()
    print(f"  {Y_}┣{'━' * (W + 2)}┫{X_}")
    c1, c2 = r["concl"]
    line(f"{BOLD}결론{X_}  {M_}{BOLD}{c1}{X_} {B_}{BOLD}{c2}{X_}")
    line(f"{D_}      예측 정확도 승자 {r['acc_w']} · 전략(칼마) 승자 {r['cal_w']} · 문장은 숫자로 자동 결정{X_}")
    print(f"  {Y_}┗{'━' * (W + 2)}┛{X_}\n")
    write_md(r)


def write_md(r):
    L = ["# 최종 결과판 · 규칙(GARCH) vs 딥러닝(GRU)", "",
         f"> **결론: {' '.join(x for x in r['concl'] if x)}**", ">",
         f"> 예측 정확도 승자 **{r['acc_w']}** · 전략(칼마) 승자 **{r['cal_w']}**", "",
         "모든 숫자는 `final/out/dl_compare.json`(실제 실행 결과)에서 자동으로 채웠다. 다시 만들기: `python final/dl_scoreboard.py`", ""]
    for no, lab, v in r["rows"]:
        if v is None:
            L += ["", f"## 라운드 {no} · {lab}", "", "| 항목 | GARCH (규칙) | 딥러닝 (GRU) | 승자 | 비고 |", "|---|---:|---:|:---:|---|"]; continue
        gv, nv, w, note = v; b = lambda x: f"**{x}**" if "★" in note else x
        L.append(f"| {b(lab)} | {b(gv)} | {b(nv)} | **{w}** | {note} |")
    s = r["seal"]
    L += ["", "## 공정성", "",
          "- 엔진 자리(변동성 예측 σ)만 바꾸고, 슬롯·손절·횡보 탈출 등 하네스는 그대로",
          "- GARCH와 딥러닝 모두 해마다 그 전해 말까지의 데이터로만 다시 학습 (2005~2026)",
          f"- 딥러닝 설정은 2015~2018 검증으로 고른 뒤 봉인: 기억 {s['cfg']['L']}일 · 은닉 {s['cfg']['h']} · SHA-256 `{s['hash'][:16]}…`",
          "- QLIKE: 변동성 예측의 표준 손실 (log σ² + r²/σ²). DM 검정: 두 예측의 일별 손실 차이가 0인지 (Newey–West)",
          "", "과거 시뮬레이션이며 투자 권유가 아니다.", ""]
    (HERE / "DL_RESULTS.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    scoreboard()
    print(f"  {D_}표로 보기: final/DL_RESULTS.md  (VS Code에서 열고 Ctrl+Shift+V){X_}\n")
