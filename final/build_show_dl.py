"""딥러닝 vs GARCH 발표자료 빌드: show_dl/src.html + out/dl_compare.json + 실제 시연 출력(out/dl_demo_capture.ansi) → show_dl/index.html
시연 출력 다시 뜨기: python final/dl_demo.py --auto > final/out/dl_demo_capture.ansi
"""
import json, re, html, pathlib
FIN = pathlib.Path(__file__).resolve().parent; OUT = FIN / "out"; SH = FIN / "show_dl"
CMP = json.loads((OUT / "dl_compare.json").read_text(encoding="utf-8"))
raw = (OUT / "dl_demo_capture.ansi").read_text(encoding="utf-8")
lines = [l.split("\r")[-1] for l in raw.replace("\r\n", "\n").split("\n")]
# 덱 안 브라우저 글꼴은 한글 폭이 정확히 2칸이 아니라서 결과판 오른쪽 테두리를 뗀다(VS Code 터미널에선 반듯하다)
lines = [re.sub(r" *\x1b\[93m┃\x1b\[0m$", "", l).replace("┓", "━").replace("┫", "━").replace("┛", "━") for l in lines]
_ep = re.compile(r"에폭 \d+/\d+")
lines = [l for i, l in enumerate(lines) if not (_ep.search(l) and i + 1 < len(lines) and _ep.search(lines[i + 1]))]
CLS = {"91": "r", "94": "b", "93": "y", "92": "g", "96": "c", "95": "m", "90": "d", "97": "w", "1": "bo"}

def conv(line):
    out, cls = [], []
    for part in re.split(r"(\x1b\[[0-9;]*m)", line):
        m = re.fullmatch(r"\x1b\[([0-9;]*)m", part)
        if m:
            for c in m.group(1).split(";"):
                if c in ("0", ""): cls = []
                elif c in CLS: cls = [x for x in cls if not (CLS[c] != "bo" and x != "bo")] + [CLS[c]]
            continue
        if part: out.append(f'<span class="{" ".join(cls)}">{html.escape(part)}</span>' if cls else html.escape(part))
    s = "".join(out)
    s = re.sub(r"([█░]{30})", r'<span class="pbar">\1</span>', s)
    return f'<span class="ln">{s}</span>'

plain = [re.sub(r"\x1b\[[0-9;]*m", "", l) for l in lines]
def idx(pat): return next(i for i, l in enumerate(plain) if pat in l)
i3, iw = idx("━━━ 3 ━━━"), idx("━━━ 4 ━━━") - 1
prompt = '<span class="ln"><span class="d">PS midterm&gt;</span> python final/dl_demo.py --auto</span>'
seg = lambda a, b: "".join(conv(l) for l in lines[a:b] if l.strip() or True).strip("\n")
term = {"A": prompt + seg(0, i3).strip(), "B": seg(i3, iw + 1).strip(), "C": seg(iw + 1, len(lines)).strip()}
for k in term: term[k] = re.sub(r'(<span class="ln"></span>){2,}', '<span class="ln"></span>', term[k])

src = (FIN / "dl_demo.py").read_text(encoding="utf-8").split("\n")
a = next(i for i, l in enumerate(src) if "for ep in range(cfg[\"epochs\"])" in l)
code = "\n".join(f'<span class="n">{a + 1 + j}</span>{html.escape(l[:150])}' for j, l in enumerate(src[a:a + 5]))
nsamp = int(re.search(r"학습 표본 ([\d,]+)개", raw).group(1).replace(",", "")); npar = int(re.search(r"파라미터 ([\d,]+)개", raw).group(1).replace(",", ""))
glitch = int(re.search(r"데이터 오류 의심 칸 (\d+)개", raw).group(1))
import torch
ST, P19, PALL = CMP["strategy"]["2019-01 ~ 2026-10"], CMP["periods"]["2019~2026 (표본 외)"], CMP["periods"]["2005~2026 전체"]
nw = sum(r["nn"] < r["garch"] for r in CMP["years"])
ticker = [["예측 정확도 승", None, f"딥러닝 {nw}/{len(CMP['years'])}년"], ["칼마 GARCH 엔진", None, f"{ST['GARCH 엔진']['calmar']:.2f}"], ["칼마 딥러닝 엔진", None, f"{ST['딥러닝 엔진']['calmar']:.2f}"],
          ["GARCH 낙폭", ST["GARCH 엔진"]["MDD"]], ["딥러닝 낙폭", ST["딥러닝 엔진"]["MDD"]], ["GARCH 연수익", ST["GARCH 엔진"]["CAGR"]], ["딥러닝 연수익", ST["딥러닝 엔진"]["CAGR"]],
          ["DM 전체 p", None, f"{PALL['dm_p']:.4f}"], ["DM 2019~ p", None, f"{P19['dm_p']:.2f}"], ["GRU 파라미터", None, f"{npar:,}"], ["학습 표본", None, f"{nsamp:,}"]]
D = dict(grid=json.loads((OUT / "dl_seal.json").read_text(encoding="utf-8"))["grid"], cmp=CMP, term=term, code=code, npar=npar, nsamp=nsamp, glitch=glitch, torch=torch.__version__.split("+")[0], ticker=ticker)
blob = json.dumps(D, ensure_ascii=False, separators=(",", ":"), default=float).replace("</", "<\\/")
out = (SH / "src.html").read_text(encoding="utf-8").replace("/*DATA*/null", blob)
(SH / "index.html").write_text(out, encoding="utf-8"); print("show_dl/index.html", len(out) // 1024, "KB")
