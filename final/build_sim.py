"""발표 HTML에서 시뮬레이션 화면만 떼어 단독 HTML을 만든다 → 제출/8조_시뮬레이션.html
시뮬레이션의 화면·계산·데이터는 원본 그대로 두고, 발표·소개·검증·딥러닝·WTS 화면만 뺀다."""
import pathlib, re
F = pathlib.Path(__file__).resolve().parent
s = (F / "friend_ppt" / "src.html").read_text(encoding="utf-8")
def once(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, b)
def cut(a, b, new=""):                                                        # a 부터 b 직전까지 뺀다
    global s
    i = s.index(a); j = s.index(b, i); s = s[:i] + new + s[j:]
cut('<nav class="tabs"', '<!-- ===================== 소개', '<nav class="tabs"><div class="in"><span class="brand">변동성 통제 전략 · 8조 뫼비우스</span></div></nav>\n\n')
i = s.index('<div class="view" id="v-intro">'); j = s.index('<div class="view" id="v-sim" hidden>'); s = s[:i] + s[j:]
s = s.replace('<div class="view" id="v-sim" hidden>', '<div class="view" id="v-sim">')
cut('<button class="btn" type="button" id="backDeck">', '<footer>')
i = s.index('<script>/* 발표 모드'); j = s.rindex('<script>'); s = s[:i] + '<script>const DECK={init(){},open(){},close(){},goto(){}};</script>\n' + s[j:]
# 빠진 화면의 요소를 찾으면 화면에 붙지 않은 빈 요소를 준다
once("const $=id=>document.getElementById(id), css=", "const GONE={},$=id=>document.getElementById(id)||(GONE[id]=GONE[id]||document.createElement('canvas')), css=")
once("const views=['intro','verify','dl','deck','sim','wts']; let cur='intro';", "const views=['sim']; let cur='sim';")
once("if(!views.includes(v))v='intro';", "if(!views.includes(v))v='sim';")
once("show(views.includes(h0)?h0:'deck');", "show('sim');")
s = re.sub(r"<title>.*?</title>", "<title>시뮬레이션 · 변동성 통제 전략 · 8조 뫼비우스</title>", s, count=1, flags=re.S)
s = re.sub(r'(<meta name="description" content=")[^"]*', r"\1미국 급등주 약 180종목 변동성 통제 전략의 날짜별 매매 시뮬레이션 (2001~2026, 과거 데이터)", s, count=1)
s = s.replace("<!-- ===================== 소개 ===================== -->\n", "", 1)
s = s.replace("</style>\n<div class=\"wrap\">", "#rpWts,.wl{display:none!important}\n</style>\n<div class=\"wrap\">", 1)
out = F.parent / "제출" / "8조_시뮬레이션.html"; out.write_text(s, encoding="utf-8", newline="\n"); print(out.name, round(out.stat().st_size / 1e6, 1), "MB")
