"""최종발표 HTML(show/index.html) 맨 뒤에 딥러닝 vs 규칙 12장(show_dl/index.html)을 부록으로 붙인다.
build_show.py가 끝에서 자동으로 부른다. 따로 돌리려면: python final/build_show_dl.py && python final/build_show.py
"""
import re, pathlib
FIN = pathlib.Path(__file__).resolve().parent
PRE = "DL · "


def merge(main: str, dl: str) -> str:
    # 1) 슬라이드: 아이디·섹션 이름이 본편과 겹치지 않게 dl- / "DL · " 를 붙인다
    a = dl.index('<section class="s"'); b = dl.rindex("</section>") + len("</section>")
    a = dl.rfind("\n", 0, a) + 1
    secs = dl[a:b]
    ids = sorted(set(re.findall(r'id="([\w-]+)"', secs)), key=len, reverse=True)
    for i in ids: secs = secs.replace(f'id="{i}"', f'id="dl-{i}"')
    secs = re.sub(r'data-sec="([^"]+)"', lambda m: f'data-sec="{PRE}{m.group(1)}"', secs)

    # 2) 움직임 코드: 본편 엔진을 그대로 쓰고, 데이터와 색만 따로 넘긴다
    j0 = dl.index("/* ---------- 정적 DOM ---------- */"); j1 = dl.index("/* ---------- 넘김·루프")
    js = dl[j0:j1].replace("const FX={};", "")
    for i in ids: js = re.sub(r"#" + re.escape(i) + r"(?![\w-])", "#dl-" + i, js)
    js = js.replace("FX['s-cover']", "FX['dl-s-cover']")
    js = re.sub(r"sid\('([^']+)'\)", lambda m: f"sid('{PRE}{m.group(1)}')", js)
    d0 = dl.index("const D=") + len("const D="); d1 = dl.index("\nconst $=", d0)
    data = dl[d0:d1].rstrip().rstrip(";")
    c0 = dl.index("const C={") + len("const C="); c1 = dl.index(";", c0)
    dlC = dl[c0:c1]
    block = f"/* ---------- 부록: 딥러닝 vs 규칙 (show_dl에서 합침) ---------- */\n(function(D,C){{\n{js}\n}})({data},Object.assign({{}},C,{dlC}));\n"

    # 3) 스타일: VS Code 창 등 부록 전용 CSS
    s0 = dl.index("<style>\n.vsc{"); s1 = dl.index("</style>", s0) + len("</style>")
    css = dl[s0:s1]

    out = main
    k = out.rindex("</section>") + len("</section>")
    out = out[:k] + "\n\n  <!-- ===== 부록: 딥러닝 vs 규칙 ===== -->\n" + secs + out[k:]
    out = out.replace("</head>", css + "\n</head>", 1)
    out = out.replace("/* ---------- 진행 ---------- */", block + "/* ---------- 진행 ---------- */", 1)
    out = out.replace("if(f==='f3')return v.toFixed(3);", "if(f==='f3')return v.toFixed(3);if(f==='f2')return v.toFixed(2);if(f==='f2x')return v.toFixed(2)+'배';", 1)
    return out


def run():
    main_p, dl_p = FIN / "show" / "index.html", FIN / "show_dl" / "index.html"
    if not dl_p.exists(): print("show_dl/index.html 없음: 부록 생략"); return
    html = merge(main_p.read_text(encoding="utf-8"), dl_p.read_text(encoding="utf-8"))
    main_p.write_text(html, encoding="utf-8")
    print("부록 합침:", html.count('<section class="s"'), "장 ·", len(html) // 1024, "KB")


if __name__ == "__main__":
    run()
