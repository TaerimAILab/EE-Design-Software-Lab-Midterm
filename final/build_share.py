"""공유용 단일 HTML: 결과 앱(site/index.html)에 data/*.json을 박아 넣어 파일 하나로 만든다 → final/share/"""
import json, re, pathlib, shutil
FIN = pathlib.Path(__file__).resolve().parent; S = FIN / "site"; SH = FIN / "share"; SH.mkdir(exist_ok=True)
html = (S / "index.html").read_text(encoding="utf-8")
data = {f"data/{n}.json": json.loads((S / "data" / f"{n}.json").read_text(encoding="utf-8")) for n in ("unseal", "walkforward", "mc", "inverse")}
blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
old = "async function get(name) { const r = await fetch(name); if (!r.ok) throw new Error(name); return r.json(); }"
assert old in html
html = html.replace(old, "const EMB = " + blob + ";\nasync function get(name) { if (EMB[name]) return EMB[name]; throw new Error(name); }")
html = re.sub(r'<meta name="claude:search"[^>]*>\n?', "", html)
html = re.sub(r'<script type="module">const h=self\.claude\?\.hot.*?</script>', "", html, flags=re.S)
(SH / "8조_결과앱_봉인된알고리즘.html").write_text(html, encoding="utf-8")
shutil.copy(FIN / "show" / "index.html", SH / "8조_최종발표_주식터미널.html")
for f in SH.iterdir(): print(f.name, f.stat().st_size // 1024, "KB")
