"""최종 제출 폴더를 만든다: 제출/8조_최종제출/ (발표자료 · 코드 · 딥러닝 자료 · 안내문)"""
import json, pathlib, shutil
ROOT = pathlib.Path(__file__).resolve().parent.parent; F = ROOT / "final"; S = F / "share"
OUT = ROOT / "제출" / "8조_최종제출"
if OUT.exists(): shutil.rmtree(OUT)
P, C, D = OUT / "1_발표자료", OUT / "2_코드_VSCode", OUT / "3_딥러닝_자료"
for d in (P, C / "data", C / "final" / "data", C / "final" / "out", C / ".vscode", D): d.mkdir(parents=True)
cp = shutil.copy2
cp(F / "friend_ppt" / "src.html", P / "8조_최종발표.html"); cp(S / "4b확장_소개.pptx", P / "8조_최종발표.pptx")
cp(S / "8조_부록_딥러닝vs규칙.html", P / "8조_부록_딥러닝vs규칙.html")
for f in ROOT.glob("*.py"): cp(f, C)
for f in ("README.md", "requirements.txt"): cp(ROOT / f, C)
for n in ("IRX", "QQQ", "universe_us", "garch_panel_us", "dl_panel_us", "pocket_result", "pocket_nav"): cp(ROOT / "data" / f"{n}.csv", C / "data")
for n in ("common universe search mc walkforward inverse unseal fetch_long garch_long demo data_proof dl_vol dl_compare dl_overfit dl_scoreboard "
          "dl_demo dl_race_pdf dl_arch_fig dl_arch_detail_fig dl_system_fig").split(): cp(F / f"{n}.py", C / "final")
cp(F / "DL_RESULTS.md", C / "final")
for f in (F / "data").iterdir(): cp(f, C / "final" / "data")
for f in (F / "out").iterdir():
    if f.suffix in (".json", ".csv", ".sha256") and f.name not in ("cap_pool.json", "inverse_midterm_v1.json"): cp(f, C / "final" / "out")
cp(ROOT / ".vscode" / "launch.json", C / ".vscode")
for n in ("딥러닝_아키텍처_상세", "딥러닝_아키텍처", "시스템_아키텍처", "딥러닝_비교차트"):
    for e in ("pdf", "png"): cp(S / f"{n}.{e}", D)
cp(S / "딥러닝_비교곡선_주간.csv", D)
t = (S / "딥러닝부록_친구전달.md").read_text(encoding="utf-8")
(D / "딥러닝_설정과_결과.md").write_text(t[t.index("# 세부 정보"):].replace("# 세부 정보 (파라미터 · 설정 · 전체 수치)", "# 딥러닝 대조군: 파라미터 · 설정 · 전체 수치", 1), encoding="utf-8")
cp(F / "submit_readme.md", OUT / "README_먼저읽기.md")
fs = [f for f in OUT.rglob("*") if f.is_file()]; print(len(fs), "개", round(sum(f.stat().st_size for f in fs) / 1e6, 1), "MB")
import zipfile
Z = OUT.parent / "8조_변동성통제형노출조절알고리즘_안정민(202110944)_최태림(202111048)_최종제출.zip"
with zipfile.ZipFile(Z, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for f in sorted(fs): z.write(f, f.relative_to(OUT.parent))
print(Z.name, round(Z.stat().st_size / 1e6, 1), "MB")
