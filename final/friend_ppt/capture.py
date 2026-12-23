"""친구 HTML 덱(#deck, 22장)을 헤드리스 Chrome으로 1920×1080 캡처 → shots/NN.png
각 장에서 애니메이션이 끝날 때까지 기다린 뒤 찍는다. 장 제목(data-sec)과 화면 글자도 함께 저장(meta.json)."""
import json, subprocess, time, base64, sys, urllib.request, shutil, tempfile
from pathlib import Path
import websocket

HERE = Path(__file__).resolve().parent; SHOTS = HERE / "shots"; SHOTS.mkdir(exist_ok=True)
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PORT = 9333; WAIT = float(sys.argv[1]) if len(sys.argv) > 1 else 9
prof = tempfile.mkdtemp(prefix="cdp_")
url = (HERE / "src.html").as_uri() + "#deck"
proc = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={PORT}", f"--user-data-dir={prof}", "--window-size=1920,1080",
                         "--hide-scrollbars", "--force-device-scale-factor=1", "--no-first-run", "--disable-extensions", "about:blank"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(50):
        try: tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json")); break
        except Exception: time.sleep(0.2)
    ws = websocket.create_connection([t for t in tabs if t["type"] == "page"][0]["webSocketDebuggerUrl"], timeout=120)
    n = 0
    def cmd(method, **params):
        global n; n += 1; ws.send(json.dumps({"id": n, "method": method, "params": params}))
        while True:
            m = json.loads(ws.recv())
            if m.get("id") == n: return m.get("result", {})
    def js(expr): return cmd("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True).get("result", {}).get("value")
    cmd("Emulation.setDeviceMetricsOverride", width=1920, height=1080, deviceScaleFactor=1, mobile=False)
    cmd("Page.enable"); cmd("Page.navigate", url=url); time.sleep(6)
    total = js("document.querySelectorAll('#deck .dk-s').length"); print("슬라이드", total)
    meta = []
    for i in range(total):
        time.sleep(WAIT)
        info = js("(()=>{const s=document.querySelector('#deck .dk-s.on');return {sec:s&&s.dataset.sec, idx:[...document.querySelectorAll('#deck .dk-s')].indexOf(s), text:s?s.innerText.slice(0,4000):''}})()")
        png = base64.b64decode(cmd("Page.captureScreenshot", format="png")["data"])
        (SHOTS / f"{i+1:02d}.png").write_bytes(png); meta.append(info)
        print(f"  {i+1:02d}  idx {info['idx']}  {info['sec']}", flush=True)
        for t in ("keyDown", "keyUp"):
            cmd("Input.dispatchKeyEvent", type=t, key="ArrowRight", code="ArrowRight", windowsVirtualKeyCode=39)
    (HERE / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
finally:
    proc.terminate(); time.sleep(1); shutil.rmtree(prof, ignore_errors=True)
