"""딥러닝 변동성 엔진: GRU가 지난 L일을 보고 내일 변동성을 예측한다. GARCH와 같은 자리, 같은 일정으로 맞대결.
- 한 모델을 177종목이 함께 쓴다(패널 학습). 입력: 그 종목 수익률, 로그 제곱수익, EWMA 로그분산, QQQ 수익률·로그 제곱수익.
- 손실: QLIKE = log σ̂² + r²/σ̂² (변동성 예측의 표준 손실, 시끄러운 r²에도 순위가 일관된다).
- GARCH와 똑같이: y년 예측은 y-1년 말까지의 데이터로만 학습(해마다 재학습, 확장 창). sig[t] = t 종가까지 보고 t+1일 예측.
사용:
  python final/dl_vol.py tune   # 2014년까지 학습 → 2015~2018 검증으로 설정을 고르고 봉인 (2019 이후 안 봄)
  python final/dl_vol.py walk   # 봉인 설정으로 2005~2026 해마다 재학습 → final/data/dl_long.csv
"""
import sys, json, time, hashlib, pathlib, itertools
import numpy as np, pandas as pd, torch, torch.nn as nn
HERE = pathlib.Path(__file__).resolve().parent; OUT = HERE / "out"; DATA = HERE / "data"
sys.path.insert(0, str(HERE))
import common as C
torch.set_num_threads(16)

def build():
    px, sig, b, rf = C.load()
    R = px.pct_change(fill_method=None).to_numpy(dtype=np.float32)            # (T, S)
    rq = b["QQQ"].pct_change().reindex(px.index).fillna(0).to_numpy(dtype=np.float32)
    T, S = R.shape
    ew = np.full((T, S), np.nan, np.float32); prev = np.full(S, np.nan, np.float32)
    for t in range(T):                                                          # EWMA(0.94) = GARCH 쪽 대체값과 같은 식
        x = R[t]; ok = ~np.isnan(x)
        init = ok & np.isnan(prev); prev[init] = x[init] ** 2 + 1e-6
        upd = ok & ~init; prev[upd] = 0.94 * prev[upd] + 0.06 * x[upd] ** 2
        ew[t] = prev
    lv = np.log(R ** 2 + 1e-7); le = np.log(ew + 1e-8)
    F = np.stack([np.clip(R / 0.05, -6, 6), (lv + 8) / 3, (le + 7.5) / 1.5,
                  np.broadcast_to(np.clip(rq / 0.02, -6, 6)[:, None], (T, S)), np.broadcast_to(((np.log(rq ** 2 + 1e-7) + 10) / 3)[:, None], (T, S))], -1)
    F = np.nan_to_num(F, nan=0.0).astype(np.float32).transpose(1, 0, 2).copy()   # (S, T, nf)
    glitch = (R >= 1.0) | (R <= -0.95)                                          # 하루 +100% 이상, −95% 이하 = 분할·데이터 오류 의심
    print(f"  데이터 오류 의심 칸 {int(glitch.sum())}개 (전체 {int((~np.isnan(R)).sum()):,}칸) → 학습 목표·평가에서 양쪽 모두 제외", flush=True)
    R = np.where(glitch, np.nan, R).astype(np.float32)
    valid = ~np.isnan(R)                                                        # (T, S)
    return px, sig, b, rf, R, F, valid, le

class Net(nn.Module):
    def __init__(s, nf, h, layers):
        super().__init__(); s.rnn = nn.GRU(nf, h, num_layers=layers, batch_first=True); s.head = nn.Sequential(nn.Linear(h + 1, 16), nn.GELU(), nn.Linear(16, 1))
    def forward(s, x, le_last):                         # 마지막 날 EWMA 로그분산 + GRU가 배운 보정
        o, _ = s.rnn(x); return (le_last + s.head(torch.cat([o[:, -1], le_last], -1))).clamp(-10.5, 0)   # 일간 변동성 0.52%(연 8%) ~ 100%: GARCH 예측의 하위 0.1%(−10.2)와 비슷한 바닥

def windows(valid, L, t_lo, t_hi):
    """t: 학습/예측 기준일(t까지 관측). 지난 L일과 t+1이 모두 유효한 (t, s)."""
    T, S = valid.shape; cs = np.vstack([np.zeros((1, S), int), np.cumsum(valid, 0)])
    ts = np.arange(max(L, t_lo), min(t_hi, T - 1))
    ok = (cs[ts + 1] - cs[ts + 1 - L] == L) & valid[ts + 1]
    t_idx, s_idx = np.nonzero(ok); return ts[t_idx], s_idx

def batch(F, le, R, t, s, L, target=True):
    idx = t[:, None] + np.arange(-L + 1, 1)[None]
    x = torch.from_numpy(F[s[:, None], idx]); lel = torch.from_numpy(np.nan_to_num(le[t, s], nan=-7.5)[:, None].astype(np.float32))
    y = torch.from_numpy((R[t + 1, s] ** 2)[:, None].astype(np.float32)) if target else None
    return x, lel, y

def qlike(lvp, r2): return (lvp + r2 / torch.exp(lvp)).mean()
R2_FLOOR = 1e-6   # 학습 목표의 바닥: 가격이 안 움직인 날(r=0)이 예측을 0으로 끌어내리는 것을 막는다(평가는 바닥 없이)

def train(F, le, R, valid, cfg, t_end, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    t, s = windows(valid, cfg["L"], 0, t_end)                                  # t+1 < t_end → 학습 목표도 t_end 전
    t, s = t[t + 1 < t_end], s[t + 1 < t_end]
    net = Net(F.shape[2], cfg["h"], cfg["layers"]); opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    n = min(cfg["n"], len(t)); B = 4096
    for ep in range(cfg["epochs"]):
        pick = rng.choice(len(t), n, replace=False)
        for k in range(0, n, B):
            j = pick[k:k + B]; x, lel, y = batch(F, le, R, t[j], s[j], cfg["L"])
            loss = qlike(net(x, lel), y.clamp(min=R2_FLOOR)); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    return net

@torch.no_grad()
def predict(net, F, le, R, valid, L, t_lo, t_hi):
    T, S = valid.shape; cs = np.vstack([np.zeros((1, S), int), np.cumsum(valid, 0)])
    ts = np.arange(max(L, t_lo), min(t_hi, T)); ok = (cs[ts + 1] - cs[ts + 1 - L] == L)
    ti, si = np.nonzero(ok); t, s = ts[ti], si; out = np.full((T, S), np.nan, np.float32)
    for k in range(0, len(t), 8192):
        x, lel, _ = batch(F, le, R, t[k:k + 8192], s[k:k + 8192], L, target=False)
        out[t[k:k + 8192], s[k:k + 8192]] = net(x, lel).squeeze(1).numpy()
    return out                                                                  # 일간 log σ²

def score(lvp, R, rows):
    """rows 날짜(예측 기준일)의 QLIKE. 다음 날 수익과 비교."""
    a = lvp[rows][:-1] if rows[-1] == len(R) - 1 else lvp[rows]; r2 = R[np.array(rows)[:len(a)] + 1] ** 2
    m = ~np.isnan(a) & ~np.isnan(r2); return float(np.mean(a[m] + r2[m] / np.exp(a[m]))), m

def garch_lv(sig): return np.log((sig.to_numpy(dtype=np.float64) ** 2) / 252)

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "tune"
    px, sig, b, rf, R, F, valid, le = build(); dates = px.index; yr = dates.year.to_numpy()
    G = garch_lv(sig); G = np.where(np.isfinite(G), G, np.nan)                  # GARCH 패널의 0·무한값 칸은 비교에서 제외
    if mode == "tune":
        t_tr = int(np.searchsorted(dates, pd.Timestamp("2015-01-01"))); t_va = int(np.searchsorted(dates, pd.Timestamp("2019-01-01")))
        rows = np.arange(t_tr, t_va - 1)
        both = lambda a: (~np.isnan(a[rows])) & ~np.isnan(G[rows])
        grid = [dict(L=L, h=h, layers=1, lr=2e-3, epochs=4, n=150_000) for L, h in itertools.product((20, 60), (16, 32))]
        res = []
        for cfg in grid:
            t0 = time.time(); net = train(F, le, R, valid, cfg, t_tr); lvp = predict(net, F, le, R, valid, cfg["L"], t_tr, t_va)
            m = both(lvp) & ~np.isnan(R[rows + 1]); r2 = R[rows + 1] ** 2
            q_nn = float(np.mean((lvp[rows] + r2 / np.exp(lvp[rows]))[m])); q_g = float(np.mean((G[rows] + r2 / np.exp(G[rows]))[m]))
            res.append(dict(cfg, qlike=q_nn, garch=q_g, sec=round(time.time() - t0)))
            assert np.isfinite(q_nn), "QLIKE가 유한하지 않다"
            print(f"  L={cfg['L']:2d} h={cfg['h']:2d} layers={cfg['layers']}  QLIKE {q_nn:.4f}  (GARCH {q_g:.4f})  {time.time()-t0:.0f}초", flush=True)
        best = min(res, key=lambda r: r["qlike"] - r["garch"])   # 같은 칸의 GARCH 대비 개선폭으로 고른다(설정마다 비교 칸이 조금 달라서)
        cfg = {k: best[k] for k in ("L", "h", "layers", "lr", "epochs", "n")}
        body = json.dumps(dict(created=pd.Timestamp.now(tz="Asia/Seoul").strftime("%Y-%m-%d %H:%M:%S %z"), rule="학습 ~2014, 검증 2015~2018에서 같은 칸 GARCH 대비 QLIKE 개선폭 최대. 2019 이후 데이터 미사용",
                               cfg=cfg, grid=res), ensure_ascii=False, indent=1)
        (OUT / "dl_seal.json").write_text(body, encoding="utf-8")
        (OUT / "dl_seal.sha256").write_text(hashlib.sha256(body.encode("utf-8")).hexdigest())
        print("봉인 설정:", cfg, "\nSHA-256", hashlib.sha256(body.encode("utf-8")).hexdigest())
    else:
        body = (OUT / "dl_seal.json").read_text(encoding="utf-8")
        assert hashlib.sha256(body.encode("utf-8")).hexdigest() == (OUT / "dl_seal.sha256").read_text().strip(), "봉인 불일치"
        cfg = json.loads(body)["cfg"]; out = np.full(R.shape, np.nan, np.float32); rows_log = []
        for y in range(2005, int(yr.max()) + 1):
            t0 = time.time(); a = int(np.searchsorted(dates, pd.Timestamp(f"{y}-01-01"))); z = int(np.searchsorted(dates, pd.Timestamp(f"{y+1}-01-01")))
            net = train(F, le, R, valid, cfg, a, seed=y); lvp = predict(net, F, le, R, valid, cfg["L"], a, z); out[a:z] = lvp[a:z]
            rows = np.arange(a, min(z, len(R) - 1)); r2 = R[rows + 1] ** 2
            m = ~np.isnan(out[rows]) & ~np.isnan(G[rows]) & ~np.isnan(r2)
            qn = float(np.mean((out[rows] + r2 / np.exp(out[rows]))[m])); qg = float(np.mean((G[rows] + r2 / np.exp(G[rows]))[m]))
            ql = le[rows]; qe = float(np.mean((ql + r2 / np.exp(ql))[m]))
            d = ((out[rows] + r2 / np.exp(out[rows])) - (G[rows] + r2 / np.exp(G[rows])))[m]
            rows_log.append(dict(year=y, nn=qn, garch=qg, ewma=qe, win=float(np.mean(d < 0)), n=int(m.sum())))
            print(f"  {y}  QLIKE 딥러닝 {qn:.4f} · GARCH {qg:.4f} · EWMA {qe:.4f}  ({time.time()-t0:.0f}초)", flush=True)
        sig_nn = pd.DataFrame(np.sqrt(np.exp(out) * 252), index=dates, columns=px.columns)
        sig_nn = sig_nn.where(sig_nn.notna(), sig)                               # 예측 없는 날(상장 초기 등)은 GARCH와 같은 값
        sig_nn.to_csv(DATA / "dl_long.csv"); pd.DataFrame(rows_log).to_csv(OUT / "dl_qlike_by_year.csv", index=False)
        print("저장: final/data/dl_long.csv, final/out/dl_qlike_by_year.csv")
