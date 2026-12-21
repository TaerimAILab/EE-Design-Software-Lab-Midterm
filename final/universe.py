"""기둥 2 · 평행우주 생성기.
실제 2001~2026 시세에서 '날짜 블록'을 무작위로 이어 붙여(정상 블록 부트스트랩, 평균 126거래일) 있을 수 있었던 다른 역사를 만든다.
 - 같은 날짜 블록을 모든 종목에 같이 쓰므로 종목 간 상관(동반 폭락 등)과 변동성 뭉침이 유지된다.
 - 그날 상장 전이던 종목은 '시장 모형'으로 채운다: β_i × QQQ 수익 + 그 종목 자신의 잔차 블록(연속 구간).
 - 상장폐지 주입: 종목마다 연 λ의 확률로 하루에 −55% 후 거래 정지(가격 고정). 
   −55%는 나스닥 성과 관련 상장폐지 수익률 추정치(Shumway & Warther 1999) 수준. λ는 가정이라 0~10%로 민감도 분석.
 - GARCH 예측은 종목별 (ω, α, β)를 실제 데이터 전 구간에서 한 번 추정해 고정하고 재귀만 돌린다(원본은 매년 재추정).
"""
import sys, json, pathlib, warnings
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common as C
warnings.filterwarnings("ignore")
WARM, HORIZON, BLOCK, DELIST_RET = 260, 1960, 126, -0.55

def fit_params(px, b):
    path = C.D / "garch_params.json"
    if path.exists(): return json.loads(path.read_text())
    from arch import arch_model
    R = px.pct_change(fill_method=None); q = b["QQQ"].pct_change(); out = {}
    for t in px.columns:
        r = R[t].dropna(); x = r.to_numpy() * 100
        try:
            p = arch_model(x, mean="Zero", vol="GARCH", p=1, q=1, rescale=False).fit(disp="off").params
            om, a, be = float(p["omega"]), float(p["alpha[1]"]), float(p["beta[1]"])
            if a + be >= 0.999: raise ValueError
        except Exception:
            v = float(np.var(x)); om, a, be = v * 0.01, 0.06, 0.93   # 추정 실패 시 EWMA에 가까운 값
        qq = q.reindex(r.index); ok = qq.notna()
        beta = float(np.cov(r[ok], qq[ok])[0, 1] / qq[ok].var())
        out[t] = dict(omega=om, alpha=a, beta=be, mbeta=beta)
    path.write_text(json.dumps(out)); return out

class World:
    def __init__(self):
        self.px, _, self.b, self.rf = C.load()
        self.px = self.px.loc["2001-01-02":]; self.b = self.b.loc[self.px.index]; self.rf = self.rf.loc[self.px.index]
        self.R = self.px.pct_change(fill_method=None).to_numpy(); self.R[0] = np.nan
        self.rq = self.b["QQQ"].pct_change().fillna(0).to_numpy(); self.rfa = self.rf.to_numpy()
        self.gp = fit_params(self.px, self.b); self.cols = list(self.px.columns)
        self.resid = []
        for j, t in enumerate(self.cols):
            r = self.R[:, j]; ok = ~np.isnan(r)
            self.resid.append((r[ok] - self.gp[t]["mbeta"] * self.rq[ok]))

    def make(self, seed, lam=0.0):
        rng = np.random.default_rng(seed); T = len(self.rq); L = WARM + HORIZON
        idx, blocks = [], []
        while len(idx) < L:
            s = int(rng.integers(1, T)); n = int(rng.geometric(1 / BLOCK)); seg = list(range(s, min(s + n, T)))
            blocks.append((len(idx), len(seg))); idx += seg
        idx = np.array(idx[:L]); blocks = [(a, min(n, L - a)) for a, n in blocks if a < L]
        Rs = self.R[idx].copy(); rq = self.rq[idx]
        for j, t in enumerate(self.cols):
            e = self.resid[j]; mb = self.gp[t]["mbeta"]
            for a, n in blocks:
                m = np.isnan(Rs[a:a + n, j])
                if not m.any(): continue
                st = int(rng.integers(0, max(1, len(e) - n)))
                fill = mb * rq[a:a + n] + np.resize(e[st:st + n], n)
                Rs[a:a + n, j] = np.where(m, fill, Rs[a:a + n, j])
        Rs = np.clip(Rs, -0.95, 5.0)
        dead = np.full(len(self.cols), L)
        if lam > 0:
            ev = rng.geometric(lam / 252, size=len(self.cols)) - 1
            for j, d in enumerate(ev):
                if d < L: Rs[d, j] = DELIST_RET; Rs[d + 1:, j] = 0.0; dead[j] = d
        dates = pd.bdate_range("2040-01-02", periods=L)
        px = pd.DataFrame(100 * np.cumprod(1 + Rs, axis=0), index=dates, columns=self.cols)
        # GARCH 재귀 (t 종가까지 → t+1 예측, 연율)
        x = Rs * 100; om = np.array([self.gp[t]["omega"] for t in self.cols]); al = np.array([self.gp[t]["alpha"] for t in self.cols]); be = np.array([self.gp[t]["beta"] for t in self.cols])
        s2 = om / np.maximum(1 - al - be, 1e-3); S = np.empty_like(x)
        for t in range(L):
            s2 = om + al * x[t] ** 2 + be * s2; S[t] = s2
        sig = pd.DataFrame(np.sqrt(S * 252) / 100, index=dates, columns=self.cols)
        alive = np.arange(L)[:, None] <= dead[None, :]
        ew_r = np.where(alive, Rs, np.nan); ew_r = np.nanmean(ew_r, axis=1)
        bench = pd.DataFrame({"QQQ": 100 * np.cumprod(1 + rq), "EW": 100 * np.cumprod(1 + np.nan_to_num(ew_r))}, index=dates)
        rf = pd.Series(self.rfa[idx], index=dates)
        return px, sig, bench, rf, dict(start=str(dates[WARM].date()), end=str(dates[-1].date()), n_dead=int((dead < L).sum()))

if __name__ == "__main__":
    import time
    W = World(); t = time.time(); px, sig, bench, rf, info = W.make(1, 0.05); print("make", round(time.time() - t, 2), "s", info)
    P = C.panels(px, sig); a, z = info["start"], info["end"]
    for nm, p in (("중간 규칙", C.BASE), ("엔진 없이", {**C.BASE, "sigma_star": 99})):
        nav = C.run(p, px, P, rf, a, z)[0]; s = C.stats(nav, rf); print(nm, {k: round(v, 3) for k, v in s.items()})
    for c in bench: print(c, round(C.stats(bench[c].loc[a:z], rf)["CAGR"], 3), round(C.stats(bench[c].loc[a:z], rf)["MDD"], 3))
