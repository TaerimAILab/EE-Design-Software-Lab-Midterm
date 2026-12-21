"""기둥 1 · 봉인 탐색. 2001~2018 데이터만 보고 진화 알고리즘으로 하네스·엔진 파라미터를 고른다.
목표 함수(사전 고정): 세 하위 구간(2001-06, 2007-12, 2013-18) 샤프의 평균 − 0.5×표준편차. 최대낙폭이 −70%보다 나쁘면 벌점.
→ 한 구간에서만 빛나는 설정보다 모든 구간에서 고르게 나은 설정을 고르게 한다.
모든 시도를 기록해 Deflated Sharpe(시도 횟수 보정)를 계산한다.
사용: python final/search.py [세대=25] [인구=64] [시작=2001-01-02] [끝=2018-12-31] [출력이름=seal] [seed=7]
"""
import sys, json, time, pathlib, hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common as C

SPACE = {  # 이름: (종류, 범위)
    "N": ("int", 2, 8), "thr": ("float", 0.30, 1.00), "sigma_star": ("float", 0.30, 1.00), "stop": ("float", 0.20, 0.60),
    "k": ("float", 0.40, 0.90), "up_th": ("float", 0.40, 0.80), "min_hold": ("int", 10, 60), "cooldown": ("int", 21, 126),
    "surge": ("float", 0.30, 1.00), "trend_up": ("float", 1.00, 1.50), "trend_dn": ("float", 0.50, 1.00), "dir_on": ("int", 0, 1)}

_G = {}
def init():
    px, sig, b, rf = C.load(); _G.update(px=px, P=C.panels(px, sig), rf=rf)

def subs(start, end):
    y0, y1 = int(start[:4]), int(end[:4]); n = y1 - y0 + 1; k = 3
    cut = [y0 + round(i * n / k) for i in range(k + 1)]
    return [(f"{cut[i]}-01-01", f"{cut[i+1]-1}-12-31") for i in range(k)]

def evaluate(args):
    p, start, end = args
    q = dict(C.BASE); q.update(p)
    try:
        nav = C.run(q, _G["px"], _G["P"], _G["rf"], start, end)[0]
    except Exception as e:
        return dict(score=-9, err=str(e))
    full = C.stats(nav, _G["rf"])
    sh = [C.stats(nav.loc[a:z], _G["rf"])["Sharpe"] for a, z in subs(start, end)]
    score = float(np.mean(sh) - 0.5 * np.std(sh)) - (2.0 if full["MDD"] < -0.70 else 0.0)
    return dict(score=score, sub_sharpe=sh, **full)

def rand(rng):
    out = {}
    for k, (t, lo, hi) in SPACE.items():
        out[k] = int(rng.integers(lo, hi + 1)) if t == "int" else round(float(rng.uniform(lo, hi)), 3)
    return out

def mutate(p, rng, rate=0.3):
    q = dict(p)
    for k, (t, lo, hi) in SPACE.items():
        if rng.random() < rate:
            if t == "int": q[k] = int(np.clip(q[k] + rng.integers(-max(1, (hi - lo) // 6), max(1, (hi - lo) // 6) + 1), lo, hi))
            else: q[k] = round(float(np.clip(q[k] + rng.normal(0, (hi - lo) / 8), lo, hi)), 3)
    return q

def cross(a, b, rng):
    return {k: (a[k] if rng.random() < 0.5 else b[k]) for k in SPACE}

def search(gens, pop, start, end, seed, ex, log=print):
    rng = np.random.default_rng(seed)
    base = {k: C.BASE[k] for k in SPACE}
    popl = [base] + [rand(rng) for _ in range(pop - 1)]
    trials, seen = [], {}
    for g in range(gens):
        todo = [p for p in popl if json.dumps(p, sort_keys=True) not in seen]
        for p, r in zip(todo, ex.map(evaluate, [(p, start, end) for p in todo])):
            seen[json.dumps(p, sort_keys=True)] = r; trials.append(dict(gen=g, params=p, **r))
        ranked = sorted(popl, key=lambda p: -seen[json.dumps(p, sort_keys=True)]["score"])
        best = ranked[0]; br = seen[json.dumps(best, sort_keys=True)]
        log(f"  세대 {g+1:2d}/{gens} · 누적 시도 {len(trials):4d} · 최고 점수 {br['score']:.3f} (CAGR {br['CAGR']:.1%}, MDD {br['MDD']:.0%}, 샤프 {br['Sharpe']:.2f})")
        elite = ranked[: max(2, pop // 4)]
        kids = []
        while len(elite) + len(kids) < pop:
            a, b = rng.choice(len(elite), 2, replace=False)
            kids.append(mutate(cross(elite[a], elite[b], rng), rng))
        popl = elite + kids
    best = max(seen, key=lambda s: seen[s]["score"])
    return json.loads(best), seen[best], trials

if __name__ == "__main__":
    a = sys.argv[1:] + [None] * 6
    gens, pop = int(a[0] or 25), int(a[1] or 64); start, end = a[2] or C.TRAIN[0], a[3] or C.TRAIN[1]; name = a[4] or "seal"; seed = int(a[5] or 7)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=14, initializer=init) as ex:
        best, res, trials = search(gens, pop, start, end, seed, ex)
    out = pathlib.Path(__file__).resolve().parent / "out"; out.mkdir(exist_ok=True)
    pd.DataFrame([{**t["params"], **{k: v for k, v in t.items() if k not in ("params", "sub_sharpe")}} for t in trials]).to_csv(out / f"{name}_trials.csv", index=False)
    seal = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %z"), search_window=[start, end], objective="mean(sub-period Sharpe) - 0.5*std, MDD<-70% penalty",
                generations=gens, population=pop, seed=seed, n_trials=len(trials), params=best, train_result=res)
    body = json.dumps(seal, ensure_ascii=False, sort_keys=True, indent=1)
    (out / f"{name}.json").write_text(body, encoding="utf-8")
    h = hashlib.sha256(body.encode("utf-8")).hexdigest()
    (out / f"{name}.sha256").write_text(h + "\n", encoding="utf-8")
    print(f"\n봉인 완료 · {len(trials)}회 시도 · {time.time()-t0:.0f}초 · SHA-256 {h[:16]}…")
    print(json.dumps(best, ensure_ascii=False))
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()})
