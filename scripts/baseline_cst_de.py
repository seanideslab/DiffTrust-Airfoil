"""
baseline_cst_de.py — 傳統最佳化基準：CST（上下表面各 8 係數）＋差分演化，NeuralFoil 評分
放置位置：scripts/baseline_cst_de.py，於專案根目錄執行。

問題定義（與擴散模型同一評分器、同一設計空間、同一幾何後處理）：
  maximize   L/D  （NeuralFoil medium，Re = 5.0e4，α = 5°）
  subject to |C_L − 0.80| ≤ 0.05
             幾何有效（src.metrics.geometry_valid：內部不交叉、尾緣間隙 ≥ 1e-4c）
             t/c 介於訓練資料 CST 幾何的 [p5, p95]
             NeuralFoil 收斂（analysis_confidence > 0.3，src.aero.evaluate 的判定）
  每個候選在評分前先經 Stab-4 幾何投影（src.stabilization.stab4_project），
  與擴散模型最終輸出所用的投影相同。
設計變數範圍：訓練資料 S3 階段 CST 係數逐一取 [p1, p99]。
約束處理：違反 C_L 或 t/c 以線性懲罰；幾何無效或 NeuralFoil 不收斂給固定大值。

預算（NeuralFoil 評估次數）：
  4020  ＝ 擴散模型產生一個設計所用的 NeuralFoil 次數：20 步 × (1 + 2 × 100) 有限差分
  40000 ＝ 充裕預算，用來看傳統最佳化在此問題上的上限
用法：
  python scripts/baseline_cst_de.py --budget 4020  --seeds 1 2 3 4 5
  python scripts/baseline_cst_de.py --budget 40000 --seeds 1 2 3 4 5
  python scripts/baseline_cst_de.py --budget 40000 --seeds 1 2 3 4 5 --conf-min 0.9   # 限制代理模型信心
  # 擴散樣本當初始族群（族群 50）vs 同大小 LHS 初始族群：
  python scripts/baseline_cst_de.py --budget 4020 --seeds 42 1 2 3 4 5 --pop 50
  python scripts/baseline_cst_de.py --budget 4020 --seeds 42 1 2 3 4 5 --pop 50 --init-label noguide \
      --init outputs/secant/s{seed}/candidates/coldstart_noguide/all_coords.npz
輸出：outputs/baseline_de/b{budget}[_c{conf}]/
  s{seed}/summary.json、s{seed}/history.csv、s{seed}/best.dat
  summary.csv（各種子一列）
  另把各種子最佳設計放到 outputs/candidates/baseline_de_b{budget}/，並寫 manifest.json
  供 xfoil_seq.py 以 --manifest 參數做 XFoil 驗證。
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, sys, time
import numpy as np

ROOT = os.getcwd()
sys.path.insert(0, ROOT)
import yaml
from scipy.optimize import differential_evolution
from scipy.stats import qmc
from src.geometry import cosine_x, cst_to_matrix, cst_fit_matrix
from src import aero
from src.metrics import geometry_valid
from src.stabilization import stab4_project

RE, ALPHA, CL_T, CL_TOL = 5.0e4, 5.0, 0.80, 0.05
BIG = 1.0e3
P_CL, P_TC = 500.0, 2000.0


def load_space(cfg):
    d = cfg["dataset"]
    z = np.load(os.path.join(d["out_dir"], "s3_cst.npz"), allow_pickle=True)
    W = np.hstack([z["Wu"], z["Wl"]])                       # (n_base, 16)
    lo, hi = np.percentile(W, 1, axis=0), np.percentile(W, 99, axis=0)
    tc = np.max(z["X"][:, 0] - z["X"][:, 1], axis=1)
    return list(zip(lo, hi)), (float(np.percentile(tc, 5)), float(np.percentile(tc, 95))), W.shape[0]


ALPHA_GRID = np.arange(0.0, 10.01, 0.5)


def eval_clmatch(X, xs, Re, CL_star):
    """C_L 匹配：一次 NeuralFoil 呼叫掃 α = 0–10°（0.5° 間隔），在 C_L 首次升過 C_L* 處內插 L/D。"""
    try:
        coords = aero._matrix_to_coords(X, xs)
        import aerosandbox as asb, neuralfoil as nf
        o = nf.get_aero_from_airfoil(airfoil=asb.Airfoil(coordinates=coords), alpha=ALPHA_GRID, Re=Re,
                                     model_size="medium")
        cl, cd, cf = (np.asarray(o[k], float).ravel() for k in ("CL", "CD", "analysis_confidence"))
    except Exception:
        return dict(converged=False)
    k = np.where((cl[:-1] <= CL_star) & (cl[1:] > CL_star))[0]
    if not len(k):
        return dict(converged=False)
    i = k[0]; f = (CL_star - cl[i]) / (cl[i + 1] - cl[i])
    lerp = lambda y: float(y[i] + f * (y[i + 1] - y[i]))
    CD, conf = lerp(cd), lerp(cf)
    ok = np.isfinite(CD) and CD > 1e-6 and conf > 0.3
    return dict(converged=bool(ok), CL=float(CL_star), CD=CD, LD=float(CL_star / CD) if ok else np.nan,
                conf=conf, alpha=float(ALPHA_GRID[i] + f * 0.5))


class Problem:
    def __init__(self, cfg, tc_band, budget, conf_min=0.3, N=100, objective="alpha5", prior=None):
        self.budget, self.conf_min = budget, conf_min
        self.objective, self.prior = objective, prior      # prior: (scorer, tau, lam, kind) 或 None
        self.n_prior, self.t_prior = 0, 0.0
        self.N, self.xs, self.s = N, cosine_x(N), cfg["stabilization"]
        self.nc = cfg["dataset"]["cst_nc"]
        self.tc_lo, self.tc_hi = tc_band
        self.n_eval = 0
        self.best = None                                    # 目前最佳可行解
        self.hist = []                                      # (評估次數, 最佳可行 L/D)

    def geometry(self, w):
        X = cst_to_matrix(w[:self.nc], w[self.nc:], self.N)
        return stab4_project(X, self.s)

    def __call__(self, w):
        if self.n_eval >= self.budget:                      # 預算用完：不再呼叫 NeuralFoil
            return BIG
        self.n_eval += 1
        X = self.geometry(np.asarray(w))
        if not geometry_valid(X):
            return BIG
        if self.objective == "clmatch":
            r = eval_clmatch(X, self.xs, RE, CL_T)
        else:
            r = aero.evaluate(X, self.xs, RE, ALPHA)
        if not r["converged"] or r["conf"] < self.conf_min:
            return BIG
        tc = float(np.max(X[0] - X[1]))
        v_cl = max(0.0, abs(r["CL"] - CL_T) - CL_TOL)
        v_tc = max(0.0, self.tc_lo - tc) + max(0.0, tc - self.tc_hi)
        pen, score = 0.0, None
        if self.prior is not None:
            scorer, tau, lam, kind = self.prior
            t0 = time.time()
            if kind == "diffusion":
                score = scorer(X)                           # 去噪誤差
            elif kind == "conf":
                score = 1.0 - float(r["conf"])              # 1 − NeuralFoil 信心值
            else:
                score = scorer(np.asarray(w, float))        # CST 係數到資料庫的 Mahalanobis 距離
            self.t_prior += time.time() - t0; self.n_prior += 1
            pen = lam * max(0.0, score / tau - 1.0)
        f = -r["LD"] + pen
        if v_cl == 0.0 and v_tc == 0.0 and (self.best is None or f < self.best["f"]):
            self.best = dict(LD=float(r["LD"]), CL=float(r["CL"]), CD=float(r["CD"]), tc=tc,
                             conf=float(r["conf"]), eval=self.n_eval, w=list(map(float, w)), X=X,
                             f=float(f), prior_score=score, alpha=r.get("alpha", ALPHA))
        if self.n_eval % 50 == 0 or self.best is not None and self.best["eval"] == self.n_eval:
            self.hist.append((self.n_eval, self.best["LD"] if self.best else None))
        return f + P_CL * v_cl + P_TC * v_tc


def save_dat(X, path, name):
    xs = cosine_x(X.shape[1])
    with open(path, "w") as f:
        f.write(name + "\n")
        for x, y in zip(np.concatenate([xs[::-1], xs[1:]]), np.concatenate([X[0][::-1], X[1][1:]])):
            f.write(f"{x:.6f} {y:.6f}\n")


def build_init(bounds, seed, pop, init_tmpl, nc):
    """初始族群：pop 個 LHS 點；若給 init_tmpl（擴散模型樣本 all_coords.npz），以其 CST 擬合係數取代前段。"""
    lo, hi = np.array(bounds).T
    info = {}
    W = []
    if init_tmpl:
        p = init_tmpl.format(seed=seed)
        X = np.load(p, allow_pickle=True)["X"]
        errs, nclip = [], 0
        for Xi in X:
            (wu, wl), _, err = cst_fit_matrix(Xi, Xi.shape[1], nc)
            w = np.concatenate([wu, wl]); nclip += int(np.sum((w < lo) | (w > hi)))
            W.append(np.clip(w, lo, hi)); errs.append(err)
        info = dict(init_file=p, n_from_init=len(W), fit_err_median=float(np.median(errs)),
                    fit_err_max=float(np.max(errs)), clipped_coef_frac=nclip / (len(W) * len(lo)))
    m = max(pop or 0, len(W)) or None
    if m is None:
        return "latinhypercube", info
    n_lhs = m - len(W)
    if n_lhs > 0:
        u = qmc.LatinHypercube(d=len(lo), seed=seed).random(n_lhs)
        W += list(lo + u * (hi - lo))
    info.update(pop=m, n_lhs=n_lhs)
    return np.array(W), info


def run_cmaes(prob, bounds, seed, init, budget):
    """CMA-ES：先評估整個初始族群，從其中最佳點出發，各維初始步長取初始族群的標準差；
    提早收斂則從目前最佳點以一半步長重啟，直到用完預算。"""
    import cma
    lo, hi = np.array(bounds).T
    U = (np.asarray(init) - lo) / (hi - lo)
    F = np.array([prob(w) for w in np.asarray(init)])
    x0, stds = U[np.argmin(F)], np.clip(U.std(axis=0), 0.02, 0.5)
    k = 0
    while prob.n_eval < budget:
        es = cma.CMAEvolutionStrategy(x0, 1.0, {"bounds": [0, 1], "CMA_stds": stds, "seed": seed + 1000 * k,
                                                "verbose": -9, "maxfevals": budget - prob.n_eval})
        while prob.n_eval < budget and not es.stop():
            P = es.ask()
            es.tell(P, [prob(lo + np.clip(x, 0, 1) * (hi - lo)) for x in P])
        if prob.best is not None:
            x0 = (np.array(prob.best["w"]) - lo) / (hi - lo)
        stds = np.clip(stds * 0.5, 0.005, 0.5); k += 1
    return k


def run(cfg, bounds, tc_band, budget, seed, popsize, out, conf_min, pop=None, init_tmpl=None,
        optimizer="de", objective="alpha5", prior=None):
    prob = Problem(cfg, tc_band, budget, conf_min, objective=objective, prior=prior)
    stop = lambda *a, **k: prob.n_eval >= budget
    init, info = build_init(bounds, seed, pop or (50 if optimizer == "cmaes" else None), init_tmpl,
                            cfg["dataset"]["cst_nc"])
    t0 = time.time()
    if optimizer == "cmaes":
        info["cma_restarts"] = run_cmaes(prob, bounds, seed, init, budget)
    else:
        differential_evolution(prob, bounds, seed=seed, popsize=popsize, maxiter=10**6, tol=0, atol=0,
                               polish=False, init=init, updating="immediate", callback=stop)
    wall = time.time() - t0
    info.update(optimizer=optimizer, objective=objective, prior_calls=prob.n_prior,
                prior_wall_s=round(prob.t_prior, 2))
    if prior is not None:
        info.update(prior_tau=prior[1], prior_lambda=prior[2], penalty=prior[3])
    os.makedirs(out, exist_ok=True)
    b = prob.best
    summ = dict(seed=seed, budget=budget, evals=prob.n_eval, wall_s=round(wall, 2),
                popsize_factor=popsize, conf_min=conf_min, feasible=b is not None, init=info,
                tc_band=list(tc_band), CL_target=CL_T, CL_tol=CL_TOL, Re=RE, alpha=ALPHA)
    if b:
        summ.update({k: b[k] for k in ("LD", "CL", "CD", "tc", "conf", "eval", "alpha", "prior_score")})
        summ["w"] = b["w"]
        save_dat(b["X"], os.path.join(out, "best.dat"), os.path.basename(os.path.dirname(out)) + f"_s{seed}")
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=2)
    with open(os.path.join(out, "history.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["evals", "best_feasible_LD"]); wr.writerows(prob.hist)
    return summ, (b["X"] if b else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--popsize", type=int, default=15, help="scipy 預設：族群 = popsize × 16")
    ap.add_argument("--re", type=float, default=5.0e4, help="雷諾數（預設 5e4）")
    ap.add_argument("--cl", type=float, default=0.80, help="目標 C_L*（預設 0.80）")
    ap.add_argument("--pop", type=int, default=None, help="族群大小（給定時覆寫 --popsize）")
    ap.add_argument("--init", default=None,
                    help="以擴散模型樣本當初始族群：all_coords.npz 路徑，可含 {seed}，"
                         "例 outputs/secant/s{seed}/candidates/coldstart_noguide/all_coords.npz")
    ap.add_argument("--init-label", default="diff", help="輸出名稱中的初始化標籤")
    ap.add_argument("--optimizer", choices=["de", "cmaes"], default="de")
    ap.add_argument("--objective", choices=["alpha5", "clmatch"], default="alpha5",
                    help="alpha5 = α=5° 的 L/D 且 |C_L−C_L*|≤0.05；clmatch = 在 C_L = C_L* 處的 L/D（掃 α 內插）")
    ap.add_argument("--prior-lambda", type=float, default=0.0,
                    help=">0 時加入擴散模型去噪誤差懲罰（需 --ckpt）；懲罰 = λ·max(0, 分數/τ − 1)")
    ap.add_argument("--prior-tau-pct", type=float, default=95.0,
                    help="τ 取資料庫翼型去噪誤差的第幾百分位數（預設 95）")
    ap.add_argument("--penalty", choices=["diffusion", "conf", "cst"], default="diffusion",
                    help="懲罰項種類：diffusion = 去噪誤差；conf = 1 − NeuralFoil 信心值；cst = CST 係數 Mahalanobis 距離")
    ap.add_argument("--prior-ts", type=int, nargs="+", default=[100, 300],
                    help="去噪誤差懲罰使用的雜訊步（預設 100 300）；單步評分例：--prior-ts 100")
    ap.add_argument("--prior-k", type=int, default=4,
                    help="去噪誤差懲罰每個雜訊步的固定雜訊抽樣數（預設 4）；單步評分例：--prior-k 1")
    ap.add_argument("--ckpt", default="checkpoints/phase2_ema.pt")
    ap.add_argument("--conf-min", type=float, default=0.3,
                    help="NeuralFoil analysis_confidence 下限；0.3 = 與擴散模型相同的收斂判定")
    a = ap.parse_args()
    global RE, CL_T
    RE, CL_T = a.re, a.cl
    cond = "" if (a.re == 5.0e4 and a.cl == 0.80) else f"Re{a.re:g}_CL{a.cl:g}_"
    cfg = yaml.safe_load(open(a.config, encoding="utf8"))
    bounds, tc_band, n_base = load_space(cfg)
    print(f"[space] {n_base} 個原始翼型的 CST 係數取 [p1, p99]；t/c 範圍 [{tc_band[0]:.4f}, {tc_band[1]:.4f}]")
    prior = None
    if a.prior_lambda > 0:
        z = np.load(os.path.join(cfg["dataset"]["out_dir"], "s3_cst.npz"), allow_pickle=True)
        idx = np.random.default_rng(0).choice(len(z["X"]), size=min(200, len(z["X"])), replace=False)
        if a.penalty == "diffusion":
            from src.prior_score import PriorScore
            scorer = PriorScore(a.config, a.ckpt, a.re, a.cl, 5.0, ts=tuple(a.prior_ts), K=a.prior_k)
            ref = [scorer(stab4_project(z["X"][i], cfg["stabilization"])) for i in idx]
        elif a.penalty == "conf":
            scorer, xs_ = None, cosine_x(100)
            ref = []
            for i in idx:
                Xi = stab4_project(z["X"][i], cfg["stabilization"])
                ri = eval_clmatch(Xi, xs_, a.re, a.cl) if a.objective == "clmatch" else aero.evaluate(Xi, xs_, a.re, ALPHA)
                if ri.get("conf") is not None and np.isfinite(ri["conf"]):
                    ref.append(1.0 - float(ri["conf"]))
        else:
            Wdb = np.hstack([z["Wu"], z["Wl"]])
            mu = Wdb.mean(axis=0)
            P = np.linalg.inv(np.cov(Wdb, rowvar=False) + 1e-8 * np.eye(Wdb.shape[1]))
            scorer = lambda w: float(np.sqrt(max((w - mu) @ P @ (w - mu), 0.0)))
            ref = [scorer(Wdb[i]) for i in idx]
        tau = float(np.percentile(ref, a.prior_tau_pct))
        prior = (scorer, tau, a.prior_lambda, a.penalty)
        print(f"[prior:{a.penalty}] 200 個資料庫翼型的分數 p50 {np.median(ref):.4g}（有效 {len(ref)} 個）；"
              f"τ = p{a.prior_tau_pct:g} = {tau:.4g}；λ = {a.prior_lambda:g}")
    tag = cond + f"b{a.budget}" + ("" if a.conf_min == 0.3 else f"_c{a.conf_min:g}") \
        + (f"_p{a.pop}" if a.pop else "") + ("_cmaes" if a.optimizer == "cmaes" else "") \
        + ("_clmatch" if a.objective == "clmatch" else "") \
        + (f"_prior{a.prior_lambda:g}" + ("" if a.prior_tau_pct == 95 else f"t{a.prior_tau_pct:g}")
           + ("" if a.penalty == "diffusion" else f"_pen-{a.penalty}")
           + ("" if a.penalty != "diffusion" or (a.prior_ts == [100, 300] and a.prior_k == 4)
              else "_ts" + "-".join(map(str, a.prior_ts)) + f"_k{a.prior_k}")
           if a.prior_lambda > 0 else "") + (f"_init-{a.init_label}" if a.init else "")
    root = os.path.join("outputs", "baseline_de", tag)
    cand = os.path.join("outputs", "candidates", f"baseline_de_{tag}")
    os.makedirs(cand, exist_ok=True)
    rows, manifest = [], {}
    for s in a.seeds:
        summ, X = run(cfg, bounds, tc_band, a.budget, s, a.popsize, os.path.join(root, f"s{s}"), a.conf_min,
                      a.pop, a.init, a.optimizer, a.objective, prior)
        rows.append(summ)
        print(f"[seed {s}] evals={summ['evals']} wall={summ['wall_s']}s feasible={summ['feasible']} "
              + (f"L/D={summ['LD']:.2f} CL={summ['CL']:.3f} t/c={summ['tc']:.4f} (第 {summ['eval']} 次評估找到)"
                 if summ["feasible"] else ""), flush=True)
        if X is not None:
            name = f"baseline_de_{tag}_s{s}"
            p = os.path.join(cand, name + ".dat"); save_dat(X, p, name)
            manifest[name] = dict(group=f"baseline_de_{tag}", rank=0, seed=s,
                                  LD=summ["LD"], file=p.replace(os.sep, "/"),
                                  sha256=hashlib.sha256(open(p, "rb").read()).hexdigest())
    keys = ["seed", "budget", "conf_min", "evals", "wall_s", "feasible", "LD", "CL", "CD", "tc", "conf", "eval"]
    with open(os.path.join(root, "summary.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); wr.writeheader(); wr.writerows(rows)
    json.dump(manifest, open(os.path.join(cand, "manifest.json"), "w"), indent=1)
    ok = [r for r in rows if r["feasible"]]
    if ok:
        ld = np.array([r["LD"] for r in ok])
        print(f"\n[budget {a.budget}] 可行 {len(ok)}/{len(rows)}；L/D 平均 {ld.mean():.2f} ± {ld.std(ddof=1) if len(ld)>1 else 0:.2f}，"
              f"每次最佳化平均 {np.mean([r['wall_s'] for r in rows]):.1f} s")
    print("->", root, "|", cand)


if __name__ == "__main__":
    main()
