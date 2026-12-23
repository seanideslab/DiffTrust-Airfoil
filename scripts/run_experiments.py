"""
實驗驅動腳本（對應論文 Ch4）。每個子命令自動產表(CSV/JSON)+圖，對回論文章節。
所有結果寫到 outputs/，固定 seed，可重現。

需先完成：資料集(dataset.npz)、config 回填 mu_d/sigma_d、訓練好的 checkpoint(phase2_ema.pt)。

用法：
  python scripts/run_experiments.py sampler_speed   --ckpt checkpoints/phase2_ema.pt   # §4.2 取樣效率
  python scripts/run_experiments.py ablation        --ckpt ...   # §4.3 六層消融
  python scripts/run_experiments.py coldstart       --ckpt ... --n 50   # §4.4/4.6.4 冷啟動分佈
  python scripts/run_experiments.py warmstart       --ckpt ... --ref SD7037   # §4.5 熱啟動
  python scripts/run_experiments.py all             --ckpt ...
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model import build_model
from src.diffusion import DDPMSchedule
from src.sampler import PhysicsGuidedSampler
from src.geometry import cosine_x, read_uiuc_dat, to_surface_matrix
from src import aero, metrics as M, stabilization as st

OUT = "outputs"


def load(cfg_path, ckpt):
    cfg = yaml.safe_load(open(cfg_path))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg).to(dev)
    ck = torch.load(ckpt, map_location=dev, weights_only=False)  # 自存 checkpoint 內嵌 cfg
    # 幾何正規化常數：必須與模型訓練時相同。來源優先序：
    #   checkpoint["norm"]（新版 train.py）> checkpoint 內嵌 cfg > dataset.npz
    # config.yaml 的值只用來比對，不一致時以訓練值為準並警告。
    norm, src = ck.get("norm"), "checkpoint[norm]"
    if not norm:
        dd = (ck.get("cfg") or {}).get("dataset", {})
        if dd.get("mu_d") is not None:
            norm, src = {"mu_d": dd["mu_d"], "sigma_d": dd["sigma_d"]}, "checkpoint[cfg]"
    npz = os.path.join(cfg["dataset"]["out_dir"], "dataset.npz")
    if os.path.exists(npz):
        z = np.load(npz)
        nz = {"mu_d": float(z["mu_d"]), "sigma_d": float(z["sigma_d"])}
        if not norm:
            norm, src = nz, "dataset.npz"
        elif any(abs(norm[k] - nz[k]) > 1e-9 for k in nz):
            print(f"[warn] checkpoint 與 dataset.npz 的正規化常數不同：{norm} vs {nz}；"
                  "以 checkpoint 為準（模型是用它訓練的）")
    assert norm, "找不到訓練時的正規化常數（checkpoint 與 dataset.npz 都沒有）"
    old = (cfg["dataset"].get("mu_d"), cfg["dataset"].get("sigma_d"))
    if old[0] is not None and any(abs(a - b) > 1e-9 for a, b in zip(old, (norm["mu_d"], norm["sigma_d"]))):
        print(f"[warn] config.yaml 的 mu_d/sigma_d {old} 與訓練值不同，改用訓練值")
    cfg["dataset"]["mu_d"], cfg["dataset"]["sigma_d"] = float(norm["mu_d"]), float(norm["sigma_d"])
    NORM_USED.update(mu_d=cfg["dataset"]["mu_d"], sigma_d=cfg["dataset"]["sigma_d"], source=src)
    print(f"[norm] mu_d={NORM_USED['mu_d']:.6f} sigma_d={NORM_USED['sigma_d']:.6f} 來源={src}")
    model.load_state_dict(ck["model"]); model.eval()
    sched = DDPMSchedule(cfg["diffusion"]["T"], device=dev)
    v_range = ck.get("v_range")  # 條件正規化範圍，取樣時還原 0–1 條件；舊 checkpoint 可能無
    if v_range is None:
        print("[warn] checkpoint 無 v_range，取樣條件將不正規化，可能與訓練錯配。"
              "建議用新版 train.py 重存 checkpoint。")
    smp = PhysicsGuidedSampler(model, sched, cfg, device=dev, v_range=v_range)
    os.makedirs(OUT, exist_ok=True)
    return cfg, smp, sched, dev


NORM_USED = {}   # 本次取樣實際使用的正規化常數，寫入各實驗輸出供追溯

# 論文全章工作條件：Re = 5.0e4, CL* = 0.80, alpha = 5°（可用 --re/--cl/--alpha 覆寫）
COND = {"Re": 5.0e4, "CL": 0.80, "alpha": 5.0}


def _cond(cfg, logRe=None, CL_star=None, alpha=None):
    logRe = logRe if logRe is not None else float(np.log10(COND["Re"]))
    CL_star = CL_star if CL_star is not None else COND["CL"]
    alpha = alpha if alpha is not None else COND["alpha"]
    return (logRe, CL_star, alpha)


# ---------------- 候選翼型座標保存（供 XFoil 用）----------------
def save_dat(X, path, name):
    """X: (2,N) 上/下表面 y（cosine x）。寫 Selig 格式：TE->上->LE->下->TE。"""
    xs = cosine_x(X.shape[1])
    xu, yu = xs[::-1], X[0][::-1]
    xl, yl = xs[1:], X[1][1:]
    with open(path, "w") as f:
        f.write(f"{name}\n")
        for x, y in zip(np.concatenate([xu, xl]), np.concatenate([yu, yl])):
            f.write(f"{x:.6f} {y:.6f}\n")


def save_candidates(Xs, lds, tag, topk=12, extra=None):
    """存全部座標(npz)+逐樣本表(csv)+依 L/D 排序前 topk 的 .dat。lds 中 None 表示未收斂。"""
    os.makedirs(f"{OUT}/candidates/{tag}", exist_ok=True)
    Xs = np.asarray(Xs)
    ld_arr = np.array([np.nan if v is None else v for v in lds], dtype=float)
    np.savez(f"{OUT}/candidates/{tag}/all_coords.npz", X=Xs, LD=ld_arr)
    with open(f"{OUT}/candidates/{tag}/per_sample.csv", "w") as f:
        keys = list(extra[0].keys()) if extra else []
        f.write("orig_idx,LD," + ",".join(keys) + "\n")
        for i, v in enumerate(ld_arr):
            ex = ",".join(str(extra[i][k]) for k in keys) if extra else ""
            f.write(f"{i},{'' if np.isnan(v) else round(v, 4)},{ex}\n")
    order = [i for i in np.argsort(-np.nan_to_num(ld_arr, nan=-1e9)) if not np.isnan(ld_arr[i])][:topk]
    for rank, i in enumerate(order):
        save_dat(Xs[i], f"{OUT}/candidates/{tag}/{tag}_r{rank:02d}_orig{i:03d}.dat",
                 f"{tag}_r{rank:02d}_orig{i:03d}")
    print(f"-> {OUT}/candidates/{tag}/ （top-{len(order)} .dat + all_coords.npz + per_sample.csv）")


# ---------------- §4.2 取樣效率 ----------------
def exp_sampler_speed(cfg, smp, sched, dev, args):
    """§4.2：三種「真正不同」的更新公式比較。三者共用同一個 x0 預測、CFG、物理引導與
    穩定層，只差在 x_t -> x_t' 的更新：DDPM 祖先取樣 1000 步、DDIM 50 步、
    DPM-Solver++ 2M 20 步。除時間外同時記錄 L/D 與收斂率，確認加速不犧牲品質。"""
    v = _cond(cfg)
    results = []
    steps0 = smp.cfg["sampler"]["steps"]
    for name, solver, steps in [("DDPM-1000", "ddpm", 1000),
                                ("DDIM-50", "ddim", 50),
                                ("DPM-Solver++2M-20", "dpmpp2m", 20)]:
        smp.cfg["sampler"]["steps"] = steps
        if dev == "cuda": torch.cuda.synchronize()
        t0 = time.time()
        X = smp.sample(v, n_samples=args.n, guide=True, seed=cfg["seed"], solver=solver)
        if dev == "cuda": torch.cuda.synchronize()
        dt = time.time() - t0
        vr = np.mean([M.geometry_valid(X[b]) for b in range(len(X))])
        lds = []
        for b in range(len(X)):
            r = M.evaluate_airfoil(X[b], 10 ** v[0], v[2], want_bl=False)
            if r["converged"]: lds.append(r["LD"])
        results.append({"method": name, "solver": solver, "steps": steps,
                        "sec_total": round(dt, 3),
                        "ms_per_sample": round(dt / len(X) * 1000, 2),
                        "valid_rate": float(vr),
                        "conv_rate": round(len(lds) / len(X), 3),
                        "LD_mean": round(float(np.mean(lds)), 2) if lds else None,
                        "LD_median": round(float(np.median(lds)), 2) if lds else None})
    smp.cfg["sampler"]["steps"] = steps0
    base = next(r for r in results if r["solver"] == "ddpm")["sec_total"]
    for r in results:
        r["speedup"] = round(base / r["sec_total"], 1)
    json.dump(results, open(f"{OUT}/exp_sampler_speed_{args.tag}.json", "w"), indent=2)
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"-> {OUT}/exp_sampler_speed_{args.tag}.json")


# ---------------- §4.3 六層消融（累進 cumulative ablation）----------------
# 由 sampler.enabled 各層旗標驅動。Stab-2（上下面獨立梯度）恆內建於梯度計算，
# 不可單獨關閉，故以「none = 全關」為起點，之後逐層加回：
#   none            : 全部穩定層停用（僅 CFG + physics gradient 骨架）
#   +Stab1          : 加入自適應有限差分步長
#   +Stab3          : 加入梯度低通 + trust-region
#   +Stab4          : 加入幾何投影（非交叉/厚度/TE 間隙強制）—— 幾何有效率的硬保證
#   +Stab5          : 加入 ramp Ψ
#   +Stab6(full)    : 加入動態對齊閘 ALSc（完整六層）
_ABLATION_STEPS = [
    ("none",          {"stab1": False, "stab3": False, "stab4": False, "stab5": False, "stab6": False}),
    ("+Stab1",        {"stab1": True,  "stab3": False, "stab4": False, "stab5": False, "stab6": False}),
    ("+Stab3",        {"stab1": True,  "stab3": True,  "stab4": False, "stab5": False, "stab6": False}),
    ("+Stab4",        {"stab1": True,  "stab3": True,  "stab4": True,  "stab5": False, "stab6": False}),
    ("+Stab5",        {"stab1": True,  "stab3": True,  "stab4": True,  "stab5": True,  "stab6": False}),
    ("+Stab6(full)",  {"stab1": True,  "stab3": True,  "stab4": True,  "stab5": True,  "stab6": True}),
]


def exp_ablation(cfg, smp, sched, dev, args):
    v = _cond(cfg)
    rows = []
    saved_flags = dict(smp.enabled)   # 跑完還原成命令列指定的狀態
    for name, flags in _ABLATION_STEPS:
        smp.enabled.update(flags)
        X = smp.sample(v, n_samples=args.n, guide=True, seed=cfg["seed"])
        vr = float(np.mean([M.geometry_valid(X[b]) for b in range(len(X))]))
        lds, conv = [], 0
        for b in range(len(X)):
            r = M.evaluate_airfoil(X[b], 10 ** v[0], v[2], want_bl=False)
            if r["converged"]:
                conv += 1
                lds.append(r["LD"])
        rows.append({"config": name,
                     "valid_rate": round(vr, 3),
                     "conv_rate": round(conv / len(X), 3),
                     "LD_mean": round(float(np.mean(lds)), 2) if lds else None,
                     "seed": cfg["seed"]})
    # 還原成跑消融前的狀態（含 --stab6 設定），避免影響同一進程後續實驗
    smp.enabled.clear(); smp.enabled.update(saved_flags)
    json.dump(rows, open(f"{OUT}/exp_ablation.json", "w"), indent=2)
    print(json.dumps(rows, indent=2, ensure_ascii=False))
    print(f"-> {OUT}/exp_ablation.json")
    print("[說明] 累進消融：Stab-4 是幾何有效率的硬保證（移除前後 valid_rate 應跳變）；"
          "Stab-1/3/5/6 主要提升收斂率與 L/D 品質，需在已訓練模型 + NeuralFoil 上才看得出差異。")


# ---------------- §4.4/4.6.4 冷啟動分佈 ----------------
def exp_coldstart(cfg, smp, sched, dev, args):
    v = _cond(cfg)
    if dev == "cuda":
        torch.cuda.synchronize()
    _t0 = time.time()
    X = smp.sample(v, n_samples=args.n, guide=(args.guide == "on"), seed=cfg["seed"])
    if dev == "cuda":
        torch.cuda.synchronize()
    sample_wall = time.time() - _t0
    lds, tcs, hmaxs, regimes, valids = [], [], [], [], []
    per_ld, per_ex = [], []
    for b in range(len(X)):
        r = M.evaluate_airfoil(X[b], 10**v[0], v[2], want_bl=True)
        valids.append(r["valid"])
        per_ld.append(r["LD"] if r["converged"] else None)
        per_ex.append({"CL": round(r["CL"], 4) if r["converged"] else "",
                       "CD": round(r["CD"], 5) if r["converged"] else "",
                       "tc_max": round(r["tc_max"], 4) if r.get("tc_max") is not None else "",
                       "valid": int(bool(r["valid"]))})
        if r["converged"]:
            lds.append(r["LD"]); tcs.append(r["tc_max"])
            mh, reg = M.lsb_classify(r.get("H_upper"))
            hmaxs.append(mh); regimes.append(reg)
    tag = f"coldstart_{args.tag}"
    save_candidates(X, per_ld, tag, extra=per_ex)
    stats = M.distribution_stats(lds)
    stats["valid_rate"] = float(np.mean(valids))
    stats["conv_rate"] = len(lds) / len(X)
    stats["condition"] = {"Re": COND["Re"], "CL_star": COND["CL"], "alpha": COND["alpha"],
                          "stab6": bool(smp.enabled["stab6"]), "n": len(X),
                          "guide": args.guide, "seed": cfg["seed"],
                          "sample_wall_s": round(sample_wall, 3),
                          "norm": dict(NORM_USED)}
    json.dump(stats, open(f"{OUT}/exp_{tag}_stats.json", "w"), indent=2)
    # 圖：L/D 直方圖 + 盒鬚
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].hist(lds, bins=30, color="#4C78A8", edgecolor="white")
    ax[0].set_title(f"Cold-start L/D (n={len(lds)})"); ax[0].set_xlabel("L/D")
    ax[1].boxplot(lds, vert=True); ax[1].set_title("L/D box"); ax[1].set_ylabel("L/D")
    plt.tight_layout(); plt.savefig(f"{OUT}/exp_{tag}.png", dpi=120); plt.close()
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"-> {OUT}/exp_{tag}_stats.json, exp_{tag}.png")


# ---------------- §4.5 熱啟動（SD7037 / S1223）----------------
def _load_ref(name):
    """從 UIUC 原始檔載參考翼型。name 如 'SD7037' / 'S1223'。"""
    cand = [f"data/uiuc_raw/{name.lower()}.dat", f"data/uiuc_raw/{name}.dat"]
    for p in cand:
        if os.path.exists(p):
            return to_surface_matrix(read_uiuc_dat(p), 100)
    return None


def exp_warmstart(cfg, smp, sched, dev, args):
    ref = _load_ref(args.ref)
    if ref is None:
        print(f"[!] 找不到參考翼型 {args.ref}.dat，請確認 data/uiuc_raw/ 內有該檔")
        return
    Re = 10 ** _cond(cfg)[0]; alpha = _cond(cfg)[2]
    base = M.evaluate_airfoil(ref, Re, alpha, want_bl=True)
    v = (_cond(cfg)[0], base["CL"] if base["converged"] else 0.6, alpha)
    rows = [{"case": "reference", "LD": round(base["LD"], 2) if base["converged"] else None,
             "condition": {"Re": Re, "alpha": alpha, "CL_star_used": v[1],
                           "stab6": bool(smp.enabled["stab6"]), "seed": cfg["seed"],
                           "norm": dict(NORM_USED)}}]
    os.makedirs(f"{OUT}/candidates", exist_ok=True)
    save_dat(ref, f"{OUT}/candidates/{args.ref}_reference.dat", f"{args.ref}_reference")
    for mode, adaptive in [("fixed", False), ("adaptive", True)]:
        t0 = smp.warmstart_t0(ref, Re, alpha, adaptive=adaptive)
        xr = torch.tensor(smp.std(ref), dtype=torch.float32, device=dev)[None]
        ab = sched.abar(torch.tensor(t0)).to(dev)
        best = None
        Xall, LDall = [], []
        for s in range(args.n):
            ss = int(np.random.SeedSequence([cfg["seed"], s]).generate_state(1)[0])  # 各 (seed, s) 獨立亂數流
            g = torch.Generator(device=dev); g.manual_seed(ss)
            xinit = ab.sqrt() * xr + (1 - ab).sqrt() * torch.randn(xr.shape, generator=g, device=dev)
            Xw = smp.sample(v, n_samples=1, x_init=xinit, t_start=t0, guide=True, seed=ss)
            r = M.evaluate_airfoil(Xw[0], Re, alpha, want_bl=False)
            Xall.append(Xw[0]); LDall.append(r["LD"] if r["converged"] else None)
            if r["converged"] and (best is None or r["LD"] > best):
                best = r["LD"]
        save_candidates(Xall, LDall, f"warm_{args.ref}_{mode}_{args.tag}")
        dLD = (best - base["LD"]) if (best and base["converged"]) else None
        rows.append({"case": f"{args.ref}-{mode}", "t0": t0,
                     "best_LD": round(best, 2) if best else None,
                     "delta_LD": round(dLD, 2) if dLD else None,
                     "delta_pct": round(dLD / base["LD"] * 100, 1) if dLD else None})
    json.dump(rows, open(f"{OUT}/exp_warmstart_{args.ref}_{args.tag}.json", "w"), indent=2)
    print(json.dumps(rows, indent=2, ensure_ascii=False))
    print(f"-> {OUT}/exp_warmstart_{args.ref}_{args.tag}.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sampler_speed", "ablation", "coldstart",
                                    "warmstart", "all"])
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--ref", default="SD7037")
    ap.add_argument("--re", type=float, default=5.0e4, help="雷諾數（論文 5.0e4）")
    ap.add_argument("--cl", type=float, default=0.80, help="目標升力係數 CL*（論文 0.80）")
    ap.add_argument("--alpha", type=float, default=5.0, help="攻角（論文 5°）")
    ap.add_argument("--stab6", choices=["on", "off"], required=True,
                    help="Stab-6 (ALSc)：§4.6 用 off，§4.7 用 on")
    ap.add_argument("--tag", default=None, help="輸出檔名標籤；預設 stab6on / stab6off")
    ap.add_argument("--seed", type=int, default=None, help="覆寫 config 的 seed（多種子實驗用）")
    ap.add_argument("--out", default=None, help="輸出資料夾（預設 outputs）；多種子實驗用 outputs/seeds/s<seed>")
    ap.add_argument("--gstep", choices=["normalized", "secant"], default=None,
                    help="引導步長規則；預設讀 config sampler.guidance_step（無則 normalized）")
    ap.add_argument("--guide", choices=["on", "off"], default="on",
                    help="coldstart 用：off = 不加物理引導（對照組），其餘穩定化與投影不變")
    args = ap.parse_args()
    global OUT
    if args.out:
        OUT = args.out
    COND.update({"Re": args.re, "CL": args.cl, "alpha": args.alpha})
    args.tag = args.tag or f"stab6{args.stab6}"
    cfg, smp, sched, dev = load(args.config, args.ckpt)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.gstep is not None:
        smp.gstep = args.gstep
    NORM_USED["guidance_step"] = smp.gstep
    smp.enabled["stab6"] = (args.stab6 == "on")
    print(f"[cond] Re={COND['Re']:.0f}  CL*={COND['CL']}  alpha={COND['alpha']}  "
          f"stab6={args.stab6}  tag={args.tag}  seed={cfg['seed']}  guide={args.guide}  gstep={smp.gstep}  out={OUT}")
    tbl = {"sampler_speed": exp_sampler_speed, "ablation": exp_ablation,
           "coldstart": exp_coldstart, "warmstart": exp_warmstart}
    if args.cmd == "all":
        for fn in [exp_sampler_speed, exp_ablation, exp_coldstart]:
            fn(cfg, smp, sched, dev, args)
        for ref in ["SD7037", "S1223"]:
            args.ref = ref; exp_warmstart(cfg, smp, sched, dev, args)
    else:
        tbl[args.cmd](cfg, smp, sched, dev, args)


if __name__ == "__main__":
    main()
