"""
資料集六階段 pipeline（0729 稿 §2.2）。可整段跑，也可用 --stage 單跑。
每階段產出存檔 + 印統計，供老師遠端核對。

用法：
  python -m src.dataset_pipeline --config configs/config.yaml --stage all
  python -m src.dataset_pipeline --config configs/config.yaml --stage 3

產出（data/processed/）：
  s1_valid.npz, s3_cst.npz, s4_augmented.npz, s5_labeled.npz,
  dataset.npz（最終）, dataset_stats.json
"""
from __future__ import annotations
import argparse, glob, json, os
import numpy as np
import yaml

from .geometry import (read_uiuc_dat, to_surface_matrix, cosine_x,
                       cst_fit_matrix, cst_to_matrix, geom_metrics)
from . import aero


def _load_cfg(p):
    with open(p) as f:
        return yaml.safe_load(f)


def _rng(cfg):
    return np.random.default_rng(cfg["seed"])


def _save(path, **arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **arrays)
    print(f"  -> saved {path}")


# =====================================================================
def stage1(cfg):
    """幾何篩選：讀 UIUC、重取樣、移除畸形。"""
    d = cfg["dataset"]; N = d["N"]
    files = sorted(glob.glob(os.path.join(d["uiuc_dir"], "*.dat")))
    print(f"[S1] UIUC files found: {len(files)}")
    mats, names = [], []
    for fp in files:
        coords = read_uiuc_dat(fp)
        X = to_surface_matrix(coords, N)
        if X is None:
            continue
        m = geom_metrics(X)
        # 畸形判定：上下表面交叉。只看內部點——前緣上下表面本就交於一點
        # （厚度=0），不代表交叉；用小負容忍吸收浮點與前緣鄰點誤差。
        if m["min_interior_thickness"] < -1e-6:   # 內部真正交叉才剔除
            continue
        # 翼型須有實質厚度（排除退化成一條線者）
        if m["tc_max"] < 0.01:
            continue
        mats.append(X); names.append(os.path.basename(fp))
    X = np.array(mats)
    print(f"[S1] valid geometries: {len(mats)} / {len(files)}")
    _save(os.path.join(d["out_dir"], "s1_valid.npz"),
          X=X, names=np.array(names))
    return len(mats)


def stage2(cfg):
    """物理預篩：NeuralFoil 任一 Re×α 達 L/D>=20。"""
    d = cfg["dataset"]; N = d["N"]; xs = cosine_x(N)
    data = np.load(os.path.join(d["out_dir"], "s1_valid.npz"), allow_pickle=True)
    X, names = data["X"], data["names"]
    keep_X, keep_n = [], []
    for i in range(len(X)):
        best = aero.best_ld_over_grid(
            X[i], xs, d["s2_re_range"], d["s2_alpha_range_deg"])
        if best >= d["s2_ld_min"]:
            keep_X.append(X[i]); keep_n.append(names[i])
        if (i + 1) % 100 == 0:
            print(f"[S2] {i+1}/{len(X)} screened, kept {len(keep_X)}")
    print(f"[S2] physically viable: {len(keep_X)} / {len(X)}")
    _save(os.path.join(d["out_dir"], "s2_viable.npz"),
          X=np.array(keep_X), names=np.array(keep_n))
    return len(keep_X)


def stage3(cfg):
    """CST 擬合：重建誤差>0.01c 淘汰。存 CST 係數。"""
    d = cfg["dataset"]; N = d["N"]; nc = d["cst_nc"]
    data = np.load(os.path.join(d["out_dir"], "s2_viable.npz"), allow_pickle=True)
    X, names = data["X"], data["names"]
    Wu, Wl, Xs_, keep_n = [], [], [], []
    for i in range(len(X)):
        (w_u, w_l), Xr, err = cst_fit_matrix(X[i], N, nc)
        if err <= d["cst_recon_err_max"]:
            Wu.append(w_u); Wl.append(w_l); Xs_.append(Xr); keep_n.append(names[i])
    print(f"[S3] CST-smooth profiles: {len(Xs_)} / {len(X)}")
    _save(os.path.join(d["out_dir"], "s3_cst.npz"),
          X=np.array(Xs_), Wu=np.array(Wu), Wl=np.array(Wl), names=np.array(keep_n))
    return len(Xs_)


def stage4(cfg):
    """擴增：每翼型 CST 係數加高斯擾動產生 25 變體，保留 base。"""
    d = cfg["dataset"]; N = d["N"]
    rng = _rng(cfg)
    data = np.load(os.path.join(d["out_dir"], "s3_cst.npz"), allow_pickle=True)
    Wu, Wl, names = data["Wu"], data["Wl"], data["names"]
    out_X, out_src = [], []
    for i in range(len(Wu)):
        if d["keep_base"]:
            out_X.append(cst_to_matrix(Wu[i], Wl[i], N)); out_src.append(f"{names[i]}#base")
        for k in range(d["aug_variants"]):
            wu = Wu[i] + rng.normal(0, d["aug_sigma"], size=Wu[i].shape)
            wl = Wl[i] + rng.normal(0, d["aug_sigma"], size=Wl[i].shape)
            out_X.append(cst_to_matrix(wu, wl, N)); out_src.append(f"{names[i]}#v{k}")
    print(f"[S4] augmented candidates: {len(out_X)} (base {len(Wu)} × {d['aug_variants']}+base)")
    _save(os.path.join(d["out_dir"], "s4_augmented.npz"),
          X=np.array(out_X), src=np.array(out_src))
    return len(out_X)


def stage5(cfg):
    """標註：NeuralFoil 算 CL/CD/CM；每樣本 Re log-uniform 抽。"""
    d = cfg["dataset"]; N = d["N"]; xs = cosine_x(N)
    rng = _rng(cfg)
    data = np.load(os.path.join(d["out_dir"], "s4_augmented.npz"), allow_pickle=True)
    X, src = data["X"], data["src"]
    lo, hi = np.log10(d["label_re_range"][0]), np.log10(d["label_re_range"][1])
    rows = []
    for i in range(len(X)):
        Re = 10 ** rng.uniform(lo, hi)
        r = aero.evaluate(X[i], xs, Re, d["label_alpha_deg"])
        rows.append((Re, r["CL"], r["CD"], r["CM"], r["LD"], r["converged"]))
        if (i + 1) % 2000 == 0:
            print(f"[S5] labeled {i+1}/{len(X)}")
    rows = np.array(rows, dtype=float)
    _save(os.path.join(d["out_dir"], "s5_labeled.npz"),
          X=X, src=src, Re=rows[:, 0], CL=rows[:, 1], CD=rows[:, 2],
          CM=rows[:, 3], LD=rows[:, 4], converged=rows[:, 5])
    return len(X)


def stage6(cfg):
    """品質過濾：移除不收斂 / CL<0 / L/D<5。計算 μ_d,σ_d 並回填 config。"""
    d = cfg["dataset"]; N = d["N"]
    data = np.load(os.path.join(d["out_dir"], "s5_labeled.npz"), allow_pickle=True)
    X = data["X"]
    keep = (data["converged"] > 0.5) & (data["CL"] >= 0) & (data["LD"] >= d["s6_ld_min"])
    Xf = X[keep]
    mu_d = float(np.mean(Xf)); sigma_d = float(np.std(Xf))
    print(f"[S6] final dataset: {keep.sum()} / {len(X)}")
    print(f"[S6] mu_d={mu_d:.6f}  sigma_d={sigma_d:.6f}")
    v = np.column_stack([np.log10(data["Re"][keep]), data["CL"][keep],
                         np.full(keep.sum(), d["label_alpha_deg"])])
    # 條件正規化範圍（供 train/sampler 一致地把 v 映到 0–1；避免訓練吃正規化、
    # 取樣吃原始量的錯配）。v = [log10(Re), CL*, alpha_deg]
    v_min = v.min(axis=0).astype(float)
    v_max = v.max(axis=0).astype(float)
    print(f"[S6] v_min={v_min}  v_max={v_max}")
    _save(os.path.join(d["out_dir"], "dataset.npz"),
          X=Xf, v=v, Re=data["Re"][keep], CL=data["CL"][keep],
          CD=data["CD"][keep], CM=data["CM"][keep], LD=data["LD"][keep],
          src=data["src"][keep], mu_d=mu_d, sigma_d=sigma_d,
          v_min=v_min, v_max=v_max)
    # 寫統計 json
    stats = {
        "final_samples": int(keep.sum()),
        "mu_d": mu_d, "sigma_d": sigma_d,
        "LD_mean": float(np.mean(data["LD"][keep])),
        "LD_median": float(np.median(data["LD"][keep])),
        "tc_mean": float(np.mean(Xf[:, 0] - Xf[:, 1])),
    }
    with open(os.path.join(d["out_dir"], "dataset_stats.json"), "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"  -> saved dataset_stats.json")
    print("[!] 請把 mu_d / sigma_d 回填 config.yaml 的 dataset 區段")
    return int(keep.sum())


STAGES = {1: stage1, 2: stage2, 3: stage3, 4: stage4, 5: stage5, 6: stage6}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", default="all")
    args = ap.parse_args()
    cfg = _load_cfg(args.config)
    if args.stage == "all":
        for s in range(1, 7):
            STAGES[s](cfg)
    else:
        STAGES[int(args.stage)](cfg)


if __name__ == "__main__":
    main()
