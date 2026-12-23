"""
make_init_from_data.py — 由訓練資料庫建立差分演化的初始族群（對照組：不用擴散模型）
放置位置：scripts/make_init_from_data.py，於專案根目錄執行。

來源：S3 階段的原始翼型（CST 擬合後、未加擾動變體），與擴散模型的訓練資料同源。
兩種模式（輸出格式與擴散樣本的 all_coords.npz 相同，可直接給 baseline_cst_de.py --init）：
  random：隨機抽 n 個有效翼型（不看性能；控制「從資料分佈內出發」）
  best  ：以 NeuralFoil 在設計條件評估全部原始翼型，取可行（|C_L−C_L*|≤0.05）中 L/D 最高的 n 個；
          可行不足 n 個時，以 C_L 最接近目標者補足。此模式的評估次數與耗時另記，用來和擴散取樣成本比較。
用法：
  python scripts/make_init_from_data.py --mode random --seeds 42 1 2 3 4 5
  python scripts/make_init_from_data.py --mode best
  （其他條件加 --re 1e5 --cl 0.8）
輸出：outputs/data_init/<cond><mode>/s<seed>/all_coords.npz（best 模式各種子相同）與 info.json
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.getcwd())
import yaml
from src.geometry import cosine_x
from src import aero
from src.metrics import geometry_valid
from src.stabilization import stab4_project


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["random", "best"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2, 3, 4, 5])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--re", type=float, default=5.0e4)
    ap.add_argument("--cl", type=float, default=0.80)
    ap.add_argument("--config", default="configs/config.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf8"))
    z = np.load(os.path.join(cfg["dataset"]["out_dir"], "s3_cst.npz"), allow_pickle=True)
    X = np.array([stab4_project(Xi, cfg["stabilization"]) for Xi in z["X"]])
    names = np.array(z["names"]) if "names" in z.files else np.arange(len(X)).astype(str)
    ok = np.array([geometry_valid(Xi) for Xi in X])
    X, names = X[ok], names[ok]
    cond = "" if (a.re == 5.0e4 and a.cl == 0.80) else f"Re{a.re:g}_CL{a.cl:g}_"
    root = os.path.join("outputs", "data_init", cond + a.mode)
    info = dict(mode=a.mode, n=a.n, Re=a.re, CL_star=a.cl, n_database=int(len(X)))
    if a.mode == "best":
        xs = cosine_x(X.shape[2]); t0 = time.time()
        R = [aero.evaluate(Xi, xs, a.re, 5.0) for Xi in X]
        info.update(nf_evals=len(X), eval_wall_s=round(time.time() - t0, 2))
        conv = np.array([r["converged"] for r in R])
        cl = np.array([r["CL"] if r["converged"] else np.nan for r in R])
        ld = np.array([r["LD"] if r["converged"] else -np.inf for r in R])
        feas = conv & (np.abs(cl - a.cl) <= 0.05)
        order = list(np.where(feas)[0][np.argsort(-ld[feas])])
        rest = [i for i in np.argsort(np.nan_to_num(np.abs(cl - a.cl), nan=9.0)) if i not in set(order)]
        pick = (order + rest)[:a.n]
        info.update(n_feasible=int(feas.sum()), picked=[str(names[i]) for i in pick],
                    picked_LD=[round(float(ld[i]), 3) for i in pick])
        print(f"[best] 資料庫 {len(X)} 個，可行 {int(feas.sum())} 個；取前 {a.n}，"
              f"L/D {ld[pick[0]]:.2f}–{ld[pick[min(len(pick), int(feas.sum())) - 1]]:.2f}，"
              f"評估耗時 {info['eval_wall_s']} s")
    for s in a.seeds:
        if a.mode == "random":
            pick = np.random.default_rng(s).choice(len(X), size=a.n, replace=False)
        d = os.path.join(root, f"s{s}"); os.makedirs(d, exist_ok=True)
        np.savez(os.path.join(d, "all_coords.npz"), X=X[np.array(pick)], names=names[np.array(pick)])
        json.dump(dict(info, seed=s, picked=[str(names[i]) for i in pick]), open(os.path.join(d, "info.json"), "w"),
                  indent=1, ensure_ascii=False)
    print("->", root)


if __name__ == "__main__":
    main()
