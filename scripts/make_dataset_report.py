"""
資料集驗收報告：產生老師遠端核對用的三個產物
  1) dataset_stats.json（已由 stage6 產生，這裡印出摘要）
  2) LD 分佈直方圖
  3) 隨機 12 個翼型幾何圖

用法：python scripts/make_dataset_report.py --config configs/config.yaml
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.geometry import cosine_x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    d = cfg["dataset"]; N = d["N"]; xs = cosine_x(N)
    out = d["out_dir"]

    data = np.load(os.path.join(out, "dataset.npz"), allow_pickle=True)
    X, LD = data["X"], data["LD"]
    print("== dataset_stats.json ==")
    print(json.dumps(json.load(open(os.path.join(out, "dataset_stats.json"))),
                     indent=2, ensure_ascii=False))

    # 2) LD 直方圖
    plt.figure(figsize=(6, 4))
    plt.hist(LD, bins=60, color="#4C78A8", edgecolor="white")
    plt.xlabel("L/D"); plt.ylabel("count"); plt.title(f"L/D distribution (n={len(LD)})")
    plt.tight_layout(); plt.savefig(os.path.join(out, "report_ld_hist.png"), dpi=120)
    plt.close()

    # 3) 隨機 12 翼型
    rng = np.random.default_rng(cfg["seed"])
    idx = rng.choice(len(X), size=min(12, len(X)), replace=False)
    fig, axes = plt.subplots(3, 4, figsize=(12, 6))
    for ax, i in zip(axes.ravel(), idx):
        ax.plot(xs, X[i, 0], "-", lw=1); ax.plot(xs, X[i, 1], "-", lw=1)
        ax.fill_between(xs, X[i, 1], X[i, 0], alpha=0.15)
        ax.set_aspect("equal"); ax.set_title(f"#{i} L/D={LD[i]:.1f}", fontsize=8)
        ax.axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(out, "report_airfoils12.png"), dpi=120)
    plt.close()
    print(f"\n-> report_ld_hist.png / report_airfoils12.png 已存於 {out}")


if __name__ == "__main__":
    main()
