"""
prior_diagnostic.py — 計算各候選翼型的擴散先驗分數（去噪誤差），檢查它能否預警代理模型被鑽漏洞
放置位置：scripts/prior_diagnostic.py，於專案根目錄執行（需 GPU 較快）。

用法：
  python scripts/prior_diagnostic.py --out outputs/prior_diag.csv --manifest <manifest.json ...>
  manifest 內的 .dat 須為本專案輸出格式（cosine 網格、上下表面各 N 點）；參考翼型自動略過。
輸出 CSV：name, group, prior_score, tau（200 個資料庫翼型的 p95）
"""
import argparse, csv, json, os, sys
import numpy as np

sys.path.insert(0, os.getcwd())
import yaml
from src.prior_score import PriorScore
from src.stabilization import stab4_project


def load_project_dat(p, N=100):
    d = np.loadtxt(p, skiprows=1)
    if len(d) != 2 * N - 1:
        return None
    return np.vstack([d[:N, 1][::-1], d[N - 1:, 1]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--ckpt", default="checkpoints/phase2_ema.pt")
    ap.add_argument("--re", type=float, default=5.0e4)
    ap.add_argument("--cl", type=float, default=0.80)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf8"))
    sc = PriorScore(a.config, a.ckpt, a.re, a.cl, 5.0)
    z = np.load(os.path.join(cfg["dataset"]["out_dir"], "s3_cst.npz"), allow_pickle=True)
    idx = np.random.default_rng(0).choice(len(z["X"]), size=min(200, len(z["X"])), replace=False)
    ref = [sc(stab4_project(z["X"][i], cfg["stabilization"])) for i in idx]
    tau = float(np.percentile(ref, 95))
    rows = [dict(name=f"database_{i}", group="database", prior_score=r, tau=tau) for i, r in zip(idx, ref)]
    for m in a.manifest:
        for name, it in json.load(open(m, encoding="utf8")).items():
            X = load_project_dat(it["file"])
            if X is None:
                continue
            rows.append(dict(name=name, group=it["group"], prior_score=sc(X), tau=tau))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["name", "group", "prior_score", "tau"]); w.writeheader(); w.writerows(rows)
    by = {}
    for r in rows:
        by.setdefault(r["group"], []).append(r["prior_score"])
    for g, v in by.items():
        print(f"{g:45s} n={len(v):3d} 中位數 {np.median(v):.4g}  超過 τ 比例 {np.mean(np.array(v) > tau):.2f}")
    print(f"τ = {tau:.4g} -> {a.out}")


if __name__ == "__main__":
    main()
