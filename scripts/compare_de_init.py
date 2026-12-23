"""
compare_de_init.py — 比較不同初始族群的差分演化收斂（隨機 LHS vs 擴散模型樣本）
放置位置：scripts/compare_de_init.py，於專案根目錄執行。

用法：
  python scripts/compare_de_init.py b4020_p50 b4020_p50_init-noguide b4020_p50_init-guided b4020 b40000
輸出：outputs/baseline_de/compare/
  compare_table.csv  各組：最終 L/D、指定評估次數時的最佳 L/D、達到門檻所需評估次數（平均 ± 標準差）
  compare_curves.png 最佳可行 L/D 對 NeuralFoil 評估次數（各種子平均，陰影為最小–最大）
"""
import csv, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join("outputs", "baseline_de")
CHECK = [50, 250, 500, 1000, 2000, 4020, 10000, 40000]
THRESH = [30.0, 35.0, 38.0]


def curve(path, grid):
    h = [(int(r["evals"]), float(r["best_feasible_LD"])) for r in csv.DictReader(open(path))
         if r["best_feasible_LD"] not in ("", "None")]
    h.sort()
    out = np.full(len(grid), np.nan)
    for i, g in enumerate(grid):
        v = [ld for e, ld in h if e <= g]
        if v:
            out[i] = max(v)
    return out, h


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="+")
    ap.add_argument("--name", default="compare", help="輸出子資料夾名稱（預設 compare）")
    args = ap.parse_args()
    groups = args.groups
    od = os.path.join(ROOT, args.name); os.makedirs(od, exist_ok=True)
    rows = []
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for g in groups:
        seeds = sorted(d for d in os.listdir(os.path.join(ROOT, g)) if d.startswith("s") and
                       os.path.isdir(os.path.join(ROOT, g, d)))
        S = [json.load(open(os.path.join(ROOT, g, s, "summary.json"))) for s in seeds]
        budget = S[0]["budget"]
        grid = np.unique(np.r_[np.arange(10, budget + 1, 10), budget])
        C, H = zip(*[curve(os.path.join(ROOT, g, s, "history.csv"), grid) for s in seeds])
        C = np.array(C)
        r = dict(group=g, n_seeds=len(seeds), budget=budget,
                 final_LD_mean=float(np.mean([x["LD"] for x in S if x["feasible"]])),
                 final_LD_sd=float(np.std([x["LD"] for x in S if x["feasible"]], ddof=1)) if len(S) > 1 else None,
                 wall_s_mean=float(np.mean([x["wall_s"] for x in S])))
        for c in CHECK:
            if c <= budget:
                j = np.searchsorted(grid, c, side="right") - 1
                v = C[:, j]
                r[f"LD_at_{c}"] = float(np.nanmean(v)) if np.any(np.isfinite(v)) else None
        for t in THRESH:
            reach = []
            for h in H:
                e = next((e for e, ld in h if ld >= t), None)
                reach.append(e)
            got = [e for e in reach if e is not None]
            r[f"evals_to_{t:g}_mean"] = float(np.mean(got)) if got else None
            r[f"reached_{t:g}"] = f"{len(got)}/{len(reach)}"
        rows.append(r)
        m = np.nanmean(C, axis=0)
        ax.plot(grid, m, label=f"{g} (n={len(seeds)})")
        ax.fill_between(grid, np.nanmin(C, axis=0), np.nanmax(C, axis=0), alpha=0.15)
    ax.set_xscale("log"); ax.set_xlabel("NeuralFoil evaluations"); ax.set_ylabel("best feasible L/D")
    ax.grid(alpha=0.3); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(os.path.join(od, "compare_curves.png"), dpi=150)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(od, "compare_table.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r["group"], {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items() if k != "group"})
    print("->", od)


if __name__ == "__main__":
    main()
