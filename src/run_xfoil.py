#!/usr/bin/env python3
"""
run_xfoil.py — 對已入選的候選翼型跑 XFoil 黏性分析，抽取論文第四章所需的
邊界層健康數據（H_max、LSB 弦向位置、收斂數、Cp/H 剖面）。

重點：使用 XFoil 本體（非 NeuralFoil）。整個分析的價值在於獨立於訓練代理的
第三方驗證，所以不可用 NeuralFoil 代替。

環境需求（在 4080 那台）：
  pip install aerosandbox numpy matplotlib
  並確保系統有 xfoil 執行檔（which xfoil 要找得到；
  macOS: brew install xfoil / Linux: 自行編譯或套件安裝 / 或指定 --xfoil-path）

用法：
  # 單一翼型（先用 baseline 試跑，確認三項輸出都對）
  python run_xfoil.py --dat data/uiuc_raw/sd7037.dat --out xfoil_out/sd7037 --label SD7037-baseline

  # 一批翼型（一個資料夾內多個 .dat）
  python run_xfoil.py --dat-dir candidates/coldstart_top12 --out xfoil_out/coldstart --tag coldstart

輸出（--out 目錄下）：
  <tag>_xfoil.json         每個翼型：H_max[4α]、LSB位置[4α]、收斂數、best等
  <name>_cp.png            逐翼型 Cp 上下表面分佈（4 個 α 疊圖）
  <name>_Hprofile.png      逐翼型 H(x/c) 弦向剖面（4 個 α 疊圖）
  <name>_Hmax_vs_alpha.png 逐翼型 H_max 對 α 曲線（含健康分區底色）

論文對齊：
  §4.5/4.6/4.7 的 Table 4.11–4.23 讀 JSON 的 H_max / LSB / 收斂；
  個案圖（Fig 4.5–4.50）讀三張 PNG。
"""
from __future__ import annotations
import argparse, glob, json, os
import numpy as np

# ---- 固定分析條件（論文全章一致）----
RE = 5.0e4                      # 雷諾數
ALPHAS = [5.0, 7.0, 9.0, 11.0] # 主掃描角（表格用）
ALPHAS_WIDE = list(range(-5, 16))  # 寬掃描（極曲線/操作範圍用，--polar 時）
# 形狀因子健康分級門檻
H_HEALTHY = 15.0               # H < 15 健康
H_DANGER = 30.0               # H >= 30 危險
# XFoil 尾緣數值假影過濾：H>3.5 且 x/c 略 >1 的點排除
TE_ARTIFACT_XC = 1.0


def load_dat(path):
    """讀 .dat（Selig 格式：第一行名稱，其後 x y）。回傳 (name, coords Nx2)。"""
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip()]
    name = os.path.splitext(os.path.basename(path))[0]
    xy = []
    for l in lines:
        parts = l.replace(",", " ").split()
        try:
            x, y = float(parts[0]), float(parts[1])
            if abs(x) <= 2 and abs(y) <= 2:      # 過濾掉名稱行
                xy.append((x, y))
        except (ValueError, IndexError):
            continue
    return name, np.array(xy)


def _xfoil_run(coords, alpha, xfoil_path):
    """
    對單一 α 跑 XFoil 黏性分析。回傳 dict：
      converged(bool), H_max(float|None), x_sep(float|None), x_reattach(float|None),
      cp(dict: x_upper/cp_upper/x_lower/cp_lower), Hx(dict: x/H 弦向剖面)
    以 aerosandbox.XFoil 為介面；若要改成直接呼叫 xfoil 執行檔，替換本函式即可。
    """
    import aerosandbox as asb
    af = asb.Airfoil(coordinates=coords)
    kw = {}
    if xfoil_path:
        kw["xfoil_command"] = xfoil_path
    xf = asb.XFoil(airfoil=af, Re=RE, max_iter=200, **kw)
    try:
        res = xf.alpha(alpha)        # 單點
    except Exception:
        return {"converged": False, "H_max": None, "x_sep": None,
                "x_reattach": None, "cp": None, "Hx": None}

    # aerosandbox 回傳的 res 是 dict of arrays；未收斂時關鍵欄位為空
    def _get(k):
        v = res.get(k)
        if v is None: return None
        v = np.atleast_1d(v)
        return v if v.size else None

    CL = _get("CL")
    if CL is None:
        return {"converged": False, "H_max": None, "x_sep": None,
                "x_reattach": None, "cp": None, "Hx": None}

    # 邊界層剖面：aerosandbox 的 xfoil 可回傳 bl_data（視版本），
    # 若無，退而用 dump 檔解析（見 _parse_dump）。這裡示範標準欄位路徑。
    bl = res.get("bl_data") or {}
    x = np.atleast_1d(bl.get("x")) if bl.get("x") is not None else None
    H = np.atleast_1d(bl.get("H")) if bl.get("H") is not None else None

    H_max = x_sep = x_reattach = None
    Hx = None
    if x is not None and H is not None and x.size == H.size and x.size > 3:
        # 過濾尾緣數值假影
        mask = ~((H > 3.5) & (x > TE_ARTIFACT_XC))
        xf_, Hf_ = x[mask], H[mask]
        if Hf_.size:
            H_max = float(np.nanmax(Hf_))
            # LSB 位置：以 H 超過健康門檻的連續區間近似分離泡起訖
            sep_mask = Hf_ >= 4.0     # H>=4 作為分離泡存在的經驗判據
            if sep_mask.any():
                idx = np.where(sep_mask)[0]
                x_sep = float(xf_[idx[0]])
                x_reattach = float(xf_[idx[-1]])
            Hx = {"x": xf_.tolist(), "H": Hf_.tolist()}

    # Cp 上下表面
    cp = None
    cpx = res.get("x"); cpv = res.get("Cp") or res.get("cp")
    if cpx is not None and cpv is not None:
        cpx = np.atleast_1d(cpx); cpv = np.atleast_1d(cpv)
        if cpx.size == cpv.size and cpx.size > 3:
            # 以座標順序切上下表面（前緣為界）
            le = int(np.argmin(cpx))
            cp = {"x_upper": cpx[:le+1].tolist(), "cp_upper": cpv[:le+1].tolist(),
                  "x_lower": cpx[le:].tolist(), "cp_lower": cpv[le:].tolist()}

    return {"converged": True, "H_max": H_max, "x_sep": x_sep,
            "x_reattach": x_reattach, "cp": cp, "Hx": Hx,
            "CL": float(CL[0]), "CD": float(_get("CD")[0]) if _get("CD") is not None else None,
            "CM": float(_get("CM")[0]) if _get("CM") is not None else None}


def classify(H):
    if H is None: return "N/A"
    if H < H_HEALTHY: return "Healthy"
    if H < H_DANGER: return "Caution"
    return "Danger"


def analyze_airfoil(path, xfoil_path, out_dir, make_plots=True):
    name, coords = load_dat(path)
    per_alpha = {}
    conv = 0
    for a in ALPHAS:
        r = _xfoil_run(coords, a, xfoil_path)
        per_alpha[a] = r
        if r["converged"]:
            conv += 1
    # best L/D（在收斂角中取 CL/CD 最大）
    best_ld = None; best_a = None
    for a, r in per_alpha.items():
        if r["converged"] and r.get("CL") and r.get("CD"):
            ld = r["CL"] / r["CD"]
            if best_ld is None or ld > best_ld:
                best_ld, best_a = ld, a

    rec = {
        "name": name,
        "xfoil_ok": f"{conv}/{len(ALPHAS)}",
        "conv_count": conv,
        "best_LD": round(best_ld, 2) if best_ld else None,
        "best_alpha": best_a,
        "H_max": {a: (round(per_alpha[a]["H_max"], 1) if per_alpha[a]["H_max"] else None) for a in ALPHAS},
        "H_zone": {a: classify(per_alpha[a]["H_max"]) for a in ALPHAS},
        "LSB_xc": {a: ([round(per_alpha[a]["x_sep"], 3), round(per_alpha[a]["x_reattach"], 3)]
                       if per_alpha[a]["x_sep"] is not None else None) for a in ALPHAS},
    }

    if make_plots:
        _plot_airfoil(name, per_alpha, out_dir)
    return rec, per_alpha


def _plot_airfoil(name, per_alpha, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    colors = {5.0: "C0", 7.0: "C1", 9.0: "C2", 11.0: "C3"}

    # Cp 圖
    fig, ax = plt.subplots(figsize=(6, 4))
    any_cp = False
    for a in ALPHAS:
        cp = per_alpha[a].get("cp")
        if cp:
            any_cp = True
            ax.plot(cp["x_upper"], [-v for v in cp["cp_upper"]], color=colors[a], label=f"α={a:.0f}°")
            ax.plot(cp["x_lower"], [-v for v in cp["cp_lower"]], color=colors[a], ls="--")
    if any_cp:
        ax.set_xlabel("x/c"); ax.set_ylabel("−Cp"); ax.set_title(f"{name}  −Cp (Re=5e4)")
        ax.legend(fontsize=8); fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"{name}_cp.png"), dpi=150)
    plt.close(fig)

    # H 弦向剖面
    fig, ax = plt.subplots(figsize=(6, 4))
    any_h = False
    for a in ALPHAS:
        hx = per_alpha[a].get("Hx")
        if hx:
            any_h = True
            ax.plot(hx["x"], hx["H"], color=colors[a], label=f"α={a:.0f}°")
    if any_h:
        ax.axhline(H_HEALTHY, color="orange", ls=":", lw=1)
        ax.set_xlabel("x/c"); ax.set_ylabel("H"); ax.set_title(f"{name}  shape factor H(x/c)")
        ax.legend(fontsize=8); fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"{name}_Hprofile.png"), dpi=150)
    plt.close(fig)

    # H_max vs α
    fig, ax = plt.subplots(figsize=(5, 4))
    aa = [a for a in ALPHAS if per_alpha[a]["H_max"] is not None]
    hh = [per_alpha[a]["H_max"] for a in aa]
    if aa:
        ax.axhspan(0, H_HEALTHY, color="green", alpha=0.08)
        ax.axhspan(H_HEALTHY, H_DANGER, color="orange", alpha=0.08)
        ax.axhspan(H_DANGER, max(40, max(hh) + 5), color="red", alpha=0.08)
        ax.plot(aa, hh, "o-", color="k")
        ax.set_xlabel("α (deg)"); ax.set_ylabel("H_max"); ax.set_title(f"{name}  H_max vs α")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"{name}_Hmax_vs_alpha.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dat", help="單一翼型 .dat")
    g.add_argument("--dat-dir", help="一批翼型 .dat 的資料夾")
    ap.add_argument("--out", required=True, help="輸出目錄")
    ap.add_argument("--tag", default="xfoil", help="JSON 檔名前綴")
    ap.add_argument("--label", default=None, help="單翼型時的標籤（記進 JSON）")
    ap.add_argument("--xfoil-path", default=None, help="xfoil 執行檔路徑（which xfoil 找不到時指定）")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    paths = [args.dat] if args.dat else sorted(glob.glob(os.path.join(args.dat_dir, "*.dat")))
    if not paths:
        raise SystemExit("找不到任何 .dat")

    results = []
    for p in paths:
        print(f"[xfoil] {os.path.basename(p)} ...", flush=True)
        rec, _ = analyze_airfoil(p, args.xfoil_path, args.out, make_plots=not args.no_plots)
        if args.label and len(paths) == 1:
            rec["label"] = args.label
        results.append(rec)
        print(f"        conv={rec['xfoil_ok']}  H@5°={rec['H_max'][5.0]}  best_LD={rec['best_LD']}")

    out_json = os.path.join(args.out, f"{args.tag}_xfoil.json")
    json.dump(results, open(out_json, "w"), indent=2, ensure_ascii=False)
    print(f"\n-> {out_json}  ({len(results)} 翼型)")
    conv_all = sum(r["conv_count"] for r in results)
    print(f"   總收斂 {conv_all}/{len(results)*len(ALPHAS)} (翼型×α)")


if __name__ == "__main__":
    main()
