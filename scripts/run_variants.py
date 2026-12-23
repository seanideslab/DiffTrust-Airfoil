"""
run_variants.py — 主條件下的方法變體（可中斷續跑）
放置位置：scripts/run_variants.py，於專案根目錄執行；需先完成 run_conditions.py 主條件（或自動補建資料庫初始族群）。

  A. CMA-ES（族群 50）：初始 隨機 / 擴散 / 資料庫 best
  B. C_L 匹配目標（差分演化，族群 50）：初始 隨機 / 擴散 / 資料庫 best
  C. 擴散先驗懲罰（差分演化，族群 50，λ=20）：初始 隨機 / 擴散；另在 40000 次、隨機初始做 λ = 5、80
  D. 先驗分數診斷：既有各組最佳解與冷啟動前 12 名
  E. XFoil 160 節點：A–C 各組最佳解
用法：
  python scripts/run_variants.py --seeds 42 1 2 3 4 5 --budgets 4020 40000
"""
import argparse, glob, os, subprocess, sys, time

PY = sys.executable
NOGUIDE = os.path.join("outputs", "secant", "s{seed}", "candidates", "coldstart_noguide", "all_coords.npz")
DBEST = os.path.join("outputs", "data_init", "best", "s{seed}", "all_coords.npz")


def sh(cmd, log, done=None):
    if done and os.path.exists(done):
        print("  略過（已完成）:", " ".join(cmd[1:5]), flush=True); return
    print("  執行:", " ".join(cmd[1:]), flush=True)
    log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n"); log.flush()
    t0 = time.time()
    r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    log.write(f"===== exit {r.returncode}, {time.time() - t0:.0f} s\n"); log.flush()
    if r.returncode != 0 or (done and not os.path.exists(done)):
        sys.exit(f"失敗：{' '.join(cmd)}（看 {log.name}）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2, 3, 4, 5])
    ap.add_argument("--budgets", type=int, nargs="+", default=[4020, 40000])
    ap.add_argument("--ckpt", default="checkpoints/phase2_ema.pt")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--skip-xfoil", action="store_true")
    a = ap.parse_args()
    os.makedirs("logs", exist_ok=True)
    log = open(os.path.join("logs", "run_variants.txt"), "a", encoding="utf8")
    seeds = [str(s) for s in a.seeds]
    sh([PY, "scripts/make_init_from_data.py", "--mode", "best", "--seeds", *seeds, "--config", a.config], log,
       os.path.join("outputs", "data_init", "best", f"s{seeds[-1]}", "all_coords.npz"))
    inits = [("", None), ("noguide", NOGUIDE), ("data-best", DBEST)]
    variants = []                                  # (名稱片段, 額外參數, 初始清單, 預算清單)
    variants.append(("cmaes", ["--optimizer", "cmaes"], inits, a.budgets))
    variants.append(("clmatch", ["--objective", "clmatch"], inits, a.budgets))
    variants.append(("prior20", ["--prior-lambda", "20", "--ckpt", a.ckpt], inits[:2], a.budgets))
    for lam in ("5", "80"):
        variants.append((f"prior{lam}", ["--prior-lambda", lam, "--ckpt", a.ckpt], inits[:1], [max(a.budgets)]))
    groups_by_budget = {}
    for frag, extra, ins, budgets in variants:
        for b in budgets:
            for lab, tmpl in ins:
                g = f"b{b}_p50_{frag}" + (f"_init-{lab}" if lab else "")
                groups_by_budget.setdefault(b, []).append(g)
                cmd = [PY, "scripts/baseline_cst_de.py", "--budget", str(b), "--seeds", *seeds, "--pop", "50",
                       "--config", a.config, *extra]
                if tmpl:
                    cmd += ["--init-label", lab, "--init", tmpl]
                sh(cmd, log, os.path.join("outputs", "baseline_de", g, "summary.csv"))
    for b, gs in groups_by_budget.items():
        for frag in ("cmaes", "clmatch", "prior"):
            sel = [g for g in gs if f"_{frag}" in g]
            base = [f"b{b}_p50", f"b{b}_p50_init-noguide", f"b{b}_p50_init-data-best"]
            base = [g for g in base if os.path.isdir(os.path.join("outputs", "baseline_de", g))]
            sh([PY, "scripts/compare_de_init.py", *base, *sel, "--name", f"compare_{frag}_b{b}"], log)
    # D. 先驗分數診斷
    mans = sorted(glob.glob(os.path.join("outputs", "candidates", "baseline_de_b*", "manifest.json")))
    mans = [m for m in mans if "Re" not in os.path.basename(os.path.dirname(m))]
    cman = os.path.join("outputs", "secant", "s42", "manifest_cold.json")
    sh([PY, "scripts/make_manifest.py", "--cand", os.path.join("outputs", "secant", "s42", "candidates"),
        "--top", "12", "--groups", "coldstart_stab6off", "--no-ref", "--out", cman], log)
    sh([PY, "scripts/prior_diagnostic.py", "--ckpt", a.ckpt, "--config", a.config, "--out", os.path.join("outputs", "prior_diag.csv"),
        "--manifest", cman, *mans], log, os.path.join("outputs", "prior_diag.csv"))
    # E. XFoil
    if not a.skip_xfoil:
        for b, gs in groups_by_budget.items():
            ms = [os.path.join("outputs", "candidates", f"baseline_de_{g}", "manifest.json") for g in gs]
            xargs = ["--nodes", "160", "--tag", f"variants_b{b}", "--manifest", *ms]
            sh([PY, "outputs/xfoil_seq.py", "run", *xargs], log)
            sh([PY, "outputs/xfoil_seq.py", "tables", *xargs], log)
    log.close()
    print("完成。")


if __name__ == "__main__":
    main()
