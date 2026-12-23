"""
run_conditions.py — 擴散初始化 vs 資料庫初始化 vs 隨機初始化，逐一設計條件執行（可中斷續跑）
放置位置：scripts/run_conditions.py，於專案根目錄執行。

每個條件 (Re, C_L*) 依序：
  1. 擴散取樣（每個種子）：有引導冷啟動（secant）＋無引導冷啟動      -> <diff_root>/s<seed>/
  2. 資料庫初始族群：best（依 NeuralFoil 篩選）、random                 -> outputs/data_init/
  3. 差分演化（族群 50，每個預算）：隨機、擴散（無引導）、資料庫 best、資料庫 random
  4. 收斂比較表與圖                                                   -> outputs/baseline_de/compare_<cond>_b<budget>/
  5. XFoil 160 節點：四組最佳化最佳解＋第一個種子的有引導冷啟動前 12 名 -> outputs/xfoil_seq_N160_cond_<cond>_b<budget>/
用法：
  # 其他設計條件
  python scripts/run_conditions.py --conds 2e4:0.8 1e5:0.8 5e4:0.6 5e4:1.0 --seeds 42 1 2 --budgets 4020
  # 主條件（擴散樣本已在 outputs/secant）
  python scripts/run_conditions.py --conds 5e4:0.8 --seeds 42 1 2 3 4 5 --budgets 4020 40000 --diff-root outputs/secant --skip-diffusion
"""
import argparse, glob, os, subprocess, sys, time

PY = sys.executable


def sh(cmd, log, done=None):
    if done and os.path.exists(done):
        print("  略過（已完成）:", " ".join(cmd[1:4]), flush=True); return
    print("  執行:", " ".join(cmd[1:]), flush=True)
    log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n"); log.flush()
    t0 = time.time()
    r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    log.write(f"===== exit {r.returncode}, {time.time() - t0:.0f} s\n"); log.flush()
    if r.returncode != 0 or (done and not os.path.exists(done)):
        sys.exit(f"失敗：{' '.join(cmd)}（看 {log.name}）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", nargs="+", required=True, help="Re:CL，例如 2e4:0.8")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2])
    ap.add_argument("--budgets", type=int, nargs="+", default=[4020])
    ap.add_argument("--ckpt", default="checkpoints/phase2_ema.pt")
    ap.add_argument("--diff-root", default=None, help="擴散樣本根目錄（預設 outputs/cond/<cond>）")
    ap.add_argument("--skip-diffusion", action="store_true", help="擴散樣本已存在時不重跑取樣")
    ap.add_argument("--skip-xfoil", action="store_true")
    a = ap.parse_args()
    os.makedirs("logs", exist_ok=True)
    for c in a.conds:
        re_, cl = map(float, c.split(":"))
        main_cond = (re_ == 5.0e4 and cl == 0.80)
        ctag = "" if main_cond else f"Re{re_:g}_CL{cl:g}_"
        cname = ctag.rstrip("_") or "main"
        droot = a.diff_root or os.path.join("outputs", "cond", cname)
        log = open(os.path.join("logs", f"run_conditions_{cname}.txt"), "a", encoding="utf8")
        print(f"== 條件 {cname}（Re={re_:g}, C_L*={cl:g}）", flush=True)
        cargs = ["--re", f"{re_:g}", "--cl", f"{cl:g}"]
        # 1. 擴散取樣
        if not a.skip_diffusion:
            for s in a.seeds:
                out = os.path.join(droot, f"s{s}")
                base = [PY, "scripts/run_experiments.py", "coldstart", "--stab6", "off", "--seed", str(s),
                        "--out", out, "--ckpt", a.ckpt, *cargs]
                sh(base + ["--gstep", "secant"], log, os.path.join(out, "exp_coldstart_stab6off_stats.json"))
                sh(base + ["--guide", "off", "--tag", "noguide"], log,
                   os.path.join(out, "exp_coldstart_noguide_stats.json"))
        # 2. 資料庫初始族群
        for m in ("best", "random"):
            sh([PY, "scripts/make_init_from_data.py", "--mode", m, "--seeds", *map(str, a.seeds), *cargs], log,
               os.path.join("outputs", "data_init", ctag + m, f"s{a.seeds[-1]}", "all_coords.npz"))
        # 3. 差分演化
        inits = [("", None),
                 ("noguide", os.path.join(droot, "s{seed}", "candidates", "coldstart_noguide", "all_coords.npz")),
                 ("data-best", os.path.join("outputs", "data_init", ctag + "best", "s{seed}", "all_coords.npz")),
                 ("data-random", os.path.join("outputs", "data_init", ctag + "random", "s{seed}", "all_coords.npz"))]
        for b in a.budgets:
            groups = []
            for lab, tmpl in inits:
                g = f"{ctag}b{b}_p50" + (f"_init-{lab}" if lab else "")
                groups.append(g)
                cmd = [PY, "scripts/baseline_cst_de.py", "--budget", str(b), "--seeds", *map(str, a.seeds),
                       "--pop", "50", *cargs]
                if tmpl:
                    cmd += ["--init-label", lab, "--init", tmpl]
                sh(cmd, log, os.path.join("outputs", "baseline_de", g, "summary.csv"))
            # 4. 比較
            sh([PY, "scripts/compare_de_init.py", *groups, "--name", f"compare_{cname}_b{b}"], log)
            # 5. XFoil
            if a.skip_xfoil:
                continue
            mans = [os.path.join("outputs", "candidates", f"baseline_de_{g}", "manifest.json") for g in groups]
            s0 = a.seeds[0]
            cman = os.path.join(droot, f"s{s0}", "manifest_cold.json")
            sh([PY, "scripts/make_manifest.py", "--cand", os.path.join(droot, f"s{s0}", "candidates"),
                "--top", "12", "--groups", "coldstart_stab6off", "--no-ref", "--out", cman], log)
            tag = f"cond_{cname}_b{b}"
            xargs = ["--nodes", "160", "--tag", tag, "--re", f"{re_:g}", "--manifest", *mans, cman]
            sh([PY, "outputs/xfoil_seq.py", "run", *xargs], log)
            sh([PY, "outputs/xfoil_seq.py", "tables", *xargs], log)
        log.close()
    print("完成。")


if __name__ == "__main__":
    main()
