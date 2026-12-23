"""
run_round2.py — 第二輪：種子增加到 10 個＋先驗懲罰門檻改為資料庫中位數（可中斷續跑）
放置位置：scripts/run_round2.py，於專案根目錄執行。

  A. 主條件補 4 個種子（6–9）的無引導擴散樣本與資料庫隨機初始族群
  B. 預算 4020、10 個種子：α=5° 目標（隨機／擴散／資料庫 best／資料庫 random）與 C_L 匹配目標（隨機／擴散／資料庫 best）
  C. 先驗懲罰 τ = 資料庫中位數（p50）、λ=20：α=5° 與 C_L 匹配目標，預算 4020 與 40000，初始 隨機／擴散，6 個種子
  D. 先驗分數診斷（全部最佳解）
  E. XFoil 160 節點：B、C 各組
用法：
  python scripts/run_round2.py
"""
import glob, os, subprocess, sys, time

PY = sys.executable
CKPT = "checkpoints/phase2_ema.pt"
S10 = ["42", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
S6 = S10[:6]
NOGUIDE = os.path.join("outputs", "secant", "s{seed}", "candidates", "coldstart_noguide", "all_coords.npz")
DBEST = os.path.join("outputs", "data_init", "best", "s{seed}", "all_coords.npz")
DRAND = os.path.join("outputs", "data_init", "random", "s{seed}", "all_coords.npz")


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


def de(log, budget, seeds, extra, lab, tmpl, frag):
    g = f"b{budget}_p50{frag}" + (f"_init-{lab}" if lab else "")
    cmd = [PY, "scripts/baseline_cst_de.py", "--budget", str(budget), "--seeds", *seeds, "--pop", "50", *extra]
    if tmpl:
        cmd += ["--init-label", lab, "--init", tmpl]
    done = os.path.join("outputs", "baseline_de", g, f"s{seeds[-1]}", "summary.json")
    sh(cmd, log, done)
    return g


def main():
    os.makedirs("logs", exist_ok=True)
    log = open(os.path.join("logs", "run_round2.txt"), "a", encoding="utf8")
    # A
    for s in S10[6:]:
        out = os.path.join("outputs", "secant", f"s{s}")
        sh([PY, "scripts/run_experiments.py", "coldstart", "--stab6", "off", "--guide", "off", "--tag", "noguide",
            "--seed", s, "--out", out, "--ckpt", CKPT], log, os.path.join(out, "exp_coldstart_noguide_stats.json"))
    sh([PY, "scripts/make_init_from_data.py", "--mode", "random", "--seeds", *S10], log,
       os.path.join("outputs", "data_init", "random", "s9", "all_coords.npz"))
    sh([PY, "scripts/make_init_from_data.py", "--mode", "best", "--seeds", *S10], log,
       os.path.join("outputs", "data_init", "best", "s9", "all_coords.npz"))
    groups = {}
    # B
    for frag, extra, inits in (("", [], [("", None), ("noguide", NOGUIDE), ("data-best", DBEST), ("data-random", DRAND)]),
                               ("_clmatch", ["--objective", "clmatch"],
                                [("", None), ("noguide", NOGUIDE), ("data-best", DBEST)])):
        for lab, tmpl in inits:
            groups.setdefault(4020, []).append(de(log, 4020, S10, extra, lab, tmpl, frag))
    # C
    for frag, extra in (("_prior20t50", []), ("_clmatch_prior20t50", ["--objective", "clmatch"])):
        for b in (4020, 40000):
            for lab, tmpl in (("", None), ("noguide", NOGUIDE)):
                ex = extra + ["--prior-lambda", "20", "--prior-tau-pct", "50", "--ckpt", CKPT]
                groups.setdefault(b, []).append(de(log, b, S6, ex, lab, tmpl, frag))
    for b, gs in groups.items():
        sh([PY, "scripts/compare_de_init.py", *gs, "--name", f"compare_round2_b{b}"], log)
    # D
    mans = sorted(glob.glob(os.path.join("outputs", "candidates", "baseline_de_b*", "manifest.json")))
    mans = [m for m in mans if "Re" not in os.path.basename(os.path.dirname(m))]
    cman = os.path.join("outputs", "secant", "s42", "manifest_cold.json")
    sh([PY, "scripts/prior_diagnostic.py", "--ckpt", CKPT, "--out", os.path.join("outputs", "prior_diag_round2.csv"),
        "--manifest", cman, *mans], log, os.path.join("outputs", "prior_diag_round2.csv"))
    # E
    for b, gs in groups.items():
        ms = [os.path.join("outputs", "candidates", f"baseline_de_{g}", "manifest.json") for g in gs]
        xargs = ["--nodes", "160", "--tag", f"round2_b{b}", "--manifest", *ms]
        sh([PY, "outputs/xfoil_seq.py", "run", *xargs], log)
        sh([PY, "outputs/xfoil_seq.py", "tables", *xargs], log)
    log.close()
    print("完成。")


if __name__ == "__main__":
    main()
