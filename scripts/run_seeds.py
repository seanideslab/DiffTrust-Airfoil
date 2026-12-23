"""
run_seeds.py — 多隨機種子重複實驗（期刊版：檢驗冷啟動、Stab-6、消融、熱啟動結論是否穩定）
放置位置：scripts/run_seeds.py，於專案根目錄執行。

每個種子依序跑（皆 Re=5e4、CL*=0.80、α=5°，n=50，與主結果相同設定，只換 seed）：
  coldstart  --stab6 off              -> coldstart_stab6off
  coldstart  --stab6 on               -> coldstart_stab6on
  ablation   --stab6 off              -> exp_ablation.json
  warmstart  --ref SD7037 --stab6 off -> exp_warmstart_SD7037_stab6off.json
  warmstart  --ref S1223  --stab6 off -> exp_warmstart_S1223_stab6off.json
  （加 --noguide 另跑）coldstart --guide off --stab6 off --tag noguide -> coldstart_noguide
輸出：outputs/seeds/s<seed>/（與主結果 outputs/ 分開，不會覆蓋）
已完成的步驟（輸出檔存在）自動略過，可中斷後重跑續跑。

用法：
  python scripts/run_seeds.py run --ckpt checkpoints/phase2_ema.pt --seeds 1 2 3 4 5
  python scripts/run_seeds.py summary            # 彙整（自動納入主結果 outputs/ 當 seed 42）
  python scripts/run_seeds.py run --gstep secant --root outputs/secant --seeds 42 1 2 3 4 5 --noguide
  python scripts/run_seeds.py summary --root outputs/secant
彙整輸出：outputs/seeds/summary_per_seed.csv、summary_seeds.json
"""
from __future__ import annotations
import argparse, csv, glob, json, os, subprocess, sys, time
import numpy as np

OUT_ROOT = os.path.join("outputs", "seeds")
MAIN_OUT, MAIN_SEED = "outputs", 42


def steps(noguide):
    st = [
        ("coldstart_stab6off", ["coldstart", "--stab6", "off"], "exp_coldstart_stab6off_stats.json"),
        ("coldstart_stab6on", ["coldstart", "--stab6", "on"], "exp_coldstart_stab6on_stats.json"),
        ("ablation", ["ablation", "--stab6", "off"], "exp_ablation.json"),
        ("warm_SD7037", ["warmstart", "--ref", "SD7037", "--stab6", "off"], "exp_warmstart_SD7037_stab6off.json"),
        ("warm_S1223", ["warmstart", "--ref", "S1223", "--stab6", "off"], "exp_warmstart_S1223_stab6off.json"),
    ]
    if noguide:
        st.append(("coldstart_noguide", ["coldstart", "--stab6", "off", "--guide", "off", "--tag", "noguide"],
                   "exp_coldstart_noguide_stats.json"))
    return st


def cmd_run(a):
    for seed in a.seeds:
        out = os.path.join(OUT_ROOT, f"s{seed}")
        os.makedirs(out, exist_ok=True)
        log = open(os.path.join(out, "log.txt"), "a", encoding="utf8")
        for name, args, done_file in steps(a.noguide):
            if os.path.exists(os.path.join(out, done_file)):
                print(f"[seed {seed}] {name}: 已完成，略過", flush=True); continue
            cmd = [sys.executable, "scripts/run_experiments.py", *args, "--ckpt", a.ckpt,
                   "--config", a.config, "--n", str(a.n), "--seed", str(seed), "--out", out]
            if a.gstep:
                cmd += ["--gstep", a.gstep]
            print(f"[seed {seed}] {name} ...", flush=True)
            log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n"); log.flush()
            t0 = time.time()
            r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
            log.write(f"===== exit {r.returncode}, {time.time() - t0:.0f} s\n"); log.flush()
            if r.returncode != 0 or not os.path.exists(os.path.join(out, done_file)):
                sys.exit(f"[seed {seed}] {name} 失敗，看 {out}/log.txt")
            print(f"[seed {seed}] {name} 完成（{time.time() - t0:.0f} s）", flush=True)
        log.close()
    cmd_summary(a)


def _cl_hit(path, target=0.80, tol=0.05):
    if not os.path.exists(path):
        return None
    cl = [float(r["CL"]) for r in csv.DictReader(open(path, encoding="utf8")) if r.get("CL") not in (None, "")]
    return float(np.mean([abs(c - target) <= tol for c in cl])) if cl else None


def one_seed(seed, out):
    rec = {"seed": seed, "dir": out}
    for tag in ("stab6off", "stab6on", "noguide"):
        p = os.path.join(out, f"exp_coldstart_{tag}_stats.json")
        if os.path.exists(p):
            s = json.load(open(p))
            for k in ("mean", "median", "std", "valid_rate", "conv_rate"):
                rec[f"cold_{tag}_{k}"] = s.get(k)
            rec[f"cold_{tag}_max"] = s.get("max")
            rec[f"cold_{tag}_CLhit"] = _cl_hit(os.path.join(out, "candidates", f"coldstart_{tag}", "per_sample.csv"))
    p = os.path.join(out, "exp_ablation.json")
    if os.path.exists(p):
        for r in json.load(open(p)):
            c = r["config"].replace("(full)", "")
            rec[f"abl_{c}_valid"] = r["valid_rate"]; rec[f"abl_{c}_LD"] = r["LD_mean"]
    for ref in ("SD7037", "S1223"):
        p = os.path.join(out, f"exp_warmstart_{ref}_stab6off.json")
        if os.path.exists(p):
            for r in json.load(open(p)):
                if r["case"] == "reference":
                    rec[f"warm_{ref}_ref_LD"] = r["LD"]
                else:
                    m = r["case"].split("-")[1]
                    rec[f"warm_{ref}_{m}_bestLD"] = r["best_LD"]; rec[f"warm_{ref}_{m}_dpct"] = r["delta_pct"]
                    rec[f"warm_{ref}_{m}_t0"] = r["t0"]
    return rec


def cmd_summary(a=None):
    dirs = [(int(os.path.basename(d)[1:]), d) for d in glob.glob(os.path.join(OUT_ROOT, "s*")) if os.path.isdir(d)]
    if OUT_ROOT == os.path.join("outputs", "seeds") and MAIN_SEED not in [s for s, _ in dirs] \
            and os.path.exists(os.path.join(MAIN_OUT, "exp_coldstart_stab6off_stats.json")):
        dirs.append((MAIN_SEED, MAIN_OUT))
    rows = [one_seed(s, d) for s, d in sorted(dirs)]
    keys = sorted({k for r in rows for k in r} - {"seed", "dir"})
    with open(os.path.join(OUT_ROOT, "summary_per_seed.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "dir"] + keys); w.writeheader(); w.writerows(rows)
    agg = {"seeds": [r["seed"] for r in rows], "metrics": {}}
    for k in keys:
        v = np.array([r[k] for r in rows if r.get(k) is not None], dtype=float)
        if len(v):
            agg["metrics"][k] = dict(n=int(len(v)), mean=float(v.mean()),
                                     sd=float(v.std(ddof=1)) if len(v) > 1 else None,
                                     min=float(v.min()), max=float(v.max()))
    # 成對比較：同一種子下的差值（Stab-6 on−off；物理引導 on−off；adaptive−fixed）
    pairs = {"stab6_on_minus_off_mean": ("cold_stab6on_mean", "cold_stab6off_mean"),
             "stab6_on_minus_off_median": ("cold_stab6on_median", "cold_stab6off_median"),
             "guide_on_minus_off_mean": ("cold_stab6off_mean", "cold_noguide_mean"),
             "guide_on_minus_off_CLhit": ("cold_stab6off_CLhit", "cold_noguide_CLhit"),
             "SD7037_adaptive_minus_fixed": ("warm_SD7037_adaptive_bestLD", "warm_SD7037_fixed_bestLD"),
             "S1223_adaptive_minus_fixed": ("warm_S1223_adaptive_bestLD", "warm_S1223_fixed_bestLD")}
    agg["paired"] = {}
    for name, (x, y) in pairs.items():
        d = np.array([r[x] - r[y] for r in rows if r.get(x) is not None and r.get(y) is not None], dtype=float)
        if len(d):
            agg["paired"][name] = dict(n=int(len(d)), mean=float(d.mean()),
                                       sd=float(d.std(ddof=1)) if len(d) > 1 else None,
                                       positive=int((d > 0).sum()), negative=int((d < 0).sum()),
                                       values=[round(float(x), 3) for x in d])
    json.dump(agg, open(os.path.join(OUT_ROOT, "summary_seeds.json"), "w", encoding="utf8"), indent=2, ensure_ascii=False)
    print(f"種子：{agg['seeds']}")
    for k in ("cold_stab6off_mean", "cold_stab6on_mean", "cold_noguide_mean", "cold_stab6off_CLhit",
              "warm_SD7037_fixed_bestLD", "warm_SD7037_adaptive_bestLD",
              "warm_S1223_fixed_bestLD", "warm_S1223_adaptive_bestLD", "abl_none_valid", "abl_+Stab4_valid"):
        m = agg["metrics"].get(k)
        if m:
            print(f"  {k:30s} {m['mean']:.3f} ± {m['sd'] if m['sd'] is not None else float('nan'):.3f}  (n={m['n']})")
    for k, m in agg["paired"].items():
        print(f"  [成對] {k:30s} 平均 {m['mean']:+.3f}；正 {m['positive']} / 負 {m['negative']}  {m['values']}")
    print("->", OUT_ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summary"])
    ap.add_argument("--ckpt", default="checkpoints/phase2_ema.pt")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--noguide", action="store_true", help="另跑無物理引導的冷啟動對照")
    ap.add_argument("--gstep", choices=["normalized", "secant"], default=None, help="引導步長規則（傳給 run_experiments）")
    ap.add_argument("--root", default=os.path.join("outputs", "seeds"),
                    help="輸出根目錄；各種子在 <root>/s<seed>。預設 outputs/seeds（彙整時自動納入主結果當 seed 42）")
    a = ap.parse_args()
    global OUT_ROOT
    OUT_ROOT = a.root
    cmd_run(a) if a.cmd == "run" else cmd_summary(a)


if __name__ == "__main__":
    main()
