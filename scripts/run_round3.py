"""
run_round3.py — 第三輪補跑（審稿回覆用，可中斷續跑）
放置位置：scripts/run_round3.py，於專案根目錄執行。

  A. 單步去噪誤差懲罰：t = 100、K = 1，λ = 20，τ = 資料庫中位數（以 K=1 分數重新計算），
     DE 預算 40000，LHS 隨機起點，6 個種子（42, 1–5），記錄每次執行時間
  B. 資料庫最佳起點 + CST Mahalanobis 懲罰：λ = 20，τ = 資料庫中位數，DE 預算 40000，6 個種子
  C. 兩組最佳解的 XFoil 檢驗：160 與 279 節點
用法：
  python scripts/run_round3.py
輸出：
  outputs/baseline_de/b40000_p50_prior20t50_ts100_k1/            （A）
  outputs/baseline_de/b40000_p50_prior20t50_pen-cst_init-data-best/ （B）
  outputs/xfoil_seq_N160_round3_b40000/、outputs/xfoil_seq_N279_round3_b40000/
  logs/run_round3.txt
"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_round2 import PY, CKPT, S6, DBEST, sh, de  # noqa: E402


def main():
    os.makedirs("logs", exist_ok=True)
    log = open(os.path.join("logs", "run_round3.txt"), "a", encoding="utf8")
    pen = ["--prior-lambda", "20", "--prior-tau-pct", "50", "--ckpt", CKPT]
    gs = [
        de(log, 40000, S6, pen + ["--prior-ts", "100", "--prior-k", "1"], "", None, "_prior20t50_ts100_k1"),
        de(log, 40000, S6, pen + ["--penalty", "cst"], "data-best", DBEST, "_prior20t50_pen-cst"),
    ]
    ms = [os.path.join("outputs", "candidates", f"baseline_de_{g}", "manifest.json") for g in gs]
    for n in ("160", "279"):
        xargs = ["--nodes", n, "--tag", "round3_b40000", "--manifest", *ms]
        sh([PY, "outputs/xfoil_seq.py", "run", *xargs], log)
        sh([PY, "outputs/xfoil_seq.py", "tables", *xargs], log)
    log.close()
    print("完成。每個種子的執行時間在 outputs/baseline_de/<組名>/s<種子>/summary.json 的 wall_s。")


if __name__ == "__main__":
    main()
