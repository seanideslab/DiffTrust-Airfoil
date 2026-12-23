"""
make_manifest.py — 由 candidates 資料夾建立 XFoil 驗證用 manifest.json（供 xfoil_seq.py --manifest）
放置位置：scripts/make_manifest.py，於專案根目錄執行。

每組取 top-k（依檔名 rXX 排序，即 NeuralFoil L/D 排名），並加入參考翼型 *_reference.dat。
用法：
  python scripts/make_manifest.py --cand outputs/secant/s42/candidates --top 12 \
      --groups coldstart_stab6off coldstart_stab6on warm_SD7037_fixed_stab6off warm_SD7037_adaptive_stab6off \
               warm_S1223_fixed_stab6off warm_S1223_adaptive_stab6off --out outputs/secant/s42/manifest.json
"""
import argparse, csv, glob, hashlib, json, os, re


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", required=True)
    ap.add_argument("--groups", nargs="+", required=True)
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-ref", action="store_true")
    a = ap.parse_args()
    m = {}
    for g in a.groups:
        d = os.path.join(a.cand, g)
        ld = {}
        p = os.path.join(d, "per_sample.csv")
        if os.path.exists(p):
            for r in csv.DictReader(open(p, encoding="utf-8-sig")):
                if r.get("LD") not in (None, ""):
                    ld[int(r["orig_idx"])] = float(r["LD"])
        fs = sorted(glob.glob(os.path.join(d, f"{g}_r*_orig*.dat")))[:a.top]
        assert fs, f"找不到 {d}/{g}_r*_orig*.dat"
        for f in fs:
            name = os.path.basename(f)[:-4]
            rk, oi = map(int, re.search(r"_r(\d+)_orig(\d+)$", name).groups())
            m[name] = dict(group=g, rank=rk, orig_idx=oi, LD=ld.get(oi), file=f.replace(os.sep, "/"),
                           sha256=hashlib.sha256(open(f, "rb").read()).hexdigest())
    if not a.no_ref:
        for f in sorted(glob.glob(os.path.join(a.cand, "*_reference.dat"))):
            name = os.path.basename(f)[:-4]
            m[name] = dict(group=name, rank=0, file=f.replace(os.sep, "/"),
                           sha256=hashlib.sha256(open(f, "rb").read()).hexdigest())
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(m, open(a.out, "w", encoding="utf8"), indent=1, ensure_ascii=False)
    print(f"{len(m)} 個翼型 -> {a.out}")


if __name__ == "__main__":
    main()
