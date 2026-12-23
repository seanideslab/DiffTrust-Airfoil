"""
下載 UIUC Airfoil Database 全部 .dat 到 data/uiuc_raw/。
UIUC 網站若擋，改用其鏡像或手動下載 coord_seligFmt 壓縮包解壓到該資料夾即可。
用法：python scripts/download_uiuc.py
"""
import os, re, sys, time
import urllib.request

BASE = "https://m-selig.ae.illinois.edu/ads/"
INDEX = BASE + "coord_database.html"
OUT = os.path.join("data", "uiuc_raw")

def main():
    os.makedirs(OUT, exist_ok=True)
    try:
        html = urllib.request.urlopen(INDEX, timeout=30).read().decode("latin-1")
    except Exception as e:
        print(f"[!] 無法取得索引頁：{e}")
        print("    請手動下載 UIUC coord_seligFmt 壓縮包，解壓 .dat 到", OUT)
        sys.exit(1)
    links = sorted(set(re.findall(r'href="(coord/[^"]+\.dat)"', html)))
    print(f"found {len(links)} .dat links")
    for i, rel in enumerate(links):
        name = os.path.basename(rel)
        dst = os.path.join(OUT, name)
        if os.path.exists(dst):
            continue
        try:
            urllib.request.urlretrieve(BASE + rel, dst)
        except Exception as e:
            print(f"  skip {name}: {e}")
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(links)}")
        time.sleep(0.02)
    print("done ->", OUT)

if __name__ == "__main__":
    main()
