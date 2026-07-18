"""JEPX 間接送電権 auction + スポット summary 全量下载(可复现)。
端点: /js/csv_read.php?dir={dir}&file={dir}_{FY}.csv — 必须带 Referer,否则空响应。
年份范围: /js/get_graph_year.php?dir={dir} → "latest,oldest"
用法: python3 fetch_data.py  (幂等,已存在且非空则跳过;礼貌间隔 1s)
"""
import os
import time
import urllib.request

BASE = os.path.dirname(os.path.abspath(__file__))
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"
SOURCES = {
    # dir名: (Referer, 本地前缀, 起始FY: FTR 開市が 2019)
    "transmission_rights": ("https://www.jepx.jp/electricpower/market-data/transmission_rights/", "tr", 2019),
    "spot_summary": ("https://www.jepx.jp/electricpower/market-data/spot/", "spot", 2019),
}


def get(url, referer):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Referer": referer})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def main():
    os.makedirs(f"{BASE}/data", exist_ok=True)
    for d, (ref, prefix, fy_min) in SOURCES.items():
        years = get(f"https://www.jepx.jp/js/get_graph_year.php?dir={d}", ref).decode().split(",")
        latest, oldest = int(years[0]), int(years[1])
        for fy in range(max(oldest, fy_min), latest + 1):
            path = f"{BASE}/data/{prefix}_{fy}.csv"
            if os.path.exists(path) and os.path.getsize(path) > 0:
                continue
            body = get(f"https://www.jepx.jp/js/csv_read.php?dir={d}&file={d}_{fy}.csv", ref)
            with open(path, "wb") as f:
                f.write(body)
            print(f"{path} {len(body)} bytes")
            time.sleep(1)


if __name__ == "__main__":
    main()
