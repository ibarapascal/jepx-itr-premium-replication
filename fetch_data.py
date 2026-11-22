"""Download the two public JEPX datasets used in the paper.

Datasets (one CSV per fiscal year, FY2019 onward):
  transmission_rights  indirect transmission right auction results (weekly and annual products)
  spot_summary         day-ahead half-hourly zonal prices

Endpoint: https://www.jepx.jp/js/csv_read.php?dir={dir}&file={dir}_{FY}.csv
The endpoint returns an empty body unless a Referer header is sent.

Usage:
  python3 fetch_data.py            # download missing files only
  python3 fetch_data.py --refresh  # re-download every file (use when building a new snapshot)
The snapshot date is written to data/SNAPSHOT.txt.
"""
import argparse
import datetime
import os
import time
import urllib.request

BASE = os.path.dirname(os.path.abspath(__file__))
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"
SOURCES = {
    "transmission_rights": ("https://www.jepx.jp/electricpower/market-data/transmission_rights/", "tr"),
    "spot_summary": ("https://www.jepx.jp/electricpower/market-data/spot/", "spot"),
}
FY_MIN = 2019  # the rights market opened in April 2019


def get(url, referer):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Referer": referer})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    os.makedirs(f"{BASE}/data", exist_ok=True)
    for d, (ref, prefix) in SOURCES.items():
        latest, oldest = (int(x) for x in get(f"https://www.jepx.jp/js/get_graph_year.php?dir={d}", ref).decode().split(","))
        for fy in range(max(oldest, FY_MIN), latest + 1):
            path = f"{BASE}/data/{prefix}_{fy}.csv"
            if not args.refresh and os.path.exists(path) and os.path.getsize(path) > 0:
                continue
            body = get(f"https://www.jepx.jp/js/csv_read.php?dir={d}&file={d}_{fy}.csv", ref)
            if not body:
                raise RuntimeError(f"empty response for {d} FY{fy}")
            tmp = path + ".part"
            with open(tmp, "wb") as f:
                f.write(body)
            os.replace(tmp, path)
            print(f"{path} {len(body)} bytes")
            time.sleep(1)
    with open(f"{BASE}/data/SNAPSHOT.txt", "w") as f:
        f.write(datetime.date.today().isoformat() + "\n")


if __name__ == "__main__":
    main()
