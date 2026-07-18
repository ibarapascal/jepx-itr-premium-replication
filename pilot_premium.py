"""P-1 FTR 风险溢价 48h pilot
間接送電権 auction 清算价 vs 実現エリア間値差 → ex-post premium 序列。

数据: data/tr_{FY}.csv (auction 結果, FY2019-2026)
      data/spot_{FY}.csv (スポット 30 分 × 9 エリアプライス)
口径: obligation 型 realized = mean(P_to - P_from)
      option 型     realized = mean(max(P_to - P_from, 0))
      premium = auction_price - realized  (>0 ⇔ 買方支付保险费; 検討会说法「約定価格<発生値差」⇔ premium<0)
输出: results/premium_series.csv, results/summary.md, figures/fig_pilot_premium.png
"""
import glob
import os
import re

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))

# 方向 → (from_area, to_area) — スポット CSV 列名のエリア名
DIR_MAP = {
    "東北 -> 北海道": ("東北", "北海道"),
    "東京 -> 中部": ("東京", "中部"),
    "中部 -> 東京": ("中部", "東京"),
    "四国 -> 関西": ("四国", "関西"),
    "四国 -> 中国": ("四国", "中国"),
    "九州 -> 中国": ("九州", "中国"),
}


def load_spot():
    frames = []
    for f in sorted(glob.glob(f"{BASE}/data/spot_*.csv")):
        df = pd.read_csv(f, encoding="utf-8-sig")
        frames.append(df)
    spot = pd.concat(frames, ignore_index=True)
    spot["date"] = pd.to_datetime(spot["受渡日"])
    area_cols = {c: re.match(r"エリアプライス(.+)\(円/kWh\)", c).group(1)
                 for c in spot.columns if c.startswith("エリアプライス")}
    spot = spot.rename(columns=area_cols)
    return spot[["date", "時刻コード"] + list(area_cols.values())]


def load_auction():
    frames = []
    for f in sorted(glob.glob(f"{BASE}/data/tr_*.csv")):
        fy = int(re.search(r"tr_(\d{4})", f).group(1))
        df = pd.read_csv(f, encoding="utf-8-sig")
        df["FY"] = fy
        frames.append(df)
    au = pd.concat(frames, ignore_index=True)
    au = au.rename(columns={
        "商品名": "product", "説明": "desc", "方向": "direction",
        "約定日": "auction_date", "対象期間(自)": "start", "対象期間(至)": "end",
        "売り入札量(MW)": "offer_mw", "約定価格(円/kWh)": "price", "約定量(MW)": "vol_mw",
    })
    au["start"] = pd.to_datetime(au["start"])
    au["end"] = pd.to_datetime(au["end"])
    au["auction_date"] = pd.to_datetime(au["auction_date"])
    au["price"] = pd.to_numeric(au["price"], errors="coerce")  # "-" = 未約定
    au["vol_mw"] = pd.to_numeric(au["vol_mw"], errors="coerce")
    return au


def main():
    spot = load_spot()
    au = load_auction()
    print(f"spot rows={len(spot)}  span={spot.date.min()}..{spot.date.max()}")
    print(f"auction rows={len(au)}  contracted={au.price.notna().sum()}")

    # 実現値差: 商品窗口内 30 分値差の平均(obligation)と正部分平均(option)
    recs = []
    for direction, (a_from, a_to) in DIR_MAP.items():
        sub = au[au.direction == direction]
        sp = spot.set_index("date")
        spread_all = (sp[a_to] - sp[a_from])  # 30min series indexed by date (48/day)
        for _, r in sub.iterrows():
            w = spread_all.loc[r.start:r.end]
            if len(w) == 0:
                continue
            realized_obl = w.mean()
            realized_opt = w.clip(lower=0).mean()
            congested_share = (w > 0.005).mean()  # 分断発生コマ比率
            recs.append({
                "FY": r.FY, "product": r["product"], "direction": direction,
                "auction_date": r.auction_date,
                "start": r.start, "end": r.end, "n_slots": len(w),
                "auction_price": r.price, "vol_mw": r.vol_mw, "offer_mw": r.offer_mw,
                "realized_obl": realized_obl, "realized_opt": realized_opt,
                "congested_share": congested_share,
                "premium_obl": (r.price - realized_obl) if pd.notna(r.price) else np.nan,
                "premium_opt": (r.price - realized_opt) if pd.notna(r.price) else np.nan,
            })
    res = pd.DataFrame(recs)
    os.makedirs(f"{BASE}/results", exist_ok=True)
    res.to_csv(f"{BASE}/results/premium_series.csv", index=False)

    con = res[res.auction_price.notna()]
    lines = ["# Pilot 结果汇总(数字 SSOT 候补,升格后并入 calculation-results.md)", ""]
    lines.append(f"- 商品总数 {len(res)},約定 {len(con)}(約定率 {len(con)/len(res):.1%})")
    for tag, col in [("obligation 口径", "premium_obl"), ("option 口径", "premium_opt")]:
        s = con[col].dropna()
        t = s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))
        lines.append(f"\n## {tag}(premium = 約定価格 − 実現値差,円/kWh)")
        lines.append(f"- 全体: mean={s.mean():.3f} median={s.median():.3f} sd={s.std(ddof=1):.3f} n={len(s)} t={t:.2f}")
        lines.append(f"- premium<0(買方低付)比率: {(s<0).mean():.1%}")
        g = con.groupby("direction")[col].agg(["mean", "median", "count"])
        lines.append(g.to_string())
        gy = con.groupby("FY")[col].agg(["mean", "median", "count"])
        lines.append("\n" + gy.to_string())
    with open(f"{BASE}/results/summary.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
