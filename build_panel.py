"""Build the product-level panels from the raw JEPX files.

Outputs
  results/panel.csv   one row per weekly product: auction terms, realized spreads over the
                      delivery window, deficits, the FY2026 formula offer price, and flags
  results/annual.csv  annual products (introduced for FY2027 delivery), auction terms only

Definitions (Section 4.1 of the paper)
  s_t       destination-minus-origin zonal day-ahead price, per half-hour (yen/kWh)
  R_obl     mean of s_t over the delivery window (full-coverage obligation payoff)
  R_opt     mean of max(s_t, 0)            (option payoff, hard bound under the settlement cap)
  R_neg     mean of min(s_t, 0)
  pi_k      clearing price minus R_k (negative = buyer received more than it paid)
A product is "elapsed" when all 336 half-hours of its seven-day window are in the price file.

Formula offer price (JEPX, 17 April 2026, "Way of thinking on the quantity and price of sell offers
in the indirect transmission right market"), for target month X auctioned in month A = X-2, with
M(m) the mean spread in month m over all half-hours:
  base = M(X-12) * M(A-1) / M(A-13)
  if M(X-12) > 0 and (M(A-1) = 0 or M(A-13) = 0): base = M(X-12)
  elif any of the three means <= 0: the offer price is 0.01
  cap  = min(mean spread over months A-12..A-1, 2 * M(X-12))
  offer price = max(0.01, k * min(base, cap)), with k = 1/3 in the rules; cap * k is not below 0.01.
`formula_base` stores min(base, cap) (NaN where the rule returns 0.01), so the offer price for any
coefficient k is max(0.01, k * formula_base). It is computed for every product with 13 months of
prior prices, including products auctioned before FY2026, for counterfactual analysis. The exchange
does not publish per-product offer prices in the auction file, so this is a reconstruction.

Phases (by auction rules and delivery date)
  pre         auctioned under the 0.01 floor, delivered before 1 April 2026 (transitional scheme in force)
  transition  auctioned under the 0.01 floor (February-March 2026), delivered from 1 April 2026
  formula     auctioned under the formula offer price (from April 2026)
"""
import glob
import os
import re

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
SLOTS_PER_WEEK = 7 * 48
LEGACY = ["東北 -> 北海道", "東京 -> 中部", "中部 -> 東京", "四国 -> 関西", "四国 -> 中国", "九州 -> 中国"]
EN = {"東北": "Tohoku", "北海道": "Hokkaido", "東京": "Tokyo", "中部": "Chubu", "四国": "Shikoku",
      "関西": "Kansai", "中国": "Chugoku", "九州": "Kyushu", "北陸": "Hokuriku"}
K = 1 / 3  # adjustment coefficient in the FY2026 offer-price formula


def direction_en(d):
    a, b = [x.strip() for x in d.split("->")]
    return f"{EN[a]}→{EN[b]}"


def load_spot():
    frames = [pd.read_csv(f, encoding="utf-8-sig") for f in sorted(glob.glob(f"{BASE}/data/spot_*.csv"))]
    spot = pd.concat(frames, ignore_index=True)
    spot["date"] = pd.to_datetime(spot["受渡日"])
    cols = {c: re.match(r"エリアプライス(.+)\(円/kWh\)", c).group(1) for c in spot.columns if c.startswith("エリアプライス")}
    cols = {c: EN.get(z, z) for c, z in cols.items()}  # zone names in English
    spot = spot.rename(columns=cols)
    return spot[["date"] + list(cols.values())].set_index("date").sort_index()


def load_auction():
    frames = []
    for f in sorted(glob.glob(f"{BASE}/data/tr_*.csv")):
        df = pd.read_csv(f, encoding="utf-8-sig")
        df["FY"] = int(re.search(r"tr_(\d{4})", f).group(1))
        frames.append(df)
    au = pd.concat(frames, ignore_index=True).rename(columns={
        "商品名": "product", "説明": "desc", "方向": "direction", "約定日": "auction_date",
        "対象期間(自)": "start", "対象期間(至)": "end", "売り入札量(MW)": "offer_mw",
        "約定価格(円/kWh)": "price", "約定量(MW)": "vol_mw"})
    for c in ["start", "end", "auction_date"]:
        au[c] = pd.to_datetime(au[c])
    au["price"] = pd.to_numeric(au["price"], errors="coerce")  # "-" = not contracted
    au["vol_mw"] = pd.to_numeric(au["vol_mw"], errors="coerce")
    au["annual"] = au["product"].str.startswith("Y")
    return au


def formula_base(monthly, auction_date):
    """min(base, cap) of the offer-price formula, or NaN where the rule returns 0.01."""
    A = auction_date.to_period("M")
    X = A + 2
    try:
        m1, m2, m3 = monthly[X - 12], monthly[A - 1], monthly[A - 13]
    except KeyError:
        return np.nan, False
    if m1 > 0 and (m2 == 0 or m3 == 0):
        base = m1
    elif min(m1, m2, m3) <= 0:
        return np.nan, True
    else:
        base = m1 * m2 / m3
    cap = min(monthly[A - 12:A - 1].mean(), 2 * m1)
    return min(base, cap), True


def offer_price(fb, defined, k=K):
    if not defined:
        return np.nan
    return 0.01 if np.isnan(fb) else max(0.01, k * fb)


def main():
    spot = load_spot()
    au = load_auction()
    rows = []
    weekly = au[~au.annual]
    for direction, sub in weekly.groupby("direction"):
        a, b = [x.strip() for x in direction.split("->")]
        s = spot[EN[b]] - spot[EN[a]]
        monthly = s.groupby(s.index.to_period("M")).mean()
        for _, r in sub.iterrows():
            w = s.loc[r.start:r.end]
            hist = s.loc[r.auction_date - pd.Timedelta(days=56): r.auction_date - pd.Timedelta(days=1)]
            prior_months = monthly[monthly.index < r.auction_date.to_period("M")]
            fb, defined = formula_base(prior_months, r.auction_date)
            row = {"FY": r.FY, "product": r["product"], "direction": direction_en(direction), "_jp": direction,
                   "legacy": direction in LEGACY, "auction_date": r.auction_date, "start": r.start, "end": r.end,
                   "offer_mw": r.offer_mw, "price": r.price, "vol_mw": r.vol_mw, "n_slots": len(w),
                   "elapsed": len(w) == SLOTS_PER_WEEK,
                   "trail56": hist.mean() if hist.index.normalize().nunique() >= 28 else np.nan,
                   "formula_base": fb, "formula_defined": defined,
                   "offer_price_formula": offer_price(fb, defined)}
            if len(w):
                row.update(R_obl=w.mean(), R_opt=w.clip(lower=0).mean(), R_neg=w.clip(upper=0).mean(),
                           congested_share=(w > 0.005).mean())
            rows.append(row)
    p = pd.DataFrame(rows)
    p["contracted"] = p.price.notna()
    p["delivery_fy"] = np.where(p.start.dt.month >= 4, p.start.dt.year, p.start.dt.year - 1)
    p["phase"] = np.where(p.FY >= 2026, "formula", np.where(p.start >= pd.Timestamp("2026-04-01"), "transition", "pre"))
    p["pi_obl"] = p.price - p.R_obl
    p["pi_opt"] = p.price - p.R_opt
    p["fill"] = (p.vol_mw.fillna(0) / p.offer_mw).where(p.offer_mw > 0)
    p = p.sort_values(["_jp", "start"]).drop(columns="_jp").reset_index(drop=True)
    os.makedirs(f"{BASE}/results", exist_ok=True)
    p.to_csv(f"{BASE}/results/panel.csv", index=False)
    ann = au[au.annual].copy()
    ann["direction"] = ann.direction.map(direction_en)
    ann[["product", "direction", "auction_date", "start", "end", "offer_mw", "price", "vol_mw"]].to_csv(
        f"{BASE}/results/annual.csv", index=False)
    print(f"weekly products {len(p)} (elapsed {int(p.elapsed.sum())}), annual products {len(ann)}")


if __name__ == "__main__":
    main()
