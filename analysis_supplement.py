"""P-1 补充分析(固化 analysis_v2.md §G/H/I/K/L 的一次性计算,可回溯重跑)
依赖: results/premium_series.csv(pilot_premium.py 产物)+ data/spot_*.csv + data/tr_*.csv
输出: results/analysis_supplement.md — 数字应与 analysis_v2.md 追加节一致(固化验证)
模块: G regime 分解 / H MZ 聚类 / I Table1+排除robustness / K R_neg·MZ excl·三方程n·FY基线 / L 三方程 option 口径
"""
import glob
import os
import re

import numpy as np
import pandas as pd
import statsmodels.api as sm

BASE = os.path.dirname(os.path.abspath(__file__))
out = ["# 补充分析(analysis_supplement.py,固化重跑版)", ""]

res = pd.read_csv(f"{BASE}/results/premium_series.csv", parse_dates=["start", "end", "auction_date"])
con = res[res.auction_price.notna()].copy()
con["floor"] = con.auction_price <= 0.011
con["horizon_w"] = (con.start - con.auction_date).dt.days / 7
con["log_offer"] = np.log(con.offer_mw.clip(lower=1))
con["realized_neg"] = con.realized_obl - con.realized_opt
con["prem_upper"] = con.auction_price - con.realized_neg
con["premium_opt2"] = con.auction_price - con.realized_opt

def cl(y, X, g):
    return sm.OLS(y, sm.add_constant(X)).fit(cov_type="cluster", cov_kwds={"groups": g})

# ---- G. regime 分解 ----
out.append("## G. 地板 vs 竞争 regime(約定日聚类)")
for tag, g in [("floor", con[con.floor]), ("comp", con[~con.floor])]:
    m = cl(g.premium_obl, pd.DataFrame(index=g.index), g.auction_date)
    out.append(f"- {tag}: mean={g.premium_obl.mean():.3f} median={g.premium_obl.median():.3f} "
               f"t_cl={m.tvalues.iloc[0]:.2f} n={len(g)} realized={g.realized_obl.mean():.3f}")
Xf = pd.get_dummies(con[["floor", "FY", "direction"]], columns=["FY", "direction"],
                    drop_first=True, dtype=float).astype(float)
mf = cl(con.premium_obl, Xf, con.auction_date)
out.append(f"- FE 内 floor 系数: {mf.params['floor']:.3f} (se {mf.bse['floor']:.3f})")

# ---- H. MZ 聚类(pooled) ----
m = cl(con.realized_obl, con.auction_price, con.auction_date)
f = m.f_test((np.eye(2), np.array([0, 1])))
out.append(f"\n## H. MZ pooled: a={m.params.iloc[0]:.3f}(se {m.bse.iloc[0]:.3f}) "
           f"b={m.params.iloc[1]:.3f}(se {m.bse.iloc[1]:.3f}) F={float(f.fvalue):.1f} n={int(m.nobs)}")

# ---- I. Table 1 + 排除東京→中部 ----
out.append("\n## I. Table 1(elapsed 商品)")
for d, g in res.groupby("direction"):
    gc = g[g.auction_price.notna()]
    out.append(f"| {d} | {len(g)} | {len(gc)/len(g):.1%} | {gc.auction_price.mean():.3f} | "
               f"{(gc.auction_price<=0.011).mean():.1%} | {gc.realized_obl.mean():.3f} | "
               f"{gc.realized_opt.mean():.3f} | {gc.premium_obl.mean():.3f} |")
out.append(f"- pooled congested_share mean={con.congested_share.mean():.3f} sd={con.congested_share.std():.3f}")
ex = con[con.direction != "東京 -> 中部"]
for col, tag in [("premium_obl", "obl"), ("premium_opt2", "opt")]:
    m = cl(ex[col], pd.DataFrame(index=ex.index), ex.auction_date)
    out.append(f"- 排除東京→中部 {tag}: mean={ex[col].mean():.3f} t_cl={m.tvalues.iloc[0]:.2f} n={len(ex)}")
for tag, g in [("floor", ex[ex.floor]), ("comp", ex[~ex.floor])]:
    m = cl(g.premium_obl, pd.DataFrame(index=g.index), g.auction_date)
    out.append(f"- 排除后 {tag}: mean={g.premium_obl.mean():.3f} t_cl={m.tvalues.iloc[0]:.2f} n={len(g)}")

# ---- K. R_neg / MZ excl / FY 基线 ----
out.append("\n## K. R_neg 与无条件上界 / MZ excl / FY 基线")
out.append(f"- pooled R_neg={con.realized_neg.mean():.3f}, p−R_neg={con.prem_upper.mean():.3f}")
m = cl(ex.realized_obl, ex.auction_price, ex.auction_date)
f = m.f_test((np.eye(2), np.array([0, 1])))
out.append(f"- MZ excl: a={m.params.iloc[0]:.3f}(se {m.bse.iloc[0]:.3f}) b={m.params.iloc[1]:.3f}"
           f"(se {m.bse.iloc[1]:.3f}) R2={m.rsquared:.3f} F={float(f.fvalue):.1f} n={int(m.nobs)}")
Xmz = pd.get_dummies(ex[["auction_price", "direction"]], columns=["direction"], drop_first=True, dtype=float)
mfe = cl(ex.realized_obl, Xmz, ex.auction_date)
out.append(f"- MZ excl+方向FE: b={mfe.params['auction_price']:.3f}(se {mfe.bse['auction_price']:.3f}) R2={mfe.rsquared:.3f}")
out.append(f"- FY2019-2024 premium_obl 均值={con[con.FY<=2024].premium_obl.mean():.3f}")
out.append(f"- 東京→中部 約定 vol median={con[con.direction=='東京 -> 中部'].vol_mw.median():.0f} MW")

# ---- L. 三方程双口径(exante_cong 重建,seed 无关——无随机性) ----
frames = [pd.read_csv(f_, encoding="utf-8-sig") for f_ in sorted(glob.glob(f"{BASE}/data/spot_*.csv"))]
spot = pd.concat(frames, ignore_index=True)
spot["date"] = pd.to_datetime(spot["受渡日"])
ac = {c: re.match(r"エリアプライス(.+)\(円/kWh\)", c).group(1)
      for c in spot.columns if c.startswith("エリアプライス")}
spot = spot.rename(columns=ac)
DIR = {"東北 -> 北海道": ("東北", "北海道"), "東京 -> 中部": ("東京", "中部"),
       "中部 -> 東京": ("中部", "東京"), "四国 -> 関西": ("四国", "関西"),
       "四国 -> 中国": ("四国", "中国"), "九州 -> 中国": ("九州", "中国")}
dc = {d: ((spot[ta] - spot[fa]) > 0.005).groupby(spot["date"]).mean() for d, (fa, ta) in DIR.items()}
def exante(r):
    s = dc[r.direction]
    w = s.loc[r.auction_date - pd.Timedelta(days=56): r.auction_date - pd.Timedelta(days=1)]
    return w.mean() if len(w) >= 28 else np.nan
con["exante_cong"] = con.apply(exante, axis=1)
b = con.dropna(subset=["exante_cong", "premium_obl", "log_offer", "horizon_w"]).copy()
out.append(f"\n## L. 三方程双口径(n={len(b)},剔除 {len(con)-len(b)})")
def three_eq(d, label):
    X = pd.get_dummies(d[["exante_cong", "horizon_w", "log_offer", "FY", "direction"]],
                       columns=["FY", "direction"], drop_first=True, dtype=float)
    for y in ["auction_price", "realized_obl", "realized_opt", "premium_obl", "premium_opt2"]:
        m = cl(d[y], X, d.auction_date)
        out.append(f"- {label} {y}: exante={m.params['exante_cong']:.3f} (se {m.bse['exante_cong']:.3f}) "
                   f"horizon={m.params['horizon_w']:.4f} (se {m.bse['horizon_w']:.4f}) R2={m.rsquared:.3f}")
three_eq(b, "全体")
three_eq(b[b.direction != "東京 -> 中部"], "排除東京→中部")

with open(f"{BASE}/results/analysis_supplement.md", "w") as f_:
    f_.write("\n".join(out) + "\n")
print("\n".join(out[:6]))
print("...(full output in results/analysis_supplement.md)")
