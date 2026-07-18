"""P-1 全设计扩展分析 v1(pilot 判决通过后)
输入: results/premium_series.csv (pilot_premium.py 产物)
输出: results/analysis_v1.md
模块:
  A. Mincer-Zarnowitz 无偏性/信息效率: realized = a + b*price, H0 (a,b)=(0,1), Newey-West lag4
  B. 札割れ选择效应: 約定 vs 未約定商品的 realized 分布对比(选择偏差第一刀)
  C. premium 截面驱动: premium ~ congested_share + log(offer) + FY FE + 方向 FE
  D. Moving-block bootstrap CI (方向内 block=8): premium 均值区间(样本短的诚实推断)
  E. 季节/月份分解
"""
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(20260719)

res = pd.read_csv(f"{BASE}/results/premium_series.csv", parse_dates=["start", "end"])
res = res.sort_values(["direction", "start"]).reset_index(drop=True)
con = res[res.auction_price.notna()].copy()
out = ["# 扩展分析 v1(2026-07-19,脚本 analysis_v1.py)", ""]

# ---- A. Mincer-Zarnowitz ----
out.append("## A. Mincer-Zarnowitz: realized_obl = a + b*auction_price(Newey-West lag4)")
def mz(df, label):
    X = sm.add_constant(df.auction_price)
    m = sm.OLS(df.realized_obl, X).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    a, b = m.params
    # joint test (a,b)=(0,1)
    R = np.eye(2); q = np.array([0, 1])
    f = m.f_test((R, q))
    out.append(f"- {label}: a={a:.3f}(se {m.bse.iloc[0]:.3f}) b={b:.3f}(se {m.bse.iloc[1]:.3f}) "
               f"R2={m.rsquared:.3f} joint F={float(f.fvalue):.1f} p={float(f.pvalue):.2e} n={int(m.nobs)}")
mz(con, "全体")
for d, g in con.groupby("direction"):
    if len(g) >= 30:
        mz(g, d)

# ---- B. 札割れ选择效应 ----
out.append("\n## B. 約定 vs 未約定(札割れ)商品の実現値差")
a_ = res[res.auction_price.notna()].realized_obl
b_ = res[res.auction_price.isna()].realized_obl.dropna()
t, p = stats.ttest_ind(a_, b_, equal_var=False)
out.append(f"- 約定: mean={a_.mean():.3f} (n={len(a_)}); 未約定: mean={b_.mean():.3f} (n={len(b_)}); "
           f"Welch t={t:.2f} p={p:.2e}")
g = res.assign(contracted=res.auction_price.notna()).groupby(["direction", "contracted"]).realized_obl.mean().unstack()
out.append(g.round(3).to_string())

# ---- C. premium 截面驱动 ----
out.append("\n## C. premium_obl 截面回归(FY FE + 方向 FE, HC1)")
c = con.dropna(subset=["premium_obl", "congested_share", "offer_mw"]).copy()
c["log_offer"] = np.log(c.offer_mw.clip(lower=1))
X = pd.get_dummies(c[["congested_share", "log_offer", "FY", "direction"]],
                   columns=["FY", "direction"], drop_first=True, dtype=float)
m = sm.OLS(c.premium_obl, sm.add_constant(X)).fit(cov_type="HC1")
key = m.params[["congested_share", "log_offer"]]
se = m.bse[["congested_share", "log_offer"]]
out.append(f"- congested_share: {key.iloc[0]:.3f} (se {se.iloc[0]:.3f}); log_offer: {key.iloc[1]:.3f} (se {se.iloc[1]:.3f}); R2={m.rsquared:.3f} n={int(m.nobs)}")

# ---- C2. ex-ante 拥堵风险(修正 C 的机械相关: congested_share 与 realized 同期) ----
out.append("\n## C2. premium ~ ex-ante 拥堵率(約定日前 8 周同方向日均拥堵份额)")
import glob
import re as _re
frames = []
for f_ in sorted(glob.glob(f"{BASE}/data/spot_*.csv")):
    df_ = pd.read_csv(f_, encoding="utf-8-sig")
    frames.append(df_)
spot = pd.concat(frames, ignore_index=True)
spot["date"] = pd.to_datetime(spot["受渡日"])
area_cols = {c_: _re.match(r"エリアプライス(.+)\(円/kWh\)", c_).group(1)
             for c_ in spot.columns if c_.startswith("エリアプライス")}
spot = spot.rename(columns=area_cols)
DIR_MAP = {
    "東北 -> 北海道": ("東北", "北海道"), "東京 -> 中部": ("東京", "中部"),
    "中部 -> 東京": ("中部", "東京"), "四国 -> 関西": ("四国", "関西"),
    "四国 -> 中国": ("四国", "中国"), "九州 -> 中国": ("九州", "中国"),
}
daily_cong = {}
for d_, (fa, ta) in DIR_MAP.items():
    s_ = (spot[ta] - spot[fa]) > 0.005
    daily_cong[d_] = s_.groupby(spot["date"]).mean()
con2 = con.copy()
# auction_date 不在 premium_series.csv → 从 tr CSV 重建 product→約定日映射
adm = {}
for f_ in sorted(glob.glob(f"{BASE}/data/tr_*.csv")):
    t_ = pd.read_csv(f_, encoding="utf-8-sig")
    adm.update(dict(zip(t_["商品名"], pd.to_datetime(t_["約定日"]))))
con2["auction_date"] = con2["product"].map(adm)
def exante(row):
    s_ = daily_cong[row.direction]
    w_ = s_.loc[row.auction_date - pd.Timedelta(days=56): row.auction_date - pd.Timedelta(days=1)]
    return w_.mean() if len(w_) >= 28 else np.nan
con2["exante_cong"] = con2.apply(exante, axis=1)
c2 = con2.dropna(subset=["premium_obl", "exante_cong", "offer_mw"]).copy()
c2["log_offer"] = np.log(c2.offer_mw.clip(lower=1))
X2 = pd.get_dummies(c2[["exante_cong", "log_offer", "FY", "direction"]],
                    columns=["FY", "direction"], drop_first=True, dtype=float)
m2 = sm.OLS(c2.premium_obl, sm.add_constant(X2)).fit(cov_type="HC1")
out.append(f"- exante_cong: {m2.params['exante_cong']:.3f} (se {m2.bse['exante_cong']:.3f}); "
           f"log_offer: {m2.params['log_offer']:.3f} (se {m2.bse['log_offer']:.3f}); "
           f"R2={m2.rsquared:.3f} n={int(m2.nobs)}")

# ---- D. moving-block bootstrap ----
out.append("\n## D. Moving-block bootstrap 95% CI(方向内 block=8, B=5000)")
def block_boot(series, B=5000, block=8):
    x = series.values; n = len(x)
    if n < block * 2:
        return None
    nblk = int(np.ceil(n / block))
    means = np.empty(B)
    starts_max = n - block
    for i in range(B):
        idx = rng.integers(0, starts_max + 1, nblk)
        sample = np.concatenate([x[s:s + block] for s in idx])[:n]
        means[i] = sample.mean()
    return np.percentile(means, [2.5, 97.5])
for label, grp in [("全体(pooled)", con)] + [(d, g) for d, g in con.groupby("direction")]:
    s = grp.sort_values("start").premium_obl.dropna()
    ci = block_boot(s)
    if ci is not None:
        sig = "" if ci[0] <= 0 <= ci[1] else " *"
        out.append(f"- {label}: mean={s.mean():.3f} CI=[{ci[0]:.3f}, {ci[1]:.3f}]{sig} n={len(s)}")

# ---- E. 季节 ----
out.append("\n## E. 月份别 premium_obl(約定商品)")
con["month"] = con.start.dt.month
gm = con.groupby("month").premium_obl.agg(["mean", "count"])
out.append(gm.round(3).to_string())

with open(f"{BASE}/results/analysis_v1.md", "w") as f:
    f.write("\n".join(out) + "\n")
print("\n".join(out))
