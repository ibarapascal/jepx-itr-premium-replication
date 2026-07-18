"""P-1 分析 v2 — R1 review 修复版(替代 analysis_v1 为主设计;v1 保留作对照)
修复对应: P0-1 ex-ante 主设计+三方程 / P0-2 地板统计 / P1-2 約定日聚类+horizon /
          P1-3 方向内选择检验 / P2-1 周块 bootstrap / P2-2 MZ 修剪 / P2-3 分位数+trimmed
输出: results/analysis_v2.md
"""
import glob
import os
import re

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(20260719)
out = ["# 分析 v2(R1 修复版,2026-07-19,脚本 analysis_v2.py)", ""]

res = pd.read_csv(f"{BASE}/results/premium_series.csv",
                  parse_dates=["start", "end", "auction_date"])
res = res.sort_values(["direction", "start"]).reset_index(drop=True)
res["horizon_w"] = (res.start - res.auction_date).dt.days / 7
con = res[res.auction_price.notna()].copy()

# ---- ex-ante 拥堵率(約定日前 8 周同方向日均拥堵份额) ----
frames = [pd.read_csv(f, encoding="utf-8-sig") for f in sorted(glob.glob(f"{BASE}/data/spot_*.csv"))]
spot = pd.concat(frames, ignore_index=True)
spot["date"] = pd.to_datetime(spot["受渡日"])
area_cols = {c: re.match(r"エリアプライス(.+)\(円/kWh\)", c).group(1)
             for c in spot.columns if c.startswith("エリアプライス")}
spot = spot.rename(columns=area_cols)
DIR_MAP = {
    "東北 -> 北海道": ("東北", "北海道"), "東京 -> 中部": ("東京", "中部"),
    "中部 -> 東京": ("中部", "東京"), "四国 -> 関西": ("四国", "関西"),
    "四国 -> 中国": ("四国", "中国"), "九州 -> 中国": ("九州", "中国"),
}
daily_cong = {d: ((spot[ta] - spot[fa]) > 0.005).groupby(spot["date"]).mean()
              for d, (fa, ta) in DIR_MAP.items()}
def exante(row):
    s = daily_cong[row.direction]
    w = s.loc[row.auction_date - pd.Timedelta(days=56): row.auction_date - pd.Timedelta(days=1)]
    return w.mean() if len(w) >= 28 else np.nan
con["exante_cong"] = con.apply(exante, axis=1)
con["log_offer"] = np.log(con.offer_mw.clip(lower=1))

def fit_cl(y, X, cluster):
    X = sm.add_constant(X)
    return sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": cluster})

# ---- A. 存在性(修正推断: 約定日聚类) ----
out.append("## A. premium 存在性(SE 按約定日聚类)")
for tag, col in [("obligation", "premium_obl"), ("option", "premium_opt")]:
    d = con.dropna(subset=[col])
    m = fit_cl(d[col], pd.DataFrame(index=d.index), d.auction_date)
    q = d[col].quantile([.1, .25, .5, .75, .9]).round(3).tolist()
    tm = stats.trim_mean(d[col], 0.05)
    out.append(f"- {tag}: mean={d[col].mean():.3f} t_cl={m.tvalues.iloc[0]:.2f} "
               f"(clusters={d.auction_date.nunique()}) trim5%={tm:.3f} "
               f"q10/25/50/75/90={q} n={len(d)}")
out.append("- 解释措辞: 溢价由尾部拥堵事件驱动(median≈0)——买方以近零成本获得 tail-risk 保护,而拍卖价不体现尾部。")

# ---- B. 三方程信息传导(ex-ante, 約定日聚类, horizon+FE 控制) ----
out.append("\n## B. 三方程: y ~ exante_cong + horizon_w + log_offer + FY FE + 方向 FE(約定日聚类)")
b = con.dropna(subset=["exante_cong", "premium_obl", "log_offer", "horizon_w"]).copy()
Xb = pd.get_dummies(b[["exante_cong", "horizon_w", "log_offer", "FY", "direction"]],
                    columns=["FY", "direction"], drop_first=True, dtype=float)
for yname in ["auction_price", "realized_obl", "premium_obl"]:
    m = fit_cl(b[yname], Xb, b.auction_date)
    out.append(f"- {yname}: exante_cong={m.params['exante_cong']:.3f} (se {m.bse['exante_cong']:.3f}), "
               f"horizon_w={m.params['horizon_w']:.4f} (se {m.bse['horizon_w']:.4f}), R2={m.rsquared:.3f}")
out.append("  (读法: 拍卖价对事前拥堵的响应斜率 vs 实现值差的斜率之差=溢价的风险负载)")

# ---- C. 选择效应: 方向内(P1-3) ----
out.append("\n## C. 選択效应(方向内, realized ~ contracted + FY FE, 約定日周聚类)")
res["contracted"] = res.auction_price.notna()
res["week"] = res.start.dt.to_period("W").astype(str)
for d_, g in res.groupby("direction"):
    diff = g[g.contracted].realized_obl.mean() - g[~g.contracted].realized_obl.mean()
    out.append(f"- {d_}: 約定−未約定 realized 差={diff:+.3f} (約定 n={g.contracted.sum()}, 未約定 n={(~g.contracted).sum()})")
Xc = pd.get_dummies(res[["contracted", "FY", "direction"]], columns=["FY", "direction"],
                    drop_first=True, dtype=float).astype(float)
mc = fit_cl(res.realized_obl.astype(float), Xc, res.week)
out.append(f"- 汇总(方向 FE 内): contracted 系数={mc.params['contracted']:.3f} (se {mc.bse['contracted']:.3f})")

# ---- D. 周块 bootstrap(P2-1: 按対象周整块重抽,保方向间相关) ----
out.append("\n## D. 対象周块 bootstrap 95% CI(B=5000)")
weeks = con.assign(week=con.start.dt.to_period("W")).groupby("week")
wk_groups = {k: v.premium_obl.dropna().values for k, v in weeks}
wk_keys = list(wk_groups)
B = 5000
means = np.empty(B)
for i in range(B):
    ks = rng.choice(len(wk_keys), len(wk_keys), replace=True)
    sample = np.concatenate([wk_groups[wk_keys[k]] for k in ks])
    means[i] = sample.mean()
ci = np.percentile(means, [2.5, 97.5])
out.append(f"- pooled premium_obl: mean={con.premium_obl.mean():.3f} CI=[{ci[0]:.3f}, {ci[1]:.3f}] "
           f"({'排除0' if ci[1] < 0 or ci[0] > 0 else '含0'}) 周数={len(wk_keys)}")

# ---- E. 地板统计(P0-2) ----
out.append("\n## E. 清算价=0.01 地板占比(売入札底価)")
for d_, g in con.groupby("direction"):
    fl = (g.auction_price <= 0.011).mean()
    out.append(f"- {d_}: {fl:.1%} (n={len(g)})")

# ---- F. FY2026 売入札改革前后(叙述级,n 小) ----
out.append("\n## F. FY2025 vs FY2026(売入札価格新公式 2026 年度起适用+経過措置终了, joint shift)")
for fy in [2025, 2026]:
    g = con[con.FY == fy]
    out.append(f"- FY{fy}: premium_obl mean={g.premium_obl.mean():.3f} median={g.premium_obl.median():.3f} "
               f"floor 占比={(g.auction_price <= 0.011).mean():.1%} n={len(g)}")

with open(f"{BASE}/results/analysis_v2.md", "w") as f:
    f.write("\n".join(out) + "\n")
print("\n".join(out))
