"""P-1 pilot 图: 全連系線 auction 清算价 vs 実現値差(obligation 口径)序列。
输出: figures/fig_pilot_premium.png
"""
import os

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.rcParams["font.family"] = ["Hiragino Sans", "Arial Unicode MS", "sans-serif"]
BASE = os.path.dirname(os.path.abspath(__file__))

res = pd.read_csv(f"{BASE}/results/premium_series.csv", parse_dates=["start"])
con = res[res.auction_price.notna()].sort_values("start")

DIRS = ["東北 -> 北海道", "東京 -> 中部", "中部 -> 東京",
        "四国 -> 関西", "四国 -> 中国", "九州 -> 中国"]
C_AUC, C_REAL = "#0072B2", "#D55E00"  # colorblind-safe

fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
for ax, d in zip(axes.flat, DIRS):
    sub = con[con.direction == d].set_index("start")
    r4 = sub[["auction_price", "realized_obl"]].rolling(4, min_periods=1).mean()
    ax.plot(r4.index, r4.auction_price, color=C_AUC, lw=1.4, label="約定価格(4週移動平均)")
    ax.plot(r4.index, r4.realized_obl, color=C_REAL, lw=1.4, label="実現エリア間値差(同)")
    ax.fill_between(r4.index, r4.auction_price, r4.realized_obl,
                    where=r4.realized_obl > r4.auction_price,
                    color=C_REAL, alpha=0.15, linewidth=0)
    prem = sub.premium_obl.mean()
    ax.set_title(f"{d}  (mean premium {prem:+.2f} 円/kWh, n={len(sub)})", fontsize=10)
    ax.axhline(0, color="gray", lw=0.5)
    ax.tick_params(labelsize=8)
axes[0, 0].legend(fontsize=8, loc="upper left")
fig.suptitle("間接送電権 週次商品: auction 清算価格 vs 実現エリア間値差 (FY2019–2026, obligation 口径)",
             fontsize=12)
fig.supylabel("円/kWh")
fig.tight_layout()
os.makedirs(f"{BASE}/figures", exist_ok=True)
fig.savefig(f"{BASE}/figures/fig_pilot_premium.png", dpi=150)
print("saved figures/fig_pilot_premium.png")
