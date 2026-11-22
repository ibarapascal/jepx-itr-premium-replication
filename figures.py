"""Figures 1 and 2, drawn at final print width (174 mm) from results/panel.csv and results/event.csv.

Figure 1  clearing price and realized spread (obligation measure), four-week moving averages over
          contracted weeks, six directions listed in 2019; lines break across uncontracted weeks
Figure 2  auction-date series, legacy directions excluding Tokyo->Chubu, April 2023 onward:
          (a) mean clearing price minus the price predicted from the pre-phase relation to the
          trailing spread, Shikoku directions and the other three separately; (b) mean offered
          capacity per product, coloured by phase; dotted and dashed lines mark the first
          transition-phase and formula-phase auctions
Outputs: figures/fig{1,2}.pdf and .png
"""
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")
BASE = os.path.dirname(os.path.abspath(__file__))
MM = 1 / 25.4
W = 174 * MM
C_PRICE, C_REAL, C_ALT, C_GREY = "#0072B2", "#D55E00", "#009E73", "#999999"  # Okabe-Ito
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "savefig.bbox": "standard"})
LEGACY_ORDER = ["Chubu→Tokyo", "Shikoku→Kansai", "Shikoku→Chugoku", "Kyushu→Chugoku", "Tohoku→Hokkaido", "Tokyo→Chubu"]
TC = "Tokyo→Chubu"
PHASE_COL = {"pre": C_GREY, "transition": C_ALT, "formula": C_PRICE}


def save(fig, name):
    os.makedirs(f"{BASE}/figures", exist_ok=True)
    fig.savefig(f"{BASE}/figures/{name}.pdf")
    fig.savefig(f"{BASE}/figures/{name}.png", dpi=300)
    w, h = fig.get_size_inches()
    print(f"{name}: {w / MM:.0f} x {h / MM:.0f} mm")


def fig1(p):
    q = p[p.legacy & p.elapsed].sort_values("start")
    fig, axes = plt.subplots(3, 2, figsize=(W, 150 * MM), sharex=True, layout="constrained")
    for ax, d in zip(axes.flat, LEGACY_ORDER):
        sub = q[q.direction == d].set_index("start")
        price = sub.price.where(sub.contracted)
        real = sub.R_obl.where(sub.contracted)
        pm = price.rolling(4, min_periods=1).mean().where(sub.contracted)
        rm = real.rolling(4, min_periods=1).mean().where(sub.contracted)
        ax.plot(pm.index, pm, color=C_PRICE, lw=1.0, label="Clearing price")
        ax.plot(rm.index, rm, color=C_REAL, lw=1.0, label="Realized spread")
        ax.fill_between(pm.index, pm, rm, where=(rm > pm).fillna(False), color=C_REAL, alpha=0.15, lw=0, label="Spread above price")
        ax.axvline(pd.Timestamp("2026-04-01"), color=C_GREY, lw=0.7, ls="--")
        ax.axhline(0, color=C_GREY, lw=0.4)
        pre = sub[(sub.phase == "pre") & sub.contracted]
        ax.set_title(d, loc="left")
        ax.set_title(f"pre-phase mean {pre.pi_obl.mean():+.2f}".replace("-", "−"), loc="right", color="#444444")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=3, frameon=False)
    fig.supylabel("yen/kWh (four-week moving average over contracted weeks)", fontsize=7.5)
    save(fig, "fig1")


def fig2(ev, grp):
    ev = ev.copy(); grp = grp.copy()
    ev["auction_date"] = pd.to_datetime(ev.auction_date)
    grp["auction_date"] = pd.to_datetime(grp.auction_date)
    fig, (a, b) = plt.subplots(2, 1, figsize=(W, 95 * MM), sharex=True, layout="constrained", height_ratios=[1.3, 1])
    a.plot(grp.auction_date, grp.excess_shikoku, "o-", color=C_REAL, ms=3, lw=0.8, label="Shikoku→Kansai and Shikoku→Chugoku")
    a.plot(grp.auction_date, grp.excess_other, "s-", color=C_PRICE, ms=3, lw=0.8, label="Chubu→Tokyo, Kyushu→Chugoku, Tohoku→Hokkaido")
    for ax in (a, b):
        ax.axvline(pd.Timestamp("2026-02-10"), color=C_GREY, lw=0.6, ls=":")
        ax.axvline(pd.Timestamp("2026-04-08"), color=C_GREY, lw=0.6, ls="--")
    a.axhline(0, color=C_GREY, lw=0.5)
    a.set_ylabel("Price minus predicted\n(yen/kWh)")
    a.set_title("(a) Mean clearing price minus price predicted from the pre-phase relation", loc="left")
    a.legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=2, frameon=False)
    for ph, g in ev.groupby("phase"):
        b.bar(g.auction_date, g.offer_mw_mean, width=20, color=PHASE_COL[ph])
    b.set_ylabel("Mean offered MW\nper product")
    b.set_title("(b) Mean offered capacity per product, five informative legacy directions", loc="left")
    b.set_xlabel("Auction date")
    save(fig, "fig2")


if __name__ == "__main__":
    panel = pd.read_csv(f"{BASE}/results/panel.csv", parse_dates=["auction_date", "start", "end"])
    fig1(panel)
    fig2(pd.read_csv(f"{BASE}/results/event.csv"), pd.read_csv(f"{BASE}/results/event_groups.csv"))
