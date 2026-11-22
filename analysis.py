"""Every number reported in the paper, computed from results/panel.csv and the raw spot file.

Outputs
  results/numbers.json  flat key -> value map; each key is named after what it measures
  results/tables.md     the paper's tables in readable form
  results/event.csv     auction-date series for the event-time figure

Samples (phases are defined in build_panel.py)
  pre       phase "pre": 0.01 floor, delivered before 1 April 2026; six directions listed in 2019
            ("legacy"), elapsed and contracted
  pre_x     pre without Tokyo->Chubu (reverse-flow direction, 93% at the floor; Section 4.1)
  season    delivery weeks starting between 30 May and 14 November of the same calendar year, the
            span covered by elapsed formula-phase weeks, so every year is compared over the same weeks
Measures: pi = price - R (ex post premium; negative = rights sold below their payoff). R_opt is the
payoff if every positive half-hour is settled; price / R_opt is the break-even coverage.
Inference: standard errors clustered on auction date; bootstraps resample auction dates or delivery
weeks; seed fixed below.
"""
import json
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from build_panel import load_spot

BASE = os.path.dirname(os.path.abspath(__file__))
SEED = 20261122
TC = "Tokyo→Chubu"
KWH = 1000 * 168  # kWh per MW-week
N, T = {}, []


def put(key, value, nd=3):
    if isinstance(value, (bool, np.bool_, int, np.integer)):
        N[key] = int(value)
    elif isinstance(value, (float, np.floating)):
        N[key] = None if np.isnan(value) else round(float(value), nd)
    else:
        N[key] = value


def cl(y, X, groups):
    X = sm.add_constant(X, has_constant="add")
    return sm.OLS(y.astype(float), X.astype(float)).fit(cov_type="cluster", cov_kwds={"groups": groups})


def mean_t(d, col):
    m = cl(d[col], pd.DataFrame(index=d.index), d.auction_date)
    return d[col].mean(), m.tvalues.iloc[0], m.bse.iloc[0]


def fe(d, cols, cats):
    return pd.get_dummies(d[cols + cats], columns=cats, drop_first=True, dtype=float)


def bn(d, col):
    return (d[col] * d.vol_mw).sum() * KWH / 1e9


def main():
    rng = np.random.default_rng(SEED)
    p = pd.read_csv(f"{BASE}/results/panel.csv", parse_dates=["auction_date", "start", "end"])
    p["floor001"] = p.price <= 0.011
    p["horizon_w"] = (p.start - p.auction_date).dt.days / 7
    p["log_offer"] = np.log(p.offer_mw.clip(lower=1))
    p["gain_obl"] = -p.pi_obl  # payoff minus price, per kWh
    p["gain_opt"] = -p.pi_opt
    md = p.start.dt.month * 100 + p.start.dt.day
    p["season"] = (md >= 530) & (md <= 1114) & (p.start.dt.year == p.delivery_fy)
    allpre = p[(p.phase == "pre") & p.legacy & p.elapsed]
    pre = allpre[allpre.contracted].copy()
    pre_x = pre[pre.direction != TC].copy()

    # ---------- sample ----------
    put("panel_weekly_products", len(p)); put("panel_elapsed_products", int(p.elapsed.sum()))
    put("slots_per_week", 336); put("panel_directions", p.direction.nunique())
    put("pre_products", len(allpre)); put("pre_contracted", len(pre)); put("pre_contract_rate", len(pre) / len(allpre))
    put("pre_xTC_contracted", len(pre_x)); put("pre_auction_dates", pre.auction_date.nunique())
    put("pre_floor_share", pre.floor001.mean()); put("pre_x_floor_share", pre_x.floor001.mean())
    put("pre_last_delivery_end", str(allpre.end.max().date()))
    tr = p[(p.phase == "transition") & p.legacy]
    put("transition_products", len(tr)); put("transition_auction_dates", ", ".join(sorted(tr.auction_date.dt.strftime("%Y-%m-%d").unique())))
    put("transition_first_delivery", str(tr.start.min().date())); put("transition_last_delivery", str(tr.end.max().date()))
    f26 = p[(p.phase == "formula") & p.elapsed]
    put("formula_first_auction", str(p[p.phase == "formula"].auction_date.min().date()))
    put("formula_last_auction", str(p[p.phase == "formula"].auction_date.max().date()))
    put("formula_first_week_start", str(f26.start.min().date())); put("formula_last_week_start", str(f26.start.max().date()))
    put("formula_last_week_end", str(f26.end.max().date()))
    put("formula_products", int((p.phase == "formula").sum())); put("formula_elapsed", len(f26))

    # ---------- Table 2 ----------
    T.append("## Table 2 (pre phase, legacy directions)\n| Direction | Products | Contract rate | Mean offered MW | Mean price | Floor share | R_obl | R_opt | pi_obl |\n|---|---|---|---|---|---|---|---|---|")
    for d, g in allpre.groupby("direction"):
        gc = g[g.contracted]
        k = d.replace("→", "_to_")
        T.append(f"| {d} | {len(g)} | {len(gc)/len(g):.1%} | {g.offer_mw.mean():.0f} | {gc.price.mean():.3f} | {gc.floor001.mean():.1%} | "
                 f"{gc.R_obl.mean():.3f} | {gc.R_opt.mean():.3f} | {gc.pi_obl.mean():+.3f} |")
        for kk, v in [("products", len(g)), ("contract_rate", len(gc) / len(g)), ("offer_mw_mean", g.offer_mw.mean()),
                      ("price", gc.price.mean()), ("floor_share", gc.floor001.mean()), ("R_obl", gc.R_obl.mean()),
                      ("R_opt", gc.R_opt.mean()), ("pi_obl", gc.pi_obl.mean())]:
            put(f"t2_{k}_{kk}", v)
    put("pre_cong_mean", pre.congested_share.mean()); put("pre_cong_sd", pre.congested_share.std())
    put("pre_TC_vol_median_mw", pre[pre.direction == TC].vol_mw.median(), 0)

    # ---------- existence, shape, break-even coverage ----------
    for tag, d in [("x", pre_x), ("all", pre)]:
        for k in ["obl", "opt"]:
            m, t, _ = mean_t(d, f"pi_{k}")
            put(f"exist_{tag}_{k}_mean", m); put(f"exist_{tag}_{k}_t", t, 2)
        put(f"exist_{tag}_breakeven", d.price.mean() / d.R_opt.mean())
        put(f"exist_{tag}_price_over_Robl", d.price.mean() / d.R_obl.mean())
        put(f"exist_{tag}_volw_obl", np.average(d.pi_obl, weights=d.vol_mw))
        put(f"exist_{tag}_volw_opt", np.average(d.pi_opt, weights=d.vol_mw))
    q = pre_x.pi_obl.quantile([.1, .25, .5, .75, .9]).values
    for lab, v in zip(["q10", "q25", "q50", "q75", "q90"], q):
        put(f"exist_x_obl_{lab}", v)
    put("exist_x_obl_trim5", stats.trim_mean(pre_x.pi_obl, 0.05))
    put("exist_x_share_opt_negative", (pre_x.pi_opt < 0).mean())
    weeks = pre_x.start.unique()
    by = {w: g.pi_obl.values for w, g in pre_x.groupby("start")}
    draws = [np.concatenate([by[w] for w in rng.choice(weeks, len(weeks))]).mean() for _ in range(2000)]
    put("exist_x_obl_ci_lo", np.percentile(draws, 2.5)); put("exist_x_obl_ci_hi", np.percentile(draws, 97.5))
    put("exist_x_blocks", len(weeks))
    by2 = {w: (g.price.sum(), g.R_opt.sum()) for w, g in pre_x.groupby("start")}
    be = []
    for _ in range(2000):
        pick = rng.choice(weeks, len(weeks))
        a = np.array([by2[w] for w in pick])
        be.append(a[:, 0].sum() / a[:, 1].sum())
    put("exist_x_breakeven_ci_lo", np.percentile(be, 2.5)); put("exist_x_breakeven_ci_hi", np.percentile(be, 97.5))
    adates = pre_x.auction_date.unique()
    bya = {a: (g.price.sum(), g.R_opt.sum()) for a, g in pre_x.groupby("auction_date")}
    be2 = []
    for _ in range(2000):
        a_ = np.array([bya[a] for a in rng.choice(adates, len(adates))])
        be2.append(a_[:, 0].sum() / a_[:, 1].sum())
    put("exist_x_breakeven_adate_ci_lo", np.percentile(be2, 2.5)); put("exist_x_breakeven_adate_ci_hi", np.percentile(be2, 97.5))
    yrs = sorted(pre_x.delivery_fy.unique())
    loo = [pre_x[pre_x.delivery_fy != y].price.mean() / pre_x[pre_x.delivery_fy != y].R_opt.mean() for y in yrs]
    put("exist_x_breakeven_loo_min", min(loo)); put("exist_x_breakeven_loo_max", max(loo))
    put("exist_dirs_gain_exceeds_price", int(sum((g.gain_obl.mean() > g.price.mean()) for _, g in pre_x.groupby("direction"))))

    # ---------- Mincer-Zarnowitz ----------
    m = cl(pre_x.R_obl, pre_x[["price"]], pre_x.auction_date)
    f = m.f_test((np.eye(2), np.array([0, 1])))
    put("mz_a", m.params.iloc[0]); put("mz_a_se", m.bse.iloc[0]); put("mz_b", m.params.iloc[1]); put("mz_b_se", m.bse.iloc[1])
    put("mz_r2", m.rsquared, 2); put("mz_F", float(f.fvalue), 1); put("mz_p", float(f.pvalue), 4)

    # ---------- regimes ----------
    T.append("\n## Table 3 regimes (pre_x)\n| Regime | n | pi_obl | t | R_obl | price/R_opt | transfer bn |\n|---|---|---|---|---|---|---|")
    for reg, g in [("floor", pre_x[pre_x.floor001]), ("comp", pre_x[~pre_x.floor001])]:
        mm, t, _ = mean_t(g, "pi_obl")
        put(f"regime_{reg}_n", len(g)); put(f"regime_{reg}_pi_obl", mm); put(f"regime_{reg}_t", t, 2)
        put(f"regime_{reg}_R_obl", g.R_obl.mean()); put(f"regime_{reg}_breakeven", g.price.mean() / g.R_opt.mean())
        put(f"regime_{reg}_transfer_bn", bn(g, "gain_obl"), 2)
        T.append(f"| {reg} | {len(g)} | {mm:+.3f} | {t:.2f} | {g.R_obl.mean():.3f} | {g.price.mean()/g.R_opt.mean():.2f} | {bn(g,'gain_obl'):.2f} |")
    put("regime_comp_transfer_share", N["regime_comp_transfer_bn"] / (N["regime_comp_transfer_bn"] + N["regime_floor_transfer_bn"]), 2)
    pre_x["comp"] = (~pre_x.floor001).astype(float)
    ma = cl(pre_x.pi_obl, fe(pre_x, ["comp"], ["direction", "FY"]), pre_x.auction_date)
    put("regime_addFE_comp_coef", ma.params["comp"], 2); put("regime_addFE_comp_se", ma.bse["comp"], 2)
    cells = pre_x.direction + pre_x.FY.astype(str)
    mc = cl(pre_x.pi_obl, pd.concat([pre_x[["comp"]], pd.get_dummies(cells, drop_first=True, dtype=float)], axis=1), pre_x.auction_date)
    put("regime_cellFE_comp_coef", mc.params["comp"], 2); put("regime_cellFE_comp_se", mc.bse["comp"], 2)

    # ---------- risk loading ----------
    spot = load_spot()
    daily = {}
    for d in pre.direction.unique():
        a, b = d.split("→")
        daily[d] = ((spot[b] - spot[a]) > 0.005).groupby(spot.index.normalize()).mean()

    def exante(r, days):
        w = daily[r.direction].loc[r.auction_date - pd.Timedelta(days=days): r.auction_date - pd.Timedelta(days=1)]
        return w.mean() if len(w) >= days // 2 else np.nan

    for days in [28, 56, 84]:
        pre[f"cong{days}"] = pre.apply(lambda r: exante(r, days), axis=1)
    rl = pre.dropna(subset=["cong56"])
    put("risk_n", len(rl)); put("risk_dropped", len(pre) - len(rl))
    T.append("\n## Table 4 risk loading (cong56, horizon, log offer, FY FE, direction FE; auction-date clusters)")
    for tag, d in [("all", rl), ("x", rl[rl.direction != TC])]:
        Xr = fe(d, ["cong56", "horizon_w", "log_offer"], ["FY", "direction"])
        put(f"risk_{tag}_n", len(d))
        for y in ["price", "R_obl", "R_opt", "pi_obl", "pi_opt"]:
            m = cl(d[y], Xr, d.auction_date)
            put(f"risk_{tag}_{y}_b", m.params["cong56"]); put(f"risk_{tag}_{y}_se", m.bse["cong56"])
            T.append(f"- {tag} {y}: {m.params['cong56']:+.3f} ({m.bse['cong56']:.3f})")
        put(f"risk_{tag}_ratio_obl", N[f"risk_{tag}_price_b"] / N[f"risk_{tag}_R_obl_b"], 2)
        put(f"risk_{tag}_ratio_opt", N[f"risk_{tag}_price_b"] / N[f"risk_{tag}_R_opt_b"], 2)
        mh = cl(d.price, Xr, d.auction_date)
        put(f"risk_{tag}_horizon_b", mh.params["horizon_w"], 4); put(f"risk_{tag}_horizon_se", mh.bse["horizon_w"], 4)
    d = rl[rl.direction != TC]
    Xc = sm.add_constant(fe(d, ["cong56", "horizon_w", "log_offer"], ["FY", "direction"])).astype(float)
    dates = d.auction_date.unique()
    idx = {a: np.where(d.auction_date.values == a)[0] for a in dates}
    ratios = []
    for _ in range(999):
        ii = np.concatenate([idx[a] for a in rng.choice(dates, len(dates))])
        bp = np.linalg.lstsq(Xc.values[ii], d.price.values[ii], rcond=None)[0][1]
        br = np.linalg.lstsq(Xc.values[ii], d.R_obl.values[ii], rcond=None)[0][1]
        ratios.append(bp / br)
    put("risk_x_ratio_ci_lo", np.percentile(ratios, 2.5), 2); put("risk_x_ratio_ci_hi", np.percentile(ratios, 97.5), 2)
    for days in [28, 84]:
        dd = pre[pre.direction != TC].dropna(subset=[f"cong{days}"])
        Xr2 = fe(dd, [f"cong{days}", "horizon_w", "log_offer"], ["FY", "direction"])
        mp = cl(dd.price, Xr2, dd.auction_date); mr = cl(dd.R_obl, Xr2, dd.auction_date)
        put(f"risk_x_w{days}_ratio", mp.params[f"cong{days}"] / mr.params[f"cong{days}"], 2)

    # ---------- selection ----------
    cells_all = allpre.direction + allpre.FY.astype(str)
    ms = cl(allpre.R_obl, pd.concat([allpre[["contracted"]].astype(float), pd.get_dummies(cells_all, drop_first=True, dtype=float)], axis=1), allpre.auction_date)
    put("select_coef", ms.params["contracted"]); put("select_se", ms.bse["contracted"])

    # ---------- money flows by delivery fiscal year (pre phase) ----------
    T.append("\n## Table 5 money flows, legacy directions excl. Tokyo→Chubu, by delivery fiscal year (billion yen)\n| Delivery FY | Revenue | Transfer, full coverage | Transfer, option bound | Transfer at 70% coverage | at 50% |\n|---|---|---|---|---|---|")
    pre_x["rev"] = pre_x.price
    pre_x["g70"] = 0.7 * pre_x.R_obl - pre_x.price
    pre_x["g50"] = 0.5 * pre_x.R_obl - pre_x.price
    cols = [("rev", "rev"), ("tr_obl", "gain_obl"), ("tr_opt", "gain_opt"), ("tr_70", "g70"), ("tr_50", "g50")]
    for fy, g in pre_x.groupby("delivery_fy"):
        T.append(f"| {fy} | " + " | ".join(f"{bn(g, c):.2f}" for _, c in cols) + " |")
        for k, c in cols:
            put(f"flow_{fy}_{k}", bn(g, c), 2)
    T.append("| Total | " + " | ".join(f"{bn(pre_x, c):.2f}" for _, c in cols) + " |")
    for k, c in cols:
        put(f"flow_pre_{k}", bn(pre_x, c), 2)
    put("flow_pre_recovery", N["flow_pre_rev"] / (N["flow_pre_rev"] + N["flow_pre_tr_obl"]), 2)

    # ---------- transition group ----------
    trx = p[(p.phase == "transition") & p.legacy & (p.direction != TC)]
    trc = trx[trx.contracted]
    put("transition_x_products", len(trx)); put("transition_x_contract_rate", trx.contracted.mean())
    put("transition_x_offer_mw_mean", trx.offer_mw.mean(), 0); put("transition_x_sold_offered", trx.vol_mw.fillna(0).sum() / trx.offer_mw.sum())
    put("transition_x_price", trc.price.mean()); put("transition_x_R_obl", trc.R_obl.mean())
    put("transition_x_ratio_trail", trc.price.mean() / trc.trail56.mean(), 2); put("transition_x_ratio_R", trc.price.mean() / trc.R_obl.mean(), 2)
    put("transition_x_tr_obl", bn(trc, "gain_obl"), 2); put("transition_x_rev", bn(trc.assign(rev=trc.price), "rev"), 2)

    # ---------- same-season comparison ----------
    se = p[p.season & p.elapsed & p.legacy & (p.direction != TC) & p.phase.isin(["pre", "formula"])].copy()
    se["rev"] = se.price.fillna(0)
    se["g"] = se.gain_obl.fillna(0)
    T.append("\n## Table 6 same season (delivery weeks starting 30 May – 14 November), legacy directions excl. Tokyo→Chubu\n"
             "| Delivery FY | Products | Contract rate | Mean offered MW | Sold/offered | Mean price | Mean trailing spread | Mean R_obl | Price/trailing | Price/R_obl | Break-even coverage | Revenue bn | Transfer bn |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for fy, g in se.groupby("delivery_fy"):
        gc = g[g.contracted]
        row = dict(n=len(g), contract_rate=g.contracted.mean(), offer_mw_mean=g.offer_mw.mean(),
                   sold_offered=g.vol_mw.fillna(0).sum() / g.offer_mw.sum(), price=gc.price.mean(), trail=gc.trail56.mean(),
                   R_obl=gc.R_obl.mean(), ratio_trail=gc.price.mean() / gc.trail56.mean(), ratio_R=gc.price.mean() / gc.R_obl.mean(),
                   breakeven=gc.price.mean() / gc.R_opt.mean(), rev=bn(g, "rev"), tr=bn(g, "g"), contracted=len(gc))
        for k, v in row.items():
            put(f"season_{fy}_{k}", v)
        T.append(f"| {fy} | {row['n']} | {row['contract_rate']:.0%} | {row['offer_mw_mean']:.0f} | {row['sold_offered']:.2f} | {row['price']:.3f} | "
                 f"{row['trail']:.3f} | {row['R_obl']:.3f} | {row['ratio_trail']:.2f} | {row['ratio_R']:.2f} | {row['breakeven']:.2f} | {row['rev']:.2f} | {row['tr']:.2f} |")
    pres = se[(se.delivery_fy <= 2025) & se.contracted]
    yr = pres.groupby("delivery_fy").apply(lambda g: g.price.mean() / g.trail56.mean())
    put("season_pre_ratio_trail_min", yr.min(), 2); put("season_pre_ratio_trail_max", yr.max(), 2)
    hi = se[se.contracted & (se.trail56 > 1)]
    hy = hi.groupby("delivery_fy").apply(lambda g: g.price.mean() / g.trail56.mean())
    for fy, v in hy.items():
        put(f"season_hi_{fy}_ratio_trail", v, 2)
    put("season_hi_pre_min", hy[hy.index <= 2025].min(), 2); put("season_hi_pre_max", hy[hy.index <= 2025].max(), 2)

    sc = se[se.contracted].dropna(subset=["trail56"]).copy()
    years = sorted(sc.delivery_fy.unique())

    def excess(test_year):
        train = sc[(sc.delivery_fy != test_year) & (sc.delivery_fy <= 2025)]
        test = sc[sc.delivery_fy == test_year]
        X = pd.get_dummies(train[["trail56", "direction"]], columns=["direction"], dtype=float)
        coef = np.linalg.lstsq(X.values, train.price.values, rcond=None)[0]
        Xt = pd.get_dummies(test[["trail56", "direction"]], columns=["direction"], dtype=float).reindex(columns=X.columns, fill_value=0)
        pred = Xt.values @ coef
        return test.price.mean() - pred.mean(), pred.mean(), test.price.mean()

    res = {y: excess(y) for y in years}
    for y, (e, pr, ac) in res.items():
        put(f"level_{y}_excess", e); put(f"level_{y}_pred", pr); put(f"level_{y}_actual", ac)
    ex = pd.Series({y: v[0] for y, v in res.items()})
    put("level_2026_rank", int((ex >= ex[2026]).sum())); put("level_years", len(ex))
    put("level_pre_excess_max", ex[ex.index <= 2025].max())

    # event series: excess of actual over predicted price per auction date; prediction from the pre-phase
    # relation of price to the trailing spread with direction and calendar-month effects
    allx = p[p.legacy & (p.direction != TC) & p.contracted].dropna(subset=["trail56"]).copy()
    allx["cm"] = allx.start.dt.month.astype(str)
    Xa = pd.get_dummies(allx[["trail56", "direction", "cm"]], columns=["direction", "cm"], dtype=float)
    trn = allx.phase == "pre"
    coef = np.linalg.lstsq(Xa[trn].values, allx.price[trn].values, rcond=None)[0]
    allx["pred"] = Xa.values @ coef
    allx["excess"] = allx.price - allx.pred
    put("event_model_n", int(trn.sum()))
    ev = p[p.legacy & (p.direction != TC) & (p.auction_date >= "2023-04-01")]
    rows = []
    for a, g in ev.groupby("auction_date"):
        gc = g[g.contracted]
        xa = allx[allx.auction_date == a]
        rows.append(dict(auction_date=a.date(), phase=g.phase.mode().iloc[0], products=len(g), offer_mw_mean=g.offer_mw.mean(),
                         sold_offered=g.vol_mw.fillna(0).sum() / g.offer_mw.sum(),
                         price_over_trail=gc.price.mean() / gc.trail56.mean() if len(gc) else np.nan,
                         price_mean=gc.price.mean(), trail_mean=gc.trail56.mean(),
                         excess=xa.excess.mean() if len(xa) else np.nan, pred=xa.pred.mean() if len(xa) else np.nan))
    evd = pd.DataFrame(rows)
    allx["shikoku"] = allx.direction.str.startswith("Shikoku")
    grp = allx[allx.auction_date >= "2023-04-01"].groupby(["auction_date", "shikoku"]).excess.mean().unstack()
    grp.columns = ["excess_other", "excess_shikoku"]
    grp.reset_index().to_csv(f"{BASE}/results/event_groups.csv", index=False)
    gpre = grp[grp.index < "2026-02-01"]
    put("group_other_pre_min", gpre.excess_other.min()); put("group_other_pre_max", gpre.excess_other.max())
    put("group_shikoku_pre_min", gpre.excess_shikoku.min()); put("group_shikoku_pre_max", gpre.excess_shikoku.max())
    for a_, r_ in grp[grp.index >= "2026-02-01"].iterrows():
        put(f"group_{a_.date()}_other", r_.excess_other); put(f"group_{a_.date()}_shikoku", r_.excess_shikoku)
    fx = allx[allx.phase == "formula"]
    for d, g in fx.groupby("direction"):
        put(f"event_formula_{d.replace('→', '_to_')}_excess", g.excess.mean())
        pr = allx[(allx.direction == d) & (allx.phase == "pre") & (allx.auction_date >= "2023-04-01")]
        put(f"event_pre_{d.replace('→', '_to_')}_excess_max", pr.groupby("auction_date").excess.mean().max())
    sc_pre = allx[(allx.direction == "Shikoku→Chugoku") & (allx.phase == "pre") & (allx.auction_date >= "2023-04-01")].groupby("auction_date").excess.mean()
    put("shikoku_chugoku_pre_auctions_above1", int((sc_pre > 1).sum()))
    put("event_formula_other_excess", fx[~fx.shikoku].excess.mean()); put("event_formula_shikoku_excess", fx[fx.shikoku].excess.mean())
    put("event_formula_shikoku_share", fx[fx.shikoku].excess.sum() / fx.excess.sum(), 2)
    sk = p[(p.direction == "Shikoku→Kansai") & (p.auction_date >= "2025-04-01") & (p.auction_date < "2026-01-01")]
    put("shikoku_kansai_fy25_auctions", sk.auction_date.nunique()); put("shikoku_kansai_fy25_offer_max", sk.offer_mw.max(), 0)
    for d in ["Shikoku→Kansai", "Kyushu→Chugoku"]:
        q = p[(p.direction == d)]
        put(f"offer_{d.replace('→', '_to_')}_2026-01", q[q.auction_date == "2026-01-22"].offer_mw.mean(), 0)
        put(f"offer_{d.replace('→', '_to_')}_2026-02", q[q.auction_date == "2026-02-25"].offer_mw.mean(), 0)
    apr = p[(p.phase == "transition") & p.legacy & (p.direction != TC) & p.contracted & (p.end <= "2026-04-17")]
    put("windfall_weeks_n", apr.start.nunique()); put("windfall_pi_obl", apr.pi_obl.mean()); put("windfall_ratio_R", apr.price.mean() / apr.R_obl.mean(), 2)
    put("windfall_tr_bn", bn(apr, "gain_obl"), 2)
    evd.to_csv(f"{BASE}/results/event.csv", index=False)
    late = evd[pd.to_datetime(evd.auction_date) >= "2025-04-01"]
    for ph in ["pre", "transition", "formula"]:
        q_ = late[late.phase == ph]
        put(f"event_{ph}_ratio_trail_mean", q_.price_over_trail.mean(), 2); put(f"event_{ph}_offer_mw_mean", q_.offer_mw_mean.mean(), 0)
        put(f"event_{ph}_sold_offered_mean", q_.sold_offered.mean(), 2); put(f"event_{ph}_auctions", len(q_))
        put(f"event_{ph}_excess_mean", q_.excess.mean())
    old_ = evd[(pd.to_datetime(evd.auction_date) < "2026-01-01") & (evd.phase == "pre")]
    put("event_pre_excess_max", old_.excess.max()); put("event_pre_excess_min", old_.excess.min()); put("event_pre_auctions_all", len(old_))
    pa = evd[evd.phase == "pre"]
    put("event_preall_excess_max", pa.excess.max()); put("event_preall_excess_min", pa.excess.min()); put("event_preall_auctions", len(pa))
    put("exist_x_fee_breakeven_shift", 0.01 / pre_x.R_opt.mean())
    for r in evd[pd.to_datetime(evd.auction_date) >= "2026-01-01"].itertuples():
        put(f"event_{r.auction_date}_ratio_trail", r.price_over_trail, 2); put(f"event_{r.auction_date}_offer_mw", r.offer_mw_mean, 0)
        put(f"event_{r.auction_date}_sold_offered", r.sold_offered, 2); put(f"event_{r.auction_date}_excess", r.excess)

    c26 = p[(p.phase == "formula") & p.contracted & p.offer_price_formula.notna()].copy()
    c26["at_floor"] = (c26.price - c26.offer_price_formula).abs() <= 0.015
    for tag, d in [("legacy", c26[c26.legacy & (c26.direction != TC)]), ("new", c26[~c26.legacy])]:
        put(f"floor26_{tag}_n", len(d)); put(f"floor26_{tag}_at_floor_n", int(d.at_floor.sum())); put(f"floor26_{tag}_at_floor_share", d.at_floor.mean())
        put(f"floor26_{tag}_price_mean", d.price.mean()); put(f"floor26_{tag}_formula_mean", d.offer_price_formula.mean())
        put(f"floor26_{tag}_price_over_formula_median", (d.price / d.offer_price_formula).median(), 1)
    lg = c26[c26.legacy & (c26.direction != TC)]
    put("floor26_legacy_within_1p5", int((lg.price <= 1.5 * lg.offer_price_formula).sum()))
    part = p[(p.phase == "formula") & p.contracted & (p.vol_mw < p.offer_mw - 1e-6)]
    put("floor26_partial_at_min", int((part.offer_price_formula <= 0.0101).sum()))
    put("floor26_partial_n", len(part)); put("floor26_partial_match", int(((part.price - part.offer_price_formula).abs() <= 0.015).sum()))

    T.append("\n## Table 7 formula phase, elapsed weeks, by direction\n| Direction | Listed | Products | Contract rate | Sold/offered | Mean offered MW | Mean price | Mean R_obl | pi_obl | Price/R_obl | Break-even coverage | Formula price |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    for d, g in f26.groupby("direction"):
        gc = g[g.contracted]
        k = d.replace("→", "_to_")
        ratio = gc.price.mean() / gc.R_obl.mean() if len(gc) and gc.R_obl.mean() > 0 else np.nan
        be_ = gc.price.mean() / gc.R_opt.mean() if len(gc) else np.nan
        T.append(f"| {d} | {'2019' if g.legacy.iloc[0] else '2026'} | {len(g)} | {g.contracted.mean():.0%} | {g.vol_mw.fillna(0).sum()/g.offer_mw.sum():.2f} | "
                 f"{g.offer_mw.mean():.0f} | {gc.price.mean():.3f} | {gc.R_obl.mean():.3f} | {gc.pi_obl.mean():+.3f} | {ratio:.2f} | {be_:.2f} | {g.offer_price_formula.mean():.3f} |")
        for kk, v in [("n", len(g)), ("contract_rate", g.contracted.mean()), ("sold_offered", g.vol_mw.fillna(0).sum() / g.offer_mw.sum()),
                      ("offer_mw_mean", g.offer_mw.mean()), ("price", gc.price.mean()), ("R_obl", gc.R_obl.mean()), ("pi_obl", gc.pi_obl.mean()),
                      ("ratio", ratio), ("breakeven", be_), ("formula_mean", g.offer_price_formula.mean())]:
            put(f"fy26_{k}_{kk}", v)
    e26 = f26[f26.contracted & (f26.direction != TC)].copy()
    for tag, d in [("legacy", e26[e26.legacy]), ("new", e26[~e26.legacy])]:
        mm, t, _ = mean_t(d, "pi_obl")
        put(f"fy26_{tag}_n", len(d)); put(f"fy26_{tag}_pi_obl", mm); put(f"fy26_{tag}_t", t, 2)
        put(f"fy26_{tag}_ratio_R", d.price.mean() / d.R_obl.mean(), 2); put(f"fy26_{tag}_ratio_trail", d.price.mean() / d.trail56.mean(), 2)
        put(f"fy26_{tag}_breakeven", d.price.mean() / d.R_opt.mean())
        put(f"fy26_{tag}_rev", bn(d.assign(rev=d.price), "rev"), 2); put(f"fy26_{tag}_tr_obl", bn(d, "gain_obl"), 2)
    e26["new"] = (~e26.legacy).astype(float)
    mn = cl(e26.pi_obl, e26[["new"]], e26.auction_date)
    put("fy26_new_minus_legacy", mn.params["new"]); put("fy26_new_minus_legacy_se", mn.bse["new"]); put("fy26_new_minus_legacy_t", mn.tvalues["new"], 2)
    wk = e26.groupby(["start", "new"]).pi_obl.mean().unstack().dropna()
    put("fy26_weeks_paired", len(wk)); put("fy26_weeks_new_deeper", (wk[1.0] < wk[0.0]).mean(), 2)
    byd = e26.groupby(["auction_date", "new"]).pi_obl.mean().unstack().dropna()
    put("fy26_adates", len(byd)); put("fy26_adates_new_lower", int((byd[1.0] < byd[0.0]).sum()))
    early = se[(se.delivery_fy == 2019) & se.contracted]
    put("fy19_season_ratio_R", early.price.mean() / early.R_obl.mean(), 2); put("fy19_season_ratio_trail", early.price.mean() / early.trail56.mean(), 2)

    T.append("\n## Table 8 counterfactual formula offer prices, bids held fixed\n| Sample | k | Products | Share where offer > price | Transfer carried by those products bn | Upper bound on transfer recaptured bn | Volume at risk |\n|---|---|---|---|---|---|---|")
    cfs = {"pre": pre_x[pre_x.formula_defined == True].copy(),
           "legacy26": e26[e26.legacy].copy(), "new26": e26[~e26.legacy].copy()}
    put("cf_pre_n", len(cfs["pre"])); put("cf_pre_first_delivery_fy", int(cfs["pre"].delivery_fy.min()))
    for name, d in cfs.items():
        tot = bn(d, "gain_obl")
        for k, lab in [(1 / 3, "k1"), (2 / 3, "k2"), (1.0, "k3")]:
            off = np.where(d.formula_base.isna(), 0.01, np.maximum(0.01, k * d.formula_base))
            bind = off > d.price + 0.015
            capt = np.clip(np.minimum(off, d.R_obl) - d.price, 0, None)
            share = bind.mean(); tr_b = (d.gain_obl * d.vol_mw)[bind].sum() * KWH / 1e9
            rec = (capt * d.vol_mw).sum() * KWH / 1e9
            vrisk = d.vol_mw[bind].sum() / d.vol_mw.sum()
            put(f"cf_{name}_{lab}_bind_share", share); put(f"cf_{name}_{lab}_transfer_bn", tr_b, 2)
            put(f"cf_{name}_{lab}_recapture_bn", rec, 2); put(f"cf_{name}_{lab}_vol_risk", vrisk)
            put(f"cf_{name}_{lab}_recapture_share", rec / tot if tot > 0 else np.nan, 2)
            put(f"cf_{name}_{lab}_retained_share", tr_b / tot if tot > 0 else np.nan, 2)
            T.append(f"| {name} | {k:.2f} | {len(d)} | {share:.0%} | {tr_b:.2f} | {rec:.2f} | {vrisk:.0%} |")
        put(f"cf_{name}_total_transfer_bn", tot, 2)

    ann = pd.read_csv(f"{BASE}/results/annual.csv", parse_dates=["auction_date", "start", "end"])
    T.append("\n## Annual products (FY2027 delivery)\n| Direction | Auction date | Offer MW | Price | Volume MW |\n|---|---|---|---|---|")
    for r in ann.itertuples():
        T.append(f"| {r.direction} | {r.auction_date:%Y-%m-%d} | {r.offer_mw} | {r.price} | {r.vol_mw} |")
        put(f"annual_{r.direction.replace('→', '_to_')}_price", r.price)
    put("annual_n", len(ann)); put("annual_contracted", int(ann.price.notna().sum())); put("annual_auction_date", str(ann.auction_date.min().date()))

    with open(f"{BASE}/results/numbers.json", "w") as f:
        json.dump(N, f, indent=1, ensure_ascii=False)
    with open(f"{BASE}/results/tables.md", "w") as f:
        f.write("\n".join(T) + "\n")
    print(f"{len(N)} numbers -> results/numbers.json; tables -> results/tables.md")


if __name__ == "__main__":
    main()
