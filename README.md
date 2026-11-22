# Replication package: Auction discounts without financial arbitrage — the pricing of Japan's indirect transmission rights

Data and code that reproduce every table, figure, and number in the paper (version 2.0, data snapshot 22 November 2026). Version 1.x accompanied the July 2026 working paper.

## Reproduce

```bash
pip install pandas numpy statsmodels scipy matplotlib
python3 fetch_data.py        # skips files already in data/; --refresh downloads a new snapshot
python3 build_panel.py       # product-level panel -> results/panel.csv, results/annual.csv
python3 analysis.py          # every number -> results/numbers.json; tables -> results/tables.md; results/event.csv
python3 figures.py           # Figures 1 and 2 -> figures/
```

Python 3.10 or later. The full sequence runs in a few seconds on a laptop. `analysis.py` fixes the bootstrap seed, so reruns are identical.

## Contents

| Path | Description |
|---|---|
| `fetch_data.py` | Downloads the two public JEPX datasets, one CSV per fiscal year from FY2019 |
| `data/tr_*.csv` | Indirect transmission right auction results, weekly and annual products |
| `data/spot_*.csv` | Day-ahead half-hourly zonal prices |
| `data/SNAPSHOT.txt` | Retrieval date of the snapshot |
| `build_panel.py` | Realized spreads over each delivery week (full-settlement, option, and negative-part payoffs), ex post premia, trailing spreads, phases, elapsed flags, and the reconstructed formula offer price |
| `analysis.py` | Existence, shape and break-even coverage, Mincer-Zarnowitz, pricing regimes, risk loading, selection, money flows, same-season comparison and level test, auction-date excess series, formula offer price test, legacy versus newly listed directions, counterfactual offer prices, annual products |
| `figures.py` | Figures 1 and 2 at print width |
| `results/` | `panel.csv`, `annual.csv`, `numbers.json`, `tables.md`, `event.csv` |

## Where each result comes from

Products are split by auction rules and delivery date into three phases (`phase` in `results/panel.csv`): `pre` (0.01 minimum offer price, delivered before 1 April 2026), `transition` (0.01 minimum offer price, auctioned in February-March 2026, delivered from April 2026), and `formula` (auctioned under the formula offer price from April 2026).

| Paper | Key prefix in `results/numbers.json` | Table in `results/tables.md` |
|---|---|---|
| Table 2, Section 3 | `t2_`, `pre_`, `select_` | Table 2 |
| Section 5.1 | `exist_`, `mz_` | — |
| Table 3, Section 5.2 | `regime_` | Table 3 |
| Section 5.3 | `risk_` | Table 4 |
| Table 4, Section 5.4 | `flow_`, `transition_` | Table 5 |
| Table 5, Section 6.1 | `season_`, `level_` | Table 6 |
| Figure 2, Section 6.2 | `event_` (series in `results/event.csv`) | — |
| Section 6.3 | `floor26_` | — |
| Table 6, Section 6.4 | `fy26_`, `annual_` | Table 7, Annual products |
| Table 7, Section 7.2 | `cf_` | Table 8 |

## Data source and terms

All raw data are public market data published by the Japan Electric Power Exchange (JEPX, https://www.jepx.jp). JEPX terms require source attribution, which this notice provides. The snapshot is archived here because the exchange's web interface may change; `fetch_data.py` re-downloads current data from the same endpoints. Auction files list directions and product descriptions in Japanese; `build_panel.py` maps zone names to English.

## Citation

Archived on Zenodo. The concept DOI [10.5281/zenodo.21435314](https://doi.org/10.5281/zenodo.21435314) resolves to the latest version; `CITATION.cff` gives the citation.

## License

Code: MIT (see LICENSE). Data files in `data/`: redistributed public JEPX market data with attribution; original terms apply.
