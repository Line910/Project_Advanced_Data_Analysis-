# Forecasting UK stock-market volatility: Brexit and COVID-19

Advanced Data Analytics, HEC Lausanne, Autumn 2026 — **Line Archambeau**

**Question.** Do international financial indicators improve forecasts of FTSE 100
volatility over the next five trading days, and did the two crises differ in
magnitude, persistence and international transmission?

## How to run

Tested with Python 3.14.0 on macOS.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the notebooks in order, each in a fresh kernel.

| Notebook | Stage | Approximate time |
|---|---|---|
| `00_data_collection` | obtain the data | < 1 min |
| `01_data_preparation` | prepare the data | < 1 min |
| `02_exploratory_analysis` | explore | 1 min |
| `03_walk_forward` | forecasts | 3 min |
| `04_significance` | statistical tests | < 1 min |
| `05_magnitude_persistence` | crisis magnitude and persistence | < 1 min |
| `06_transmission` | spillovers between markets | < 1 min |
| `07_neural_network` | neural network forecasts | 2–3 min |
| `08_robustness` | robustness checks | 4–5 min |

Times are approximate; no GPU is needed.

## Structure

- `*.py` — functions shared by the notebooks
- `data/raw/` — downloaded data (written once by notebook 00)
- `data/processed/` — modelling datasets
- `results/` — tables and figures

## Data

| Data | Source |
|---|---|
| FTSE 100, DAX, CAC 40, SMI, S&P 500, Nikkei 225 | Yahoo Finance, via `yfinance` |
| Exchange rates (`DEXUSUK`, `DEXUSEU`, `DEXJPUS`, `DEXSZUS`) | FRED |
| VIX (`VIXCLS`) | FRED (originally Cboe) |

**Licence:** [to complete after checking the terms of each source]. The data files
are not included in the repository; notebook 00 downloads them. A later download
may differ slightly if a provider revises its history.

## Use of AI tools

A large part of the code was generated with Claude (Anthropic). Details are given
in the appendix of the report.
