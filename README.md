# Forecasting UK stock-market volatility: Brexit and COVID-19

Advanced Data Analytics, HEC Lausanne, Autumn 2026 — **Line Archambeau**

**Question.** Do international financial indicators improve forecasts of FTSE 100
volatility over the next five trading days, and did the two crises differ in
magnitude, persistence and international transmission?

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
Tested with Python 3.14.6 on macOS.
```

Run the notebooks in order, each in a freshly started kernel. Notebook 00 needs
an internet connection; the later notebooks only read saved files.

Tested on macOS (Python 3.14.6) and on the course's Nuvolos workspace
(Python 3.12); both give identical results.

**On Nuvolos**, run the notebooks from a terminal opened in the project folder,
for example:

```bash
for nb in 0*.ipynb; do jupyter nbconvert --to notebook --execute --inplace "$nb" || break; done
```

(Opening them directly in Nuvolos's Jupyter starts the kernel in another folder,
so the project's `.py` modules are not found.)

| Notebook | Stage | Approximate time |
|---|---|---|
| `00_data_collection` | download and save the raw data | < 1 min |
| `01_data_preparation` | alignment, variables, target | < 1 min |
| `02_exploratory_analysis` | descriptive statistics and figures | 1 min |
| `03_walk_forward` | HAR and random forest forecasts | 3 min |
| `04_significance` | Diebold–Mariano tests, bootstrap | < 1 min |
| `05_magnitude_persistence` | size and duration of the crises | < 1 min |
| `06_transmission` | spillovers between markets | < 1 min |
| `07_neural_network` | neural network forecasts and tests | 2–3 min |
| `08_robustness` | robustness checks | 4–5 min |

The whole pipeline takes about 15–20 minutes; no GPU is needed.

## Structure

- `*.py` — functions shared by the notebooks
- `data/raw/` — downloaded data (written once by notebook 00, not in the repository)
- `data/processed/` — modelling datasets (written by notebook 01)
- `results/` — tables and figures
- `results/paper/` — LaTeX tables and figure used in the paper (written by
  notebooks 05 to 08 through `paper_tables.py`)

## Data

| Data | Source |
|---|---|
| FTSE 100, DAX, CAC 40, SMI, S&P 500, Nikkei 225 | Yahoo Finance, via `yfinance` |
| Exchange rates (`DEXUSUK`, `DEXUSEU`, `DEXJPUS`, `DEXSZUS`) | FRED |
| VIX (`VIXCLS`) | FRED (originally Cboe) |

### Data licence and access

The data files are **not included** in this repository because the providers'
terms do not allow redistribution. Running `00_data_collection.ipynb` downloads
them into `data/raw/` (internet connection required).

- **Equity indices** (Yahoo Finance, via `yfinance`): Yahoo's terms of use apply;
  the data are for personal, non-commercial use and are not redistributed here.
  `yfinance` is an independent open-source library (Apache 2.0) not affiliated
  with Yahoo.
- **VIX** (`VIXCLS`): © Chicago Board Options Exchange, Inc., reprinted on FRED
  with permission. Retrieved from FRED, Federal Reserve Bank of St. Louis,
  https://fred.stlouisfed.org/series/VIXCLS.
- **Exchange rates** (`DEXUSUK`, `DEXUSEU`, `DEXJPUS`, `DEXSZUS`): Board of
  Governors of the Federal Reserve System (US), H.10 Foreign Exchange Rates,
  retrieved from FRED, Federal Reserve Bank of St. Louis,
  https://fred.stlouisfed.org/.

Data were downloaded on 14 December 2026 for the period 1 January 2015 –
31 December 2021. A later download may differ slightly if a provider revises its
history; the results in `results/` are those reported in the paper.

## Use of AI tools

A large part of the code was generated with Claude (Anthropic). Details are given
in the appendix of the report.
