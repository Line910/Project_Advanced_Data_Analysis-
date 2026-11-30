"""Raw data: download once, then always read the saved files.

Code written with the help of Claude (to be declared in the report).
"""
from pathlib import Path

import pandas as pd

RAW = Path("data/raw")
START, END = "2015-01-01", "2022-01-01"  # END is exclusive
TICKERS = {"^FTSE": "FTSE 100", "^GDAXI": "DAX", "^FCHI": "CAC 40",
           "^SSMI": "SMI", "^GSPC": "S&P 500", "^N225": "Nikkei 225"}
FRED_FX = {"GBP_USD": "DEXUSUK", "EUR_USD": "DEXUSEU",
           "USD_JPY": "DEXJPUS", "USD_CHF": "DEXSZUS"}


def fred_series(series_id):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    frame = pd.read_csv(url, parse_dates=["observation_date"])
    series = pd.to_numeric(frame.set_index("observation_date")[series_id],
                           errors="coerce")
    series.index.name = "Date"
    return series[(series.index >= START) & (series.index < END)]


def download_raw(refresh=False):
    """Download the raw data unless it is already saved (keeps results stable)."""
    files = [RAW / name for name in ("markets.csv", "fx.csv", "vix.csv")]
    if all(f.exists() for f in files) and not refresh:
        print("Raw data already saved: nothing downloaded.")
        return
    import yfinance as yf

    RAW.mkdir(parents=True, exist_ok=True)
    markets = yf.download(list(TICKERS), start=START, end=END, interval="1d",
                          auto_adjust=False, progress=False)
    assert markets["Close"].notna().sum().min() > 1500, "Yahoo download incomplete"
    fx = pd.DataFrame({name: fred_series(sid) for name, sid in FRED_FX.items()})
    vix = fred_series("VIXCLS").rename("VIX")
    markets.to_csv(files[0])
    fx.to_csv(files[1])
    vix.to_csv(files[2])
    print("Raw data downloaded and saved in", RAW)


def load_markets():
    return pd.read_csv(RAW / "markets.csv", header=[0, 1], index_col=0,
                       parse_dates=True)


def load_fx():
    """Four FRED series plus the three sterling cross rates."""
    fx = pd.read_csv(RAW / "fx.csv", index_col=0, parse_dates=True)
    fx["GBP_EUR"] = fx["GBP_USD"] / fx["EUR_USD"]
    fx["GBP_JPY"] = fx["GBP_USD"] * fx["USD_JPY"]
    fx["GBP_CHF"] = fx["GBP_USD"] * fx["USD_CHF"]
    return fx


def load_vix():
    return pd.read_csv(RAW / "vix.csv", index_col=0, parse_dates=True)["VIX"]
