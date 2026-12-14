""""Magnitude and persistence of the two crises (code generated with Claude, to be declared).

Volatility = RMS of the returns over the last 5 days (t-4 to t), each market
on its own trading calendar. Definitions taken from the initial analysis:
normal level = median over the 60 days before the crisis; return to normal =
5-day moving average below 125% of that level for several consecutive days.
"""
import numpy as np
import pandas as pd

from data_io import TICKERS, load_fx, load_markets
from evaluation import CRISES

NAMES = TICKERS


def load_prices():
    """Raw closing prices: six indices and GBP/USD."""
    markets = load_markets()
    prices = {name: markets["Close"][ticker].dropna()
              for ticker, name in NAMES.items()}
    prices["GBP/USD"] = load_fx()["GBP_USD"].dropna()
    return prices


def volatility(price):
    returns = price.pct_change().dropna() * 100
    return np.sqrt(returns.pow(2).rolling(5).mean()).dropna()


def days_to_recovery(vol, peak_date, threshold, run):
    """Days to recovery: days between the peak and the end of `run` consecutive calm days."""
    smooth = vol[vol.index > peak_date].rolling(5).mean()
    calm = (smooth < threshold).astype(int).rolling(run).sum() == run
    if not calm.any():
        return np.nan  
        # argmax = dernier jour de la premiere periode calme ; on recule au premier jour
    return int(np.argmax(calm.to_numpy())) - run + 2


def crisis_measures(price, start, end, baseline_days=60, level=1.25):
    vol = volatility(price)
    baseline = vol[vol.index < start].tail(baseline_days).median()
    window = vol.loc[start:end]
    peak_date = window.idxmax()
    before = price[price.index < start].iloc[-1]
    returns = price.pct_change() * 100
    return {
        "normal vol %": baseline,
        "peak vol %": window.max(),
        "peak / normal": window.max() / baseline,
        "mean / normal": window.mean() / baseline,
        "worst day %": returns.loc[start:end].min(),
        "max fall %": 100 * (price.loc[start:end].min() / before - 1),
        "peak date": peak_date.date(),
        "days (5 calm)": days_to_recovery(vol, peak_date, level * baseline, 5),
        "days (20 calm)": days_to_recovery(vol, peak_date, level * baseline, 20),
    }


def crisis_table(prices):
    rows = [{"crisis": crisis, "market": market,
             **crisis_measures(price, start, end)}
            for crisis, (start, end) in CRISES.items()
            for market, price in prices.items()]
    return pd.DataFrame(rows)


def sensitivity_table(prices):
    """Do the conclusions depend on the threshold and the reference period ?"""
    rows = []
    for baseline_days in (60, 120):
        for level in (1.10, 1.25, 1.50):
            for crisis, (start, end) in CRISES.items():
                for market, price in prices.items():
                    m = crisis_measures(price, start, end, baseline_days, level)
                    rows.append({"market": market, "crisis": crisis,
                                 "baseline days": baseline_days, "level": level,
                                 "peak / normal": m["peak / normal"],
                                 "days": m["days (20 calm)"]})
    return pd.DataFrame(rows)
