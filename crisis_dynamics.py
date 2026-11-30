"""Ampleur et persistance des deux crises (code genere avec Claude, a declarer).

Volatilite = RMS des rendements des 5 derniers jours (t-4 a t), chaque marche
sur son propre calendrier. Definitions reprises de l'analyse initiale :
niveau normal = mediane des 60 jours avant la crise ; retour a la normale =
moyenne mobile sur 5 jours sous 125 % de ce niveau, plusieurs jours de suite.
"""
import numpy as np
import pandas as pd

from data_io import TICKERS, load_fx, load_markets
from evaluation import CRISES

NAMES = TICKERS


def load_prices():
    """Cours de cloture bruts : six indices et GBP/USD."""
    markets = load_markets()
    prices = {name: markets["Close"][ticker].dropna()
              for ticker, name in NAMES.items()}
    prices["GBP/USD"] = load_fx()["GBP_USD"].dropna()
    return prices


def volatility(price):
    returns = price.pct_change().dropna() * 100
    return np.sqrt(returns.pow(2).rolling(5).mean()).dropna()


def days_to_recovery(vol, peak_date, threshold, run):
    """Jours de cotation entre le pic et la fin de `run` jours calmes de suite."""
    smooth = vol[vol.index > peak_date].rolling(5).mean()
    calm = (smooth < threshold).astype(int).rolling(run).sum() == run
    if not calm.any():
        return np.nan  # pas de retour avant la fin des donnees
    return int(np.argmax(calm.to_numpy())) + 1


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
    """Les conclusions dependent-elles du seuil et de la periode de reference ?"""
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
