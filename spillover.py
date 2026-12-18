"""Transmission entre les six marches : indice de Diebold et Yilmaz (2012).

Code genere avec Claude, a declarer dans le rapport.
1. volatilite journaliere de Parkinson (plus haut / plus bas), en log ;
2. VAR estime par moindres carres ;
3. decomposition generalisee de la variance (Pesaran et Shin, 1998) : quelle
   part de l'erreur de prevision d'un marche vient des chocs des autres ?
"""
import numpy as np
import pandas as pd

from crisis_dynamics import NAMES
from data_io import load_markets
from evaluation import CRISES

PRE_DAYS = 100  # jours communs utilises comme reference avant chaque crise


def load_log_volatility():
    markets = load_markets()
    columns = {}
    for ticker, name in NAMES.items():
        spread = np.log(markets["High"][ticker] / markets["Low"][ticker])
        spread = spread[spread > 0]  # retire les manquants et un jour H = L
        columns[name] = np.log(spread ** 2 / (4 * np.log(2)))
    return pd.DataFrame(columns).dropna()  # jours ou les six marches cotent


def regression_rows(values, lags):
    y = values[lags:]
    X = np.hstack([np.ones((len(y), 1))]
                  + [values[lags - k:-k] for k in range(1, lags + 1)])
    return y, X


def fevd_from_rows(y, X, lags, horizon):
    """Matrice (receveur, emetteur) des parts de variance ; lignes = 1."""
    n = y.shape[1]
    coefficients = np.linalg.lstsq(X, y, rcond=None)[0]
    residuals = y - X @ coefficients
    sigma = residuals.T @ residuals / (len(y) - X.shape[1])
    A = [coefficients[1 + k * n:1 + (k + 1) * n].T for k in range(lags)]
    phi = [np.eye(n)]
    for h in range(1, horizon):
        phi.append(sum(A[k] @ phi[h - 1 - k] for k in range(min(h, lags))))
    numerator = sum((p @ sigma) ** 2 for p in phi) / np.diag(sigma)
    denominator = sum(np.diag(p @ sigma @ p.T) for p in phi)
    shares = numerator / denominator[:, None]
    return shares / shares.sum(axis=1, keepdims=True)


def total_index(shares):
    return 100 * (shares.sum() - np.trace(shares)) / len(shares)


def spillover(data, lags=1, horizon=10):
    y, X = regression_rows(data.to_numpy(), lags)
    return pd.DataFrame(100 * fevd_from_rows(y, X, lags, horizon),
                        index=data.columns, columns=data.columns)


def periods(data):
    out = {}
    for name, (start, end) in CRISES.items():
        out[f"Before {name}"] = data[data.index < start].tail(PRE_DAYS)
        out[name] = data.loc[start:end]
    return out


def summary(table):
    """Total, et pour le FTSE : recu des autres, transmis aux autres."""
    off = table.to_numpy() * (1 - np.eye(len(table)))
    i = table.columns.get_loc("FTSE 100")
    return {"total": off.sum() / len(table), "FTSE receives": off[i].sum(),
            "FTSE transmits": off[:, i].sum(),
            "FTSE net": off[:, i].sum() - off[i].sum()}


def period_table(data, lags=1, horizon=10):
    return pd.DataFrame(
        [{"period": name, "days": len(sample),
          **summary(spillover(sample, lags, horizon))}
         for name, sample in periods(data).items()]).set_index("period")


def bootstrap_totals(sample, rng, lags=1, horizon=10, repetitions=2000, block=5):
    """Reechantillonne par blocs les lignes (y, passe) de la regression."""
    y, X = regression_rows(sample.to_numpy(), lags)
    n = len(y)
    totals = np.empty(repetitions)
    for r in range(repetitions):
        starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
        rows = (starts[:, None] + np.arange(block)).ravel()[:n]
        totals[r] = total_index(fevd_from_rows(y[rows], X[rows], lags, horizon))
    return totals


def uncertainty_table(data, seed=42):
    """Intervalles a 95 % pour les changements de l'indice total (points)."""
    rng = np.random.default_rng(seed)
    samples = periods(data)
    point = {k: total_index(spillover(v).to_numpy() / 100) for k, v in samples.items()}
    draws = {k: bootstrap_totals(v, rng) for k, v in samples.items()}
    contrasts = {
        "Brexit - before": {"Brexit": 1, "Before Brexit": -1},
        "COVID - before": {"COVID-19": 1, "Before COVID-19": -1},
        "COVID - Brexit": {"COVID-19": 1, "Brexit": -1},
        "Change in COVID - change in Brexit": {
            "COVID-19": 1, "Before COVID-19": -1, "Brexit": -1, "Before Brexit": 1},
    }
    rows = []
    for name, weights in contrasts.items():
        values = sum(w * draws[k] for k, w in weights.items())
        low, high = np.percentile(values, [2.5, 97.5])
        rows.append({"difference": name,
                     "points": sum(w * point[k] for k, w in weights.items()),
                     "CI low": low, "CI high": high})
    return pd.DataFrame(rows).set_index("difference")


def rolling_total(data, window=100, lags=1, horizon=10):
    values = data.to_numpy()
    totals = []
    for end in range(window, len(values) + 1):
        y, X = regression_rows(values[end - window:end], lags)
        totals.append(total_index(fevd_from_rows(y, X, lags, horizon)))
    return pd.Series(totals, index=data.index[window - 1:], name="total spillover")


def robustness_table(data):
    """Total par periode sous d'autres choix de modele."""
    settings = {"baseline (1 lag, H=10)": (data, 1, 10),
                "2 lags": (data, 2, 10),
                "H=5": (data, 1, 5),
                # amortit les differences d'heures d'ouverture
                "2-day average volatility, 2 lags": (data.rolling(2).mean().dropna(), 2, 10)}
    return pd.DataFrame({name: period_table(d, p, h)["total"]
                         for name, (d, p, h) in settings.items()}).T
