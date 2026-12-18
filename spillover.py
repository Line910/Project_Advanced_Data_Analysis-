"""Transmission between the six markets: Diebold and Yilmaz (2012) index.

Code generated with Claude, to be declared in the report.
1. daily Parkinson volatility (high / low), in logs;
2. VAR estimated by least squares;
3. generalised variance decomposition (Pesaran and Shin, 1998): what
   share of a market's forecast error comes from shocks to the others?
"""
import numpy as np
import pandas as pd

from crisis_dynamics import NAMES
from data_io import load_markets
from evaluation import CRISES

PRE_DAYS = 100  # days common used as reference before each crisis


def load_log_volatility():
    markets = load_markets()
    columns = {}
    for ticker, name in NAMES.items():
        spread = np.log(markets["High"][ticker] / markets["Low"][ticker])
        spread = spread[spread > 0]  # removes missing values and one day where High = Low
        columns[name] = np.log(spread ** 2 / (4 * np.log(2)))
    return pd.DataFrame(columns).dropna()  # days when all six markets are trading


def regression_rows(values, lags):
    y = values[lags:]
    X = np.hstack([np.ones((len(y), 1))]
                  + [values[lags - k:-k] for k in range(1, lags + 1)])
    return y, X


def fevd_from_rows(y, X, lags, horizon):
    """Matrix (receiver, sender) of variance shares ; rows = 1."""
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
    """Total, and for the FTSE: received from others, transmitted to others."""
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
    """Bootstrap by blocks the rows (y, X) of the regression."""
    y, X = regression_rows(sample.to_numpy(), lags)
    n = len(y)
    totals = np.empty(repetitions)
    for r in range(repetitions):
        starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
        rows = (starts[:, None] + np.arange(block)).ravel()[:n]
        totals[r] = total_index(fevd_from_rows(y[rows], X[rows], lags, horizon))
    return totals


def uncertainty_table(data, seed=42):
    """95% intervals for the changes in the total index (points)."""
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
    """Total by period under other model choices."""
    settings = {"baseline (1 lag, H=10)": (data, 1, 10),
                "2 lags": (data, 2, 10),
                "H=5": (data, 1, 5),
                # smooths out differences in trading hours
                "2-day average volatility, 2 lags": (data.rolling(2).mean().dropna(), 2, 10)}
    return pd.DataFrame({name: period_table(d, p, h)["total"]
                         for name, (d, p, h) in settings.items()}).T
