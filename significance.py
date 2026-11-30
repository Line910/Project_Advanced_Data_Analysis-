"""Tests de significativite (code genere avec Claude, a declarer dans le rapport).

Convention : gain positif = le "challenger" fait mieux que la reference.
- Diebold-Mariano : 4 autocovariances (les cibles sur 5 jours se chevauchent)
  et correction petit echantillon de Harvey, Leybourne et Newbold (1997).
- Bootstrap par blocs mobiles : intervalle a 95 % pour le gain en %.
"""
import numpy as np
import pandas as pd
from scipy import stats

from evaluation import CRISES, period_masks, qlike_loss

HORIZON = 5
PAIRS = {  # nom : (reference, challenger)
    "International (HAR)": ("HAR (UK)", "HAR + international"),
    "International (Random Forest)": ("Random Forest (UK)",
                                      "Random Forest + international"),
    "HAR + international vs persistence": ("Persistence",
                                           "HAR + international"),
}
LOSSES = {"RMSE": lambda a, f: (a - f) ** 2, "QLIKE": qlike_loss}


def gain_percent(base_loss, new_loss, metric):
    """Baisse de l'erreur en %, a partir des pertes jour par jour."""
    base, new = base_loss.mean(axis=-1), new_loss.mean(axis=-1)
    if metric == "RMSE":
        base, new = np.sqrt(base), np.sqrt(new)
    return 100 * (base - new) / base


def diebold_mariano(base_loss, new_loss):
    """p-value bilaterale de H0 : meme perte moyenne (horizon de 5 jours)."""
    d = np.asarray(base_loss - new_loss, dtype=float)
    n, h = len(d), HORIZON
    u = d - d.mean()
    autocov = [u[k:] @ u[:n - k] / n for k in range(h)]
    variance = autocov[0] + 2 * sum(autocov[1:])
    if variance <= 0:  # rare : poids de Bartlett, toujours positifs
        variance = autocov[0] + 2 * sum((1 - k / h) * autocov[k] for k in range(1, h))
    statistic = d.mean() / np.sqrt(variance / n)
    statistic *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return statistic, 2 * stats.t.sf(abs(statistic), df=n - 1)


def block_indices(n, block, repetitions, rng):
    starts = rng.integers(0, n - block + 1, size=(repetitions, int(np.ceil(n / block))))
    return (starts[:, :, None] + np.arange(block)).reshape(repetitions, -1)[:, :n]


def bootstrap_gains(base_loss, new_loss, metric, block, repetitions, rng):
    index = block_indices(len(base_loss), block, repetitions, rng)
    return gain_percent(np.asarray(base_loss)[index],
                        np.asarray(new_loss)[index], metric)


def losses(sample, pair, metric):
    base, new = PAIRS[pair]
    loss = LOSSES[metric]
    actual = sample["actual"].to_numpy()
    return (loss(actual, sample[base].to_numpy()),
            loss(actual, sample[new].to_numpy()))


def significance_table(predictions, block=10, repetitions=5000, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for period, mask in period_masks(predictions.index).items():
        sample = predictions[mask]
        for pair in PAIRS:
            for metric in LOSSES:
                base, new = losses(sample, pair, metric)
                draws = bootstrap_gains(base, new, metric, block, repetitions, rng)
                low, high = np.percentile(draws, [2.5, 97.5])
                rows.append({"period": period, "comparison": pair,
                             "metric": metric, "n": len(sample),
                             "gain %": gain_percent(base, new, metric),
                             "CI low": low, "CI high": high,
                             "DM p-value": diebold_mariano(base, new)[1]})
    return pd.DataFrame(rows)


def crisis_difference(predictions, block=10, repetitions=5000, seed=42):
    """Gain pendant le Brexit moins gain pendant le COVID (points de %)."""
    rng = np.random.default_rng(seed)
    masks = period_masks(predictions.index)
    rows = []
    for pair in list(PAIRS)[:2]:
        for metric in LOSSES:
            point, draws = [], []
            for crisis in CRISES:
                base, new = losses(predictions[masks[crisis]], pair, metric)
                point.append(gain_percent(base, new, metric))
                draws.append(bootstrap_gains(base, new, metric, block,
                                             repetitions, rng))
            low, high = np.percentile(draws[0] - draws[1], [2.5, 97.5])
            rows.append({"comparison": pair, "metric": metric,
                         "Brexit - COVID": point[0] - point[1],
                         "CI low": low, "CI high": high})
    return pd.DataFrame(rows)
