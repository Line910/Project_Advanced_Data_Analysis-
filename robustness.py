"""Robustesse des previsions (code genere avec Claude, a declarer).

Chaque test change UN choix a la fois ; tous les resultats sont rapportes.
Gain positif = le modele international fait mieux que le modele UK.
"""
import numpy as np
import pandas as pd

import neural
from evaluation import (CRISES, FIRST_FORECAST, HORIZON, TARGET, build_features,
                        fit_predict, period_masks, safe_log)
from significance import LOSSES, gain_percent

PAIRS = {"HAR": ("HAR (UK)", "HAR + international"),
         "Random Forest": ("Random Forest (UK)", "Random Forest + international"),
         "Neural net": ("Neural net (UK)", "Neural net + international")}
ROLLING_ROWS = 500  # environ deux ans


def gains(predictions, pairs=PAIRS, mask=None):
    sample = predictions if mask is None else predictions[mask]
    actual = sample["actual"].to_numpy()
    out = {}
    for family, (base, new) in pairs.items():
        for metric, loss in LOSSES.items():
            out[(family, metric)] = gain_percent(
                loss(actual, sample[base].to_numpy()),
                loss(actual, sample[new].to_numpy()), metric)
    return out


def run_models(y, features, window=None, first_forecast=FIRST_FORECAST):
    """Walk-forward mensuel ; window = taille maximale de l'echantillon passe."""
    dates = y.index
    test_dates = dates[dates >= first_forecast]
    predictions = pd.DataFrame({"actual": y.loc[test_dates]})
    months = test_dates.to_period("M")
    for month in months.unique():
        block = test_dates[months == month]
        end = dates.get_loc(block[0]) - HORIZON
        start = 0 if window is None else max(0, end - window)
        for name, X in features.items():
            predictions.loc[block, name] = fit_predict(
                name, X.iloc[start:end], safe_log(y.iloc[start:end]), X.loc[block])
    return predictions


def variable_groups(uk, intl, har):
    """Quel type d'information etrangere aide ? (modele lineaire)"""
    features = build_features(uk, intl, har)
    base, full = features["HAR (UK)"], features["HAR + international"]
    extra = [c for c in full.columns if c not in base.columns]
    vix = [c for c in extra if "VIX" in c]
    equity = [c for c in extra if "_return_" in c]
    currency = [c for c in extra if c not in vix + equity]
    groups = {"HAR + equity indices": equity, "HAR + exchange rates": currency,
              "HAR + VIX": vix, "HAR + international": extra}
    sets = {"HAR (UK)": base,
            **{name: full[list(base.columns) + cols] for name, cols in groups.items()}}
    predictions = run_models(uk[TARGET], sets)
    pairs = {name: ("HAR (UK)", name) for name in groups}
    rows = []
    for period, mask in period_masks(predictions.index).items():
        for (name, metric), value in gains(predictions, pairs, mask).items():
            rows.append({"period": period, "model": name, "metric": metric,
                         "gain % vs HAR (UK)": value})
    return pd.DataFrame(rows)


def rolling_window(uk, intl, har):
    """Entrainement sur les 500 derniers jours seulement."""
    features = build_features(uk, intl, har)
    predictions = run_models(uk[TARGET], features, window=ROLLING_ROWS)
    pairs = {k: PAIRS[k] for k in ("HAR", "Random Forest")}
    return pd.DataFrame({period: gains(predictions, pairs, mask)
                         for period, mask in period_masks(predictions.index).items()})


def weekly(predictions):
    """Une prevision tous les 5 jours (cibles sans chevauchement)."""
    table = pd.DataFrame({f"start day {k + 1}": gains(predictions.iloc[k::5])
                          for k in range(5)})
    table.insert(0, "all days", pd.Series(gains(predictions)))
    return table


def crisis_dates(predictions):
    """Memes previsions, autres dates de fin de crise."""
    ends = {"Brexit": ["2016-07-29", "2016-09-30", "2016-12-30"],
            "COVID-19": ["2020-04-30", "2020-06-30", "2020-12-31"]}
    out = {}
    for crisis, (start, _) in CRISES.items():
        for end in ends[crisis]:
            mask = (predictions.index >= start) & (predictions.index <= end)
            out[(crisis, end)] = gains(predictions, mask=mask)
    return pd.DataFrame(out)


def wider_penalty(uk, intl, har, predictions):
    """La penalisation choisie etait a la borne de la grille : on l'elargit."""
    original = neural.ALPHAS
    neural.ALPHAS = [10.0, 30.0, 100.0]
    try:
        nn, alphas = neural.walk_forward_nn(uk, intl, har, verbose=False)
    finally:
        neural.ALPHAS = original
    new = predictions[["actual"]].join(nn)
    pairs = {"Neural net": PAIRS["Neural net"]}
    table = pd.DataFrame({
        "grid 0.1-10 (main)": gains(predictions, pairs),
        "grid 10-100": gains(new, pairs)})
    return table, alphas.groupby(["model", "alpha"]).size()
