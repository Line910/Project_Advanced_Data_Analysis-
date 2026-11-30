"""Reseau de neurones en walk-forward (code genere avec Claude, a declarer).

Meme protocole que evaluation.py et memes variables que la Random Forest :
- un reseau a une couche cachee de 8 neurones (tanh), variables standardisees
  sur le passe uniquement ;
- penalisation (alpha) choisie chaque mois par validation chronologique
  sur les donnees d'entrainement ;
- moyenne de 10 initialisations pour limiter l'effet du hasard.
Ces choix sont fixes a l'avance : ne pas les modifier apres avoir vu le test.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluation import (FIRST_FORECAST, HORIZON, TARGET, build_features,
                        period_masks, safe_log)
from significance import LOSSES, bootstrap_gains, diebold_mariano, gain_percent

SEEDS = range(10)
ALPHAS = [0.1, 1.0, 10.0]
MODELS = {"Neural net (UK)": "Random Forest (UK)",  # memes variables
          "Neural net + international": "Random Forest + international"}
PAIRS = {"International (neural net)": ("Neural net (UK)",
                                        "Neural net + international"),
         "Neural net + intl vs HAR + intl": ("HAR + international",
                                             "Neural net + international")}


def network(alpha=1.0, seed=0):
    return make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(8,), activation="tanh", solver="lbfgs",
                     alpha=alpha, max_iter=2000, random_state=seed))


def fit_predict(X_train, y_train, X_test):
    search = GridSearchCV(network(), {"mlpregressor__alpha": ALPHAS},
                          cv=TimeSeriesSplit(n_splits=3, gap=HORIZON),
                          scoring="neg_mean_squared_error", refit=False)
    search.fit(X_train, y_train)
    alpha = search.best_params_["mlpregressor__alpha"]
    forecasts = []
    for seed in SEEDS:
        model = network(alpha, seed).fit(X_train, y_train)
        smearing = np.mean(np.exp(y_train - model.predict(X_train)))
        forecasts.append(np.exp(model.predict(X_test)) * smearing)
    return np.mean(forecasts, axis=0), alpha


def walk_forward_nn(uk, intl, har, first_forecast=FIRST_FORECAST, verbose=True):
    y = uk[TARGET]
    features = build_features(uk, intl, har)
    dates = uk.index
    test_dates = dates[dates >= first_forecast]
    predictions = pd.DataFrame(index=test_dates, columns=list(MODELS), dtype=float)
    chosen = []
    months = test_dates.to_period("M")
    for month in months.unique():
        block = test_dates[months == month]
        end = dates.get_loc(block[0]) - HORIZON
        for name, feature_set in MODELS.items():
            X = features[feature_set]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                predictions.loc[block, name], alpha = fit_predict(
                    X.iloc[:end], safe_log(y.iloc[:end]), X.loc[block])
            chosen.append({"month": str(month), "model": name, "alpha": alpha})
        if verbose and block[0].month == 1:
            print("En cours :", block[0].year)
    return predictions, pd.DataFrame(chosen)


def compare(predictions, block=10, repetitions=5000, seed=42):
    """Gain en %, intervalle bootstrap et test de Diebold-Mariano."""
    rng = np.random.default_rng(seed)
    rows = []
    for period, mask in period_masks(predictions.index).items():
        sample = predictions[mask]
        actual = sample["actual"].to_numpy()
        for pair, (base, new) in PAIRS.items():
            for metric, loss in LOSSES.items():
                a = loss(actual, sample[base].to_numpy())
                b = loss(actual, sample[new].to_numpy())
                draws = bootstrap_gains(a, b, metric, block, repetitions, rng)
                low, high = np.percentile(draws, [2.5, 97.5])
                rows.append({"period": period, "comparison": pair, "metric": metric,
                             "gain %": gain_percent(a, b, metric), "CI low": low,
                             "CI high": high, "DM p-value": diebold_mariano(a, b)[1]})
    return pd.DataFrame(rows)
