"""Validation walk-forward (code genere avec Claude, a declarer dans le rapport).

Regles :
- modeles reestimes au premier jour de chaque mois, uniquement sur le passe ;
- cinq lignes retirees entre l'entrainement et le mois predit (cible sur 5 jours) ;
- cible et volatilites en logarithme, predictions ramenees en % ;
- meme procedure pour les modeles UK et internationaux.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "FTSE_future_volatility_5d"
HORIZON = 5
FIRST_FORECAST = "2016-06-01"
FLOOR = 0.05  # en %, evite log(0)
CRISES = {"Brexit": ("2016-06-23", "2016-09-30"),
          "COVID-19": ("2020-02-20", "2020-06-30")}
HAR_COLUMNS = ["HAR_RV_1d", "HAR_RV_5d", "HAR_RV_22d"]
UK_RETURNS = ["FTSE_return_d0", "FTSE_return_d1", "FTSE_return_d4"]


def safe_log(x):
    return np.log(np.maximum(x, FLOOR))


def load_data(folder="data/processed"):
    def read(name):
        return pd.read_csv(f"{folder}/{name}", index_col=0, parse_dates=True)

    uk = read("data_uk_common.csv")
    intl = read("data_international_common.csv")
    har = read("har_features.csv")
    assert uk.index.equals(intl.index), "Relancer le notebook 01"
    assert uk.index.isin(har.index).all(), "Relancer le notebook 01"
    return uk, intl, har.loc[uk.index]


def build_features(uk, intl, har):
    """Les modeles internationaux = memes variables UK + variables etrangeres."""
    har_log = safe_log(har[HAR_COLUMNS])
    foreign = intl.drop(columns=list(uk.columns))
    # modele lineaire : c'est l'ampleur des mouvements qui annonce la volatilite
    linear = pd.DataFrame(index=uk.index)
    for column in foreign.columns:
        if column == "VIX_lag1":
            linear["log_VIX_lag1"] = np.log(foreign[column])
        elif column == "VIX_change_lag1":
            linear[column] = foreign[column]
        else:
            linear[f"abs_{column}"] = foreign[column].abs()
    uk_forest = har_log.join(uk[UK_RETURNS])
    return {
        "HAR (UK)": har_log,
        "HAR + international": har_log.join(linear),
        "Random Forest (UK)": uk_forest,
        "Random Forest + international": uk_forest.join(foreign),
    }


def fit_predict(name, X_train, y_train, X_test):
    """y_train est en log. Retourne des predictions en % (correction de Duan)."""
    if name.startswith("Random Forest"):
        model = RandomForestRegressor(n_estimators=300, min_samples_leaf=10,
                                      max_features=0.7, oob_score=True,
                                      random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        residuals = y_train - model.oob_prediction_
    else:
        if name == "HAR (UK)":
            model = LinearRegression()
        else:  # beaucoup de variables : penalisation choisie sur le passe
            model = GridSearchCV(
                make_pipeline(StandardScaler(), Ridge()),
                {"ridge__alpha": np.logspace(-2, 3, 11)},
                cv=TimeSeriesSplit(n_splits=5, gap=HORIZON),
                scoring="neg_mean_squared_error")
        model.fit(X_train, y_train)
        residuals = y_train - model.predict(X_train)
    return np.exp(model.predict(X_test)) * np.mean(np.exp(residuals))


def walk_forward(uk, intl, har, first_forecast=FIRST_FORECAST, verbose=True):
    y = uk[TARGET]
    features = build_features(uk, intl, har)
    dates = uk.index
    test_dates = dates[dates >= first_forecast]
    columns = ["actual", "Training mean", "Persistence", *features]
    predictions = pd.DataFrame(index=test_dates, columns=columns, dtype=float)
    predictions["actual"] = y.loc[test_dates]
    predictions["Persistence"] = uk.loc[test_dates, "FTSE_past_volatility_5d"]
    log_rows = []
    months = test_dates.to_period("M")
    for month in months.unique():
        block = test_dates[months == month]
        end = dates.get_loc(block[0]) - HORIZON  # purge de 5 lignes
        y_train = y.iloc[:end]
        predictions.loc[block, "Training mean"] = y_train.mean()
        for name, X in features.items():
            predictions.loc[block, name] = fit_predict(
                name, X.iloc[:end], safe_log(y_train), X.loc[block])
        log_rows.append({"month": str(month), "train_rows": end,
                         "train_end": dates[end - 1], "test_start": block[0]})
        if verbose and block[0].month == 1:
            print("En cours :", block[0].year)
    return predictions, pd.DataFrame(log_rows)


def period_masks(index):
    masks = {"All": np.ones(len(index), dtype=bool)}
    for name, (start, end) in CRISES.items():
        masks[name] = (index >= start) & (index <= end)
    masks["Outside crises"] = ~(masks["Brexit"] | masks["COVID-19"])
    return masks


def qlike_loss(actual, forecast):
    ratio = (np.maximum(actual, FLOOR) / np.maximum(forecast, FLOOR)) ** 2
    return ratio - np.log(ratio) - 1


def qlike(actual, forecast):
    return np.mean(qlike_loss(actual, forecast))


def evaluate(predictions):
    rows = []
    for period, mask in period_masks(predictions.index).items():
        sample = predictions[mask]
        for model in predictions.columns.drop("actual"):
            error = sample[model] - sample["actual"]
            rows.append({"period": period, "model": model, "n": len(sample),
                         "RMSE": np.sqrt(np.mean(error ** 2)),
                         "MAE": np.mean(np.abs(error)),
                         "QLIKE": qlike(sample["actual"], sample[model])})
    return pd.DataFrame(rows)


def international_gain(results):
    """Baisse de l'erreur (%) grace aux variables etrangeres. Positif = mieux."""
    pairs = {"HAR": ("HAR (UK)", "HAR + international"),
             "Random Forest": ("Random Forest (UK)",
                               "Random Forest + international")}
    table = results.set_index(["period", "model"])
    rows = []
    for period in results["period"].unique():
        for family, (uk_name, int_name) in pairs.items():
            row = {"period": period, "family": family}
            for metric in ["RMSE", "QLIKE"]:
                base = table.loc[(period, uk_name), metric]
                new = table.loc[(period, int_name), metric]
                row[f"{metric} gain %"] = 100 * (base - new) / base
            rows.append(row)
    return pd.DataFrame(rows)
