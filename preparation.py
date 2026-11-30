"""Preparation des donnees (code genere avec Claude, a declarer dans le rapport).

Chaque ligne = un jour de cotation t du FTSE. La prevision est faite apres la
cloture de Londres le jour t ; la cible couvre les jours t+1 a t+5.
"""
import numpy as np
import pandas as pd

TARGET = "FTSE_future_volatility_5d"

# True : valeur du jour t connue a la cloture de Londres
# False : publiee apres, on prend la derniere valeur strictement avant t
MARKETS = {"^GDAXI": ("DAX", True), "^FCHI": ("CAC40", True),
           "^SSMI": ("SMI", True), "^N225": ("Nikkei225", True),
           "^GSPC": ("SP500", False)}


def align(series, dates, same_day):
    """Derniere valeur disponible d'une serie pour chaque date du FTSE."""
    left = pd.DataFrame({"date": dates.astype("datetime64[ns]")})
    right = series.dropna().sort_index().rename("value").to_frame()
    right["date"] = right.index.astype("datetime64[ns]")
    merged = pd.merge_asof(left, right, on="date",
                           allow_exact_matches=same_day)
    return pd.Series(merged["value"].to_numpy(), index=dates)


def pct(series):
    """Variation en % calculee sur le calendrier propre de la serie."""
    return series.dropna().pct_change() * 100


def rms(returns, window):
    return np.sqrt(returns.pow(2).rolling(window).mean())


def build_datasets(markets, fx, vix):
    """markets : yfinance ; fx : taux indexes par date ; vix : Series indexee par date."""
    close = markets["Close"]
    r = pct(close["^FTSE"])
    dates = r.index

    uk = pd.DataFrame(index=dates)
    uk["FTSE_return_d0"] = r
    uk["FTSE_return_d1"] = r.shift(1)
    uk["FTSE_return_d4"] = r.shift(4)
    uk["FTSE_past_volatility_5d"] = rms(r, 5)

    har = pd.DataFrame({"HAR_RV_1d": r.abs(), "HAR_RV_5d": rms(r, 5),
                        "HAR_RV_22d": rms(r, 22)}, index=dates)

    intl = uk.copy()
    for ticker, (name, same_day) in MARKETS.items():
        suffix = "t" if same_day else "t_1"
        intl[f"{name}_return_{suffix}"] = align(pct(close[ticker]), dates, same_day)

    # Taux FRED releves a midi a New York, donc apres la cloture de Londres
    names = {"USD_JPY": "JPY_per_USD", "USD_CHF": "CHF_per_USD"}
    for column in fx.columns:
        intl[f"{names.get(column, column)}_change_t_1"] = align(
            pct(fx[column]), dates, False)

    intl["VIX_lag1"] = align(vix, dates, False)
    intl["VIX_change_lag1"] = align(pct(vix), dates, False)

    # Cible : RMS des 5 rendements FTSE suivants
    target = rms(r, 5).shift(-5).rename(TARGET)

    full = intl.join(har).join(target).dropna()
    return (full[list(uk.columns) + [TARGET]],
            full[list(intl.columns) + [TARGET]],
            full[list(har.columns)])
