"""Tables and figure for the paper, built from the CSV files in results/.

Code generated with Claude, to be declared in the report.
Each function reads saved results only (nothing is re-estimated) and writes
a LaTeX table (booktabs) or a figure to results/paper/.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluation import CRISES, qlike_loss

RESULTS = Path("results")
OUT = RESULTS / "paper"
PERIODS = ["All", "Brexit", "COVID-19", "Outside crises"]
MODELS = ["Training mean", "Persistence", "HAR (UK)", "HAR + international",
          "Random Forest (UK)", "Random Forest + international",
          "Neural net (UK)", "Neural net + international"]
FAMILIES = {"HAR": ("International (HAR)", "significance.csv"),
            "Random forest": ("International (Random Forest)", "significance.csv"),
            "Neural net": ("International (neural net)", "significance_nn.csv")}
MARKETS = ["FTSE 100", "DAX", "CAC 40", "SMI", "S&P 500", "Nikkei 225", "GBP/USD"]


def tex(text):
    """Escape the characters that LaTeX treats as special."""
    return str(text).replace("&", r"\&").replace("%", r"\%")


def num(x, digits=1):
    """Number with a proper minus sign; missing values shown as a dash."""
    if pd.isna(x):
        return "--"
    text = f"{x:.{digits}f}"
    return "$-$" + text[1:] if text.startswith("-") else text


def save(name, lines):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text("\n".join(lines) + "\n")
    print("written:", OUT / name)


# ---------------------------------------------------------------- accuracy
def accuracy_table():
    """QLIKE and RMSE of every model by period; best value of each column in bold."""
    m = pd.read_csv(RESULTS / "metrics_all.csv")
    n = m.groupby("period")["n"].first()
    lines = [r"\begin{tabular}{l" + "r" * len(PERIODS) + "}", r"\toprule",
             "Model & " + " & ".join(PERIODS) + r" \\",
             " & " + " & ".join(f"($n={n[p]}$)" for p in PERIODS) + r" \\"]
    for metric, digits in [("QLIKE", 3), ("RMSE", 3)]:
        table = m.pivot(index="model", columns="period", values=metric).loc[MODELS, PERIODS]
        best = table.idxmin()
        lines += [r"\midrule", rf"\multicolumn{{{len(PERIODS) + 1}}}{{l}}{{\emph{{{metric}}}}} \\"]
        for model in MODELS:
            cells = []
            for p in PERIODS:
                value = num(table.loc[model, p], digits)
                cells.append(rf"\textbf{{{value}}}" if best[p] == model else value)
            lines.append(tex(model) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    save("table_accuracy.tex", lines)


# ---------------------------------------------------------- international gain
def gains_table():
    """Gain of the international model over the UK model, 95% interval, DM p-value."""
    frames = {}
    for family, (comparison, file) in FAMILIES.items():
        t = pd.read_csv(RESULTS / file)
        frames[family] = t[t["comparison"] == comparison].set_index(["period", "metric"])
    lines = [r"\begin{tabular}{ll" + "rr" * len(FAMILIES) + "}", r"\toprule",
             r" & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{f}}}" for f in FAMILIES) + r" \\",
             " ".join(rf"\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(FAMILIES))),
             r"Period & Loss & " + " & ".join(["gain \\% [95\\% CI] & $p$"] * len(FAMILIES)) + r" \\",
             r"\midrule"]
    for period in PERIODS:
        for metric in ["QLIKE", "RMSE"]:
            cells = []
            for family in FAMILIES:
                r = frames[family].loc[(period, metric)]
                cells.append(f"{num(r['gain %'])} [{num(r['CI low'])}, {num(r['CI high'])}]")
                cells.append(num(r["DM p-value"], 3))
            first = period if metric == "QLIKE" else ""
            lines.append(f"{first} & {metric} & " + " & ".join(cells) + r" \\")
        if period != PERIODS[-1]:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    save("table_gains.tex", lines)


# ------------------------------------------------------ magnitude, persistence
def crisis_table():
    t = pd.read_csv(RESULTS / "crisis_magnitude_persistence.csv").set_index(["market", "crisis"])
    cols = [("peak / normal", 1), ("max fall %", 1), ("days (20 calm)", 0)]
    lines = [r"\begin{tabular}{l" + "rr" * len(cols) + "}", r"\toprule",
             r" & \multicolumn{2}{c}{Peak / normal} & \multicolumn{2}{c}{Largest fall (\%)}"
             r" & \multicolumn{2}{c}{Days back to calm} \\",
             r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}",
             "Market" + " & Brexit & COVID-19" * len(cols) + r" \\", r"\midrule"]
    for market in MARKETS:
        cells = [num(t.loc[(market, c), col], d) for col, d in cols for c in ["Brexit", "COVID-19"]]
        if market == "GBP/USD":
            lines.append(r"\midrule")
        lines.append(tex(market) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    save("table_crisis.tex", lines)


# ------------------------------------------------------------------ spillover
def spillover_table():
    t = pd.read_csv(RESULTS / "spillover_by_period.csv", index_col=0)
    u = pd.read_csv(RESULTS / "spillover_uncertainty.csv", index_col=0)
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Period & Days & Total index & FTSE receives & FTSE transmits & FTSE net \\",
             r"\midrule"]
    for period, r in t.iterrows():
        lines.append(f"{period} & {int(r['days'])} & {num(r['total'])} & "
                     f"{num(r['FTSE receives'])} & {num(r['FTSE transmits'])} & "
                     f"{num(r['FTSE net'])}" + r" \\")
    lines += [r"\midrule", r"\multicolumn{6}{l}{\emph{Change in the total index"
              r" (points) and 95\% bootstrap interval}} \\"]
    for name, r in u.iterrows():
        name = name.replace(" - ", " $-$ ").replace("COVID ", "COVID-19 ")
        lines.append(f"{name} & \\multicolumn{{2}}{{r}}{{{num(r['points'])}}} & "
                     f"\\multicolumn{{3}}{{l}}{{[{num(r['CI low'])}, {num(r['CI high'])}]}}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    save("table_spillover.tex", lines)


# ----------------------------------------------------------------- robustness
def robustness_table():
    """QLIKE gain (%) of international information under alternative choices."""
    groups = pd.read_csv(RESULTS / "robustness_groups.csv")
    groups = groups[groups["metric"] == "QLIKE"].pivot(
        index="model", columns="period", values="gain % vs HAR (UK)")
    rolling = pd.read_csv(RESULTS / "robustness_rolling.csv", index_col=[0, 1])
    weekly = pd.read_csv(RESULTS / "robustness_weekly.csv", index_col=[0, 1])
    starts = [c for c in weekly.columns if c.startswith("start day")]
    lines = [r"\begin{tabular}{l" + "r" * len(PERIODS) + "}", r"\toprule",
             "Check & " + " & ".join(PERIODS) + r" \\"]

    def block(title, rows):
        lines.extend([r"\midrule", rf"\multicolumn{{{len(PERIODS) + 1}}}{{l}}{{\emph{{{title}}}}} \\"])
        for label, values in rows:
            lines.append(label + " & " + " & ".join(values) + r" \\")

    block("HAR with one group of foreign variables",
          [(name.replace("HAR + ", "+ "), [num(groups.loc[name, p]) for p in PERIODS])
           for name in ["HAR + equity indices", "HAR + exchange rates", "HAR + VIX",
                        "HAR + international"]])
    block("Rolling 500-day training window",
          [(f, [num(rolling.loc[(f, "QLIKE"), p]) for p in PERIODS])
           for f in ["HAR", "Random Forest"]])
    block("One forecast every five days (range over the five start days)",
          [(f, [f"{num(weekly.loc[(f, 'QLIKE'), starts].min())} to "
                f"{num(weekly.loc[(f, 'QLIKE'), starts].max())}"] + ["--"] * (len(PERIODS) - 1))
           for f in ["HAR", "Random Forest", "Neural net"]])
    lines += [r"\bottomrule", r"\end{tabular}"]
    save("table_robustness.tex", lines)


# --------------------------------------------------------------------- figure
def cumulative_gain_figure():
    """Cumulative QLIKE loss of the UK model minus that of the international model.

    The curve rises on days when the international model is more accurate.
    """
    p = pd.read_csv(RESULTS / "predictions_all.csv", index_col=0, parse_dates=True)
    pairs = {"HAR": ("HAR (UK)", "HAR + international"),
             "Random forest": ("Random Forest (UK)", "Random Forest + international"),
             "Neural net": ("Neural net (UK)", "Neural net + international")}
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for label, (uk, intl) in pairs.items():
        diff = qlike_loss(p["actual"], p[uk]) - qlike_loss(p["actual"], p[intl])
        ax.plot(p.index, np.cumsum(diff), label=label, linewidth=1.2)
    for name, (start, end) in CRISES.items():
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color="grey", alpha=0.2)
        ax.text(pd.Timestamp(start), 1.0, " " + name, transform=ax.get_xaxis_transform(),
                va="top", fontsize=9)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_ylabel("Cumulative QLIKE gain")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "cumulative_gain.png", dpi=200)
    print("written:", OUT / "cumulative_gain.png")
    return fig
