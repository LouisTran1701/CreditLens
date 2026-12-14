"""Render README charts from public research aggregates, without training or scoring."""

import csv
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/images"
INK, MUTED, BLUE, RUST, PEACH = "#172c45", "#526177", "#225395", "#a03e19", "#fce3d2"


def canvas(title, height=4.6):
    fig = Figure(figsize=(11, height), facecolor="#fffcfa")
    fig.text(
        0.04,
        1 - 0.45 / height,
        title,
        fontsize=18,
        fontfamily="DejaVu Serif",
        color=INK,
    )
    return fig


def save(fig, name):
    for ax in fig.axes:
        ax.set_facecolor("none")
        ax.tick_params(length=0, pad=7, colors=INK)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
    fig.savefig(OUT / f"{name}.png", dpi=180)


def overview(data):
    fig = canvas("Seven fields have missing values in the training set")
    a = fig.add_axes([0.04, 0.11, 0.29, 0.72])
    n, k = data["count"], data["defaults"]
    a.pie(
        [k, n - k],
        colors=[RUST, PEACH],
        startangle=90,
        counterclock=False,
        wedgeprops={"width": 0.2},
    )
    a.text(0, 0.08, f"{k / n:.2%}", ha="center", fontsize=21, weight="bold")
    a.text(0, -0.18, "defaulted", ha="center")
    a.text(0, -1.23, f"{k:,} of {n:,} loans", ha="center")
    missing = sorted(
        (v["missing"]["count"], key.replace("num_", "").replace("_", " ").capitalize())
        for key, v in data.items()
        if isinstance(v, dict) and isinstance(v.get("missing"), dict)
    )
    counts, names = zip(*missing)
    b = fig.add_axes([0.55, 0.085, 0.39, 0.75])
    b.barh(names, counts, color=BLUE, height=0.48)
    b.set(xticks=[], xlim=(0, max(counts) * 1.19))
    for y, count in enumerate(counts):
        b.text(count + 45, y, f"{count / n:.1%}", va="center")
    save(fig, "dataset-overview")


def deciles(data):
    fig = canvas("Default rates change sharply across adjacent groups")
    for i, (key, title, c, points) in enumerate(
        [
            ("credit_score", "Credit score", BLUE, [1, 2]),
            ("debt_to_income_pct", "Debt-to-income ratio", RUST, [6, 7]),
        ]
    ):
        ax = fig.add_axes([0.09 + i * 0.49, 0.19, 0.38, 0.55])
        bins = data[key]["bins"]
        y = np.array([b["defaults"] / b["count"] for b in bins])
        err = np.abs(np.array([b["wilson95"] for b in bins]).T - y)
        ax.set(xticks=range(1, 11), ylim=(0, 0.88), yticks=np.arange(0, 0.81, 0.2))
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.grid(axis="y", color="#e3e4e8")
        ax.axhline(data["defaults"] / data["count"], ls="--", color=MUTED)
        ax.set_title(title, loc="left", weight="bold", pad=10, color=INK)
        ax.errorbar(range(1, 11), y, yerr=err, fmt="o-", capsize=4, color=c, lw=2)
        for j, dy in zip(points, ([10, -35] if i == 0 else [-22, 19])):
            ax.annotate(
                f"{y[j]:.1%}",
                (j + 1, y[j]),
                xytext=(0, dy),
                textcoords="offset points",
                ha="center",
                color=c,
                weight="bold",
                fontsize=11,
            )
    fig.text(
        0.5,
        0.04,
        "Training decile  •  1 = lowest values, 10 = highest values",
        ha="center",
        color=MUTED,
    )
    save(fig, "default-rates")


def impact():
    with (ROOT / "results/refit_comparison.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    fig = canvas("All five models gained accuracy with engineered features", 4.2)
    ax = fig.add_axes([0.17, 0.14, 0.70, 0.60])
    for i, row in enumerate(rows):
        x, y = [
            Decimal(row[k]) * 100
            for k in ["Original Test Accuracy", "Test Accuracy (opt)"]
        ]
        ax.plot([float(x), float(y)], [-i, -i], color="#e2bda6", lw=3)
        for v, d, c, label in [(x, -1, BLUE, "Raw"), (y, 1, RUST, "Engineered")]:
            ax.scatter(
                float(v), -i, s=90, color=c, zorder=3, label=label if i == 0 else None
            )
            ax.text(
                float(v) + 0.17 * d,
                -i,
                f"{v.quantize(Decimal('.01'), ROUND_HALF_UP)}%",
                ha="right" if d < 0 else "left",
                va="center",
                color=c,
                weight="bold",
            )
        ax.text(
            90.2,
            -i,
            f"+{(y - x).quantize(Decimal('.01'), ROUND_HALF_UP)} pp",
            va="center",
            weight="bold",
        )
    ax.set(
        yticks=-np.arange(len(rows)),
        yticklabels=[r["Model"].replace("Neural Network (MLP)", "MLP") for r in rows],
        xlim=(81.5, 90),
        ylim=(-len(rows) + 0.5, 0.5),
        xticks=range(82, 91, 2),
    )
    ax.xaxis.set_major_formatter(PercentFormatter(100, 0))
    ax.grid(axis="x", color="#e4e4e4")
    fig.legend(ncol=2, loc="upper left", bbox_to_anchor=(0.018, 0.86), frameon=False)
    save(fig, "feature-impact")


def curves(data):
    fig = canvas("The MLP and Random Forest rank loans similarly", 4.9)
    for i, (key, x, y) in enumerate(
        [
            ("roc", "False positive rate", "True positive rate"),
            ("pr", "Recall", "Precision"),
        ]
    ):
        ax = fig.add_axes([0.10 + 0.49 * i, 0.17, 0.36, 0.57])
        if i == 0:
            ax.plot([0, 1], [0, 1], ":", color=MUTED)
        else:
            ax.axhline((data["tp"] + data["fn"]) / data["count"], ls=":", color=MUTED)
        for slug, label, color, style in [
            ("neural_network", "MLP", BLUE, "-"),
            ("random_forest", "Random Forest", RUST, "--"),
        ]:
            ax.plot(
                *zip(*data["curves"][slug][key]),
                style,
                lw=2.1,
                color=color,
                label=label if not i else None,
            )
        ax.set(xlabel=x, ylabel=y, xlim=(-0.01, 1.01), ylim=(-0.01, 1.02))
        ax.grid(color="#e4e4e4")
    fig.legend(ncol=2, loc="upper left", bbox_to_anchor=(0.04, 0.87), frameon=False)
    save(fig, "ranking-curves")


def importance():
    labels = {
        "risk_credit_score_above_64.5": "Credit score ≥ 650",
        "total_risk_points": "Total risk points",
        "risk_credit_score_above_57.5": "Credit score ≥ 580",
        "risk_debt_to_income_pct_above_7.5": "Debt-to-income > 35%",
        "severe_risk_count": "Severe risk count",
        "risk_loan_to_balance_missing": "Loan-to-balance unavailable",
        "risk_debt_to_income_pct_above_9.5": "Debt-to-income > 45%",
        "risk_loan_to_income_above_7.5": "Loan-to-income ≥ 0.8",
        "risk_years_employed_above_4.5": "Employment ≥ 5 years",
        "risk_years_employed_above_1.5": "Employment ≥ 2 years",
    }
    rows = json.loads((ROOT / "frontend/src/featureEvidence.json").read_text())[
        "importance"
    ][::-1]
    fig = canvas("Credit score flags rank among the strongest predictors", 5.6)
    ax = fig.add_axes([0.29, 0.17, 0.65, 0.72])
    ax.barh(
        [labels[r["feature"]] for r in rows],
        [r["drop"] for r in rows],
        height=0.58,
        xerr=[r["sd"] for r in rows],
        capsize=4,
        ecolor=INK,
        color="#78a4cb",
    )
    for i, r in enumerate(rows):
        ax.text(r["drop"] + r["sd"] + 0.16, i, f"{r['drop']:.2f}", va="center")
    ax.set(xlim=(0, 10.7), xlabel="Mean accuracy drop (percentage points)")
    save(fig, "permutation-importance")


def errors(data):
    fig = canvas("Most missed defaults fall in the lowest risk band", 4.6)
    a = fig.add_axes([0.15, 0.2, 0.29, 0.57])
    m = np.array([[data["tn"], data["fp"]], [data["fn"], data["tp"]]])
    a.imshow(m, cmap="Blues", vmin=0, vmax=m.max(), aspect="auto")
    for (i, j), v in np.ndenumerate(m):
        a.text(
            j,
            i,
            f"{v:,}",
            ha="center",
            va="center",
            fontsize=18,
            color="white" if i == j else INK,
            weight="bold",
        )
    labels = ["No default", "Default"]
    a.set(
        xticks=[0, 1],
        xticklabels=labels,
        yticks=[0, 1],
        yticklabels=labels,
        xlabel="Predicted",
        ylabel="Actual",
    )
    b = fig.add_axes([0.57, 0.2, 0.39, 0.57])
    bands = data["bands"]
    for key, color, offset, label in [
        ("fn", RUST, -0.18, "Missed defaults"),
        ("fp", BLUE, 0.18, "False alarms"),
    ]:
        bars = b.barh(
            np.arange(3) + offset,
            [v[key] for v in bands],
            height=0.33,
            color=color,
            label=label,
        )
        b.bar_label(bars, padding=5)
    b.set(
        yticks=range(3),
        yticklabels=[v["band"] for v in bands],
        xticks=[],
        xlim=(0, 250),
        xlabel="Errors by total risk points",
    )
    b.invert_yaxis()
    b.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False, fontsize=11
    )
    save(fig, "holdout-errors")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    data = json.loads((ROOT / "results/insights.json").read_text())
    with mpl.rc_context({"font.size": 12, "text.color": INK, "axes.labelcolor": INK}):
        overview(data["exploration"])
        deciles(data["exploration"])
        impact()
        curves(data["evaluation"])
        importance()
        errors(data["evaluation"])
