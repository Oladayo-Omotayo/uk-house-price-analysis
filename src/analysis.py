"""Exploratory analysis and price-prediction models.

Reads the processed sample built by ``download_data.py`` (HM Land Registry
Price Paid Data, Category A transactions, England and Wales), writes
aggregate tables to ``results/``, figures (PNG + SVG) to ``figures/`` and a
machine-readable ``results/summary.json`` whose numbers are quoted in the
README. No address-level rows are output anywhere: every table and figure
is an aggregate.

Modelling: predict log(price) with a time-based split (train Jan-Jul,
test Aug-Sep 2026). Location enters as smoothed target encodings of
district / county / town computed on the training period only
(out-of-fold for training rows), which keeps the feature matrix small
while still letting the model use local price levels.

Usage:
    python src/analysis.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

# Cap BLAS/OpenMP threads: with several models back to back, unbounded
# threading mostly causes contention rather than speed on typical laptops.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "transactions_2026_jan_09.csv.gz"
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"

TYPE_LABELS = {
    "D": "Detached",
    "S": "Semi-detached",
    "T": "Terraced",
    "F": "Flat / maisonette",
    "O": "Other",
}
TENURE_LABELS = {"F": "Freehold", "L": "Leasehold", "U": "Unknown"}
SOURCE_NOTE = (
    "Source: HM Land Registry Price Paid Data (Open Government Licence), "
    "Category A sales, England & Wales, Jan-Sep 2026."
)

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "font.size": 10})


def save(fig: plt.Figure, name: str) -> None:
    """Save every figure as both PNG and SVG (SVG is embedded in README)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png")
    fig.savefig(FIG_DIR / f"{name}.svg")
    plt.close(fig)
    print(f"  figures/{name}.png + .svg")


def gbp(x: float) -> str:
    return f"£{x:,.0f}"


# --------------------------------------------------------------------------- #
# Load & clean
# --------------------------------------------------------------------------- #
def load() -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(DATA, parse_dates=["date_of_transfer"])
    n_raw = len(df)
    # Drop implausible / non-market prices (a handful of £800-£10k transfers
    # and a long tail above £10m). Counted and reported, not hidden.
    df = df[df["price"].between(10_000, 10_000_000)].copy()
    info = {"rows_in_sample": int(n_raw), "rows_after_price_filter": int(len(df)),
            "rows_removed_by_price_filter": int(n_raw - len(df))}
    df["month"] = df["date_of_transfer"].dt.month
    df["log_price"] = np.log(df["price"])
    df["property_type_label"] = df["property_type"].map(TYPE_LABELS)
    df["tenure_label"] = df["duration"].map(TENURE_LABELS)
    df["new_build"] = (df["old_new"] == "Y").astype(int)
    return df, info


# --------------------------------------------------------------------------- #
# Exploratory analysis
# --------------------------------------------------------------------------- #
def group_medians(df: pd.DataFrame, col: str) -> pd.DataFrame:
    out = (
        df.groupby(col)["price"]
        .agg(n="size", median="median", mean="mean",
             p25=lambda s: s.quantile(0.25), p75=lambda s: s.quantile(0.75))
        .sort_values("median", ascending=False)
    )
    return out


def eda(df: pd.DataFrame) -> dict:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict = {}
    price = df["price"]
    summary["price"] = {
        "median": float(price.median()), "mean": float(price.mean()),
        "p25": float(price.quantile(0.25)), "p75": float(price.quantile(0.75)),
        "p95": float(price.quantile(0.95)),
    }
    print(f"Median price {gbp(price.median())}, mean {gbp(price.mean())}, "
          f"IQR {gbp(price.quantile(.25))}-{gbp(price.quantile(.75))}")

    # Tables ------------------------------------------------------------- #
    by_type = group_medians(df, "property_type_label")
    by_tenure = group_medians(df, "tenure_label")
    by_new = group_medians(df.assign(kind=np.where(df.new_build, "New build", "Established")), "kind")
    county = group_medians(df, "county")
    district = group_medians(df, "district")
    monthly = (
        df.groupby("month")["price"]
        .agg(n="size", median="median", mean="mean")
        .reset_index()
    )
    new_share_by_month = df.groupby("month")["new_build"].mean().rename("new_build_share")
    monthly = monthly.join(new_share_by_month, on="month")

    by_type.to_csv(RES_DIR / "median_by_property_type.csv")
    county.to_csv(RES_DIR / "median_by_county.csv")
    district.to_csv(RES_DIR / "median_by_district.csv")
    monthly.to_csv(RES_DIR / "monthly_trend.csv", index=False)
    pd.concat(
        [by_type.assign(group="property_type"),
         by_tenure.assign(group="tenure"),
         by_new.assign(group="new_build")]
    ).to_csv(RES_DIR / "group_medians.csv")

    summary["by_property_type"] = {
        k: {"n": int(r["n"]), "median": float(r["median"])} for k, r in by_type.iterrows()
    }
    summary["by_tenure"] = {
        k: {"n": int(r["n"]), "median": float(r["median"])} for k, r in by_tenure.iterrows()
    }
    summary["new_build"] = {
        "n": int(df.new_build.sum()), "share": float(df.new_build.mean()),
        "median_new": float(by_new.loc["New build", "median"]),
        "median_established": float(by_new.loc["Established", "median"]),
    }
    # New-build premium within each property type (composition-adjusted view)
    within = (
        df.groupby(["property_type_label", "new_build"])["price"].median().unstack()
    )
    within.columns = ["established", "new_build"]
    within["premium_pct"] = (within["new_build"] / within["established"] - 1) * 100
    within.to_csv(RES_DIR / "new_build_premium_by_type.csv")
    summary["new_build_premium_by_type_pct"] = {
        k: float(v) for k, v in within["premium_pct"].items()
    }

    county_big = county[county.n >= 500]
    summary["county_highest"] = {
        k: {"n": int(r["n"]), "median": float(r["median"])}
        for k, r in county_big.head(5).iterrows()
    }
    summary["county_lowest"] = {
        k: {"n": int(r["n"]), "median": float(r["median"])}
        for k, r in county_big.tail(5).iterrows()
    }
    dist_big = district[district.n >= 200]
    summary["district_highest"] = {
        k: {"n": int(r["n"]), "median": float(r["median"])}
        for k, r in dist_big.head(5).iterrows()
    }
    summary["district_lowest"] = {
        k: {"n": int(r["n"]), "median": float(r["median"])}
        for k, r in dist_big.tail(5).iterrows()
    }
    summary["monthly"] = monthly.round(4).to_dict("records")
    summary["n_districts"] = int(df.district.nunique())
    summary["n_counties"] = int(df.county.nunique())
    summary["n_towns"] = int(df.town_city.nunique())

    # Figures ------------------------------------------------------------ #
    # 1. Price distribution (log scale)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(np.log10(price), bins=80, color="#4C72B0", edgecolor="none")
    med = price.median()
    ax.axvline(np.log10(med), color="#C44E52", lw=2,
               label=f"Median {gbp(med)}")
    ax.axvline(np.log10(price.mean()), color="#DD8452", lw=2, ls="--",
               label=f"Mean {gbp(price.mean())}")
    ticks = [50_000, 100_000, 200_000, 300_000, 500_000, 1_000_000, 2_000_000]
    ax.set_xticks(np.log10(ticks))
    ax.set_xticklabels([gbp(t) for t in ticks], rotation=30, ha="right")
    ax.set_xlabel("Sale price (log scale)")
    ax.set_ylabel("Number of sales")
    ax.set_title("Distribution of sale prices, Jan-Sep 2026")
    ax.legend()
    fig.text(0.01, -0.02, SOURCE_NOTE, fontsize=7.5, color="grey")
    save(fig, "price_distribution")

    # 2. Median by county: highest / lowest 12 (n >= 500)
    top = county_big.head(12).iloc[::-1]
    bottom = county_big.tail(12).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, data, title, colour, xmax in [
        (axes[0], bottom, "Lowest-median counties", "#55A868", 235),
        (axes[1], top, "Highest-median counties", "#C44E52", 650),
    ]:
        ax.barh(data.index.str.title(), data["median"] / 1000, color=colour)
        for i, v in enumerate(data["median"]):
            ax.text(v / 1000 + xmax * 0.015, i, gbp(v), va="center", fontsize=8)
        ax.set_title(title)
        ax.set_xlabel("Median price (£000s)")
        ax.set_xlim(0, xmax)
        ax.tick_params(axis="y", labelsize=9)
    fig.suptitle("Median sale price by county (counties with ≥ 500 sales)")
    fig.tight_layout()
    fig.text(0.01, -0.01, SOURCE_NOTE, fontsize=7.5, color="grey")
    save(fig, "median_by_county")

    # 3. Price by property type (box, log scale)
    order = ["Detached", "Semi-detached", "Terraced", "Flat / maisonette"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    # Boxplot on log10(price) so whiskers reflect the log-scale spread
    # rather than being dragged to the £10k filter floor.
    plot_df = df.assign(log10_price=np.log10(df["price"]))
    sns.boxplot(data=plot_df, x="property_type_label", y="log10_price",
                order=order, showfliers=False, ax=ax,
                hue="property_type_label", legend=False, palette="deep")
    tick_vals = [50_000, 100_000, 200_000, 500_000, 1_000_000, 2_000_000]
    ax.set_yticks(np.log10(tick_vals))
    ax.set_yticklabels([gbp(t) for t in tick_vals])
    for i, label in enumerate(order):
        sub = df[df.property_type_label == label]
        ax.text(i, np.log10(sub["price"].quantile(0.75)) + 0.16,
                f"median {gbp(sub['price'].median())}\nn={len(sub):,}",
                ha="center", fontsize=8.5)
    ax.set_xlabel("")
    ax.set_ylabel("Sale price (log scale)")
    ax.set_title("Sale price by property type (box = IQR, line = median)")
    fig.text(0.01, -0.02, SOURCE_NOTE, fontsize=7.5, color="grey")
    save(fig, "price_by_property_type")

    # 4. Tenure and new-build medians
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, data, title in [
        (axes[0], by_tenure, "Tenure"),
        (axes[1], by_new.reindex(["Established", "New build"]), "New build vs established"),
    ]:
        ax.bar(data.index, data["median"] / 1000, color=["#4C72B0", "#DD8452"][: len(data)])
        for i, (v, n) in enumerate(zip(data["median"], data["n"])):
            ax.text(i, v / 1000 + 8, f"{gbp(v)}\nn={n:,}", ha="center", fontsize=9)
        ax.set_title(title)
        ax.set_ylabel("Median price (£000s)")
        ax.set_ylim(0, data["median"].max() / 1000 * 1.25)
    fig.suptitle("Median price by tenure and by new-build status")
    fig.text(0.01, -0.02, SOURCE_NOTE, fontsize=7.5, color="grey")
    save(fig, "median_by_tenure_newbuild")

    # 5. Monthly trend: median price + sales volume
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(monthly["month"], monthly["n"], color="#B9C9E2", label="Sales registered")
    ax.set_xlabel("Month of transfer (2026)")
    ax.set_ylabel("Number of sales")
    ax.set_xticks(monthly["month"])
    ax2 = ax.twinx()
    ax2.plot(monthly["month"], monthly["median"] / 1000, color="#C44E52",
             marker="o", lw=2, label="Median price")
    ax2.set_ylabel("Median price (£000s)", color="#C44E52")
    ax2.set_ylim(250, 330)
    ax.set_title("Monthly sales volume and median price")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=9)
    fig.text(0.01, -0.02, SOURCE_NOTE + " Later months are under-counted "
             "because registrations lag transfers.", fontsize=7.5, color="grey")
    save(fig, "monthly_trend")

    return summary


# --------------------------------------------------------------------------- #
# Modelling
# --------------------------------------------------------------------------- #
def smoothed_target_encoding(
    train: pd.DataFrame, test: pd.DataFrame, col: str, target: str,
    smoothing: float, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed mean-target encoding.

    Training rows get out-of-fold encodings (so a row never encodes its own
    target); test rows get encodings from the full training period. Unseen
    categories fall back to the training global mean.
    """
    global_mean = train[target].mean()

    def encode(fit: pd.DataFrame, apply_to: pd.DataFrame) -> np.ndarray:
        stats = fit.groupby(col)[target].agg(["mean", "size"])
        smooth = (stats["mean"] * stats["size"] + global_mean * smoothing) / (
            stats["size"] + smoothing
        )
        return apply_to[col].map(smooth).fillna(global_mean).to_numpy()

    oof = np.full(len(train), global_mean)
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    for fit_idx, val_idx in kf.split(train):
        oof[val_idx] = encode(train.iloc[fit_idx], train.iloc[val_idx])
    return oof, encode(train, test)


def build_features(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    X_train = pd.DataFrame(index=train.index)
    X_test = pd.DataFrame(index=test.index)
    for frame, src in [(X_train, train), (X_test, test)]:
        frame["property_type"] = src["property_type"].to_numpy()
        frame["duration"] = src["duration"].to_numpy()
        frame["new_build"] = src["new_build"].to_numpy()
        frame["month"] = src["month"].to_numpy()
        frame["month_sin"] = np.sin(2 * np.pi * src["month"] / 12).to_numpy()
        frame["month_cos"] = np.cos(2 * np.pi * src["month"] / 12).to_numpy()
    for col, smoothing in [("district", 50), ("county", 50), ("town_city", 100)]:
        enc_train, enc_test = smoothed_target_encoding(
            train, test, col, "log_price", smoothing
        )
        X_train[f"{col}_te"] = enc_train
        X_test[f"{col}_te"] = enc_test
    return X_train, X_test


def evaluate(name: str, y_true_log: np.ndarray, pred_log: np.ndarray) -> dict:
    y_true, y_pred = np.exp(y_true_log), np.exp(pred_log)
    return {
        "model": name,
        "r2_log_price": float(r2_score(y_true_log, pred_log)),
        "mae_gbp": float(mean_absolute_error(y_true, y_pred)),
        "rmse_gbp": float(root_mean_squared_error(y_true, y_pred)),
        "median_abs_pct_error": float(np.median(np.abs(y_pred - y_true) / y_true) * 100),
    }


def modelling(df: pd.DataFrame) -> dict:
    train = df[df.month <= 7].copy()   # Jan-Jul 2026
    test = df[df.month >= 8].copy()    # Aug-Sep 2026 (time-based split)
    print(f"Train Jan-Jul: {len(train):,} rows | Test Aug-Sep: {len(test):,} rows")
    X_train, X_test = build_features(train, test)
    y_train, y_test = train["log_price"].to_numpy(), test["log_price"].to_numpy()

    cat = ["property_type", "duration"]
    num_all = [c for c in X_train.columns if c not in cat]
    num_no_loc = [c for c in num_all if not c.endswith("_te")]

    def make_pipeline(estimator, numeric: list[str]) -> Pipeline:
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
            ("num", StandardScaler(), numeric),
        ])
        return Pipeline([("pre", pre), ("model", estimator)])

    models = {
        "Baseline (train median)": None,
        "Ridge linear (no location)": make_pipeline(Ridge(alpha=1.0), num_no_loc),
        "Ridge linear (+ location)": make_pipeline(Ridge(alpha=1.0), num_all),
        "Random forest (+ location)": make_pipeline(
            # min_samples_leaf=20 keeps trees compact on ~350k rows with
            # negligible accuracy cost for these smooth encoded features.
            RandomForestRegressor(n_estimators=150, min_samples_leaf=20,
                                  n_jobs=-1, random_state=42), num_all),
        "Hist. gradient boosting (+ location)": make_pipeline(
            HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08,
                                          max_leaf_nodes=31, random_state=42),
            num_all),
    }

    results, predictions, fitted = [], {}, {}
    for name, model in models.items():
        if model is None:
            pred = np.full(len(y_test), np.median(y_train))
        else:
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            fitted[name] = model
        predictions[name] = pred
        row = evaluate(name, y_test, pred)
        results.append(row)
        print(f"{name:42s} R2(log)={row['r2_log_price']:.3f}  "
              f"MAE={gbp(row['mae_gbp'])}  RMSE={gbp(row['rmse_gbp'])}  "
              f"MedAPE={row['median_abs_pct_error']:.1f}%")

    metrics = pd.DataFrame(results)
    metrics.to_csv(RES_DIR / "model_metrics.csv", index=False)
    best_name = metrics.loc[metrics.r2_log_price.idxmax(), "model"]
    best_pred = predictions[best_name]

    # Interpretable coefficients from the linear model with location
    lin = fitted["Ridge linear (+ location)"]
    feature_names = lin.named_steps["pre"].get_feature_names_out()
    coefs = dict(zip(feature_names, lin.named_steps["model"].coef_))
    coef_summary = {
        k.replace("cat__", "").replace("num__", ""): float(v)
        for k, v in coefs.items()
    }
    pd.Series(coef_summary, name="coefficient_log_price").to_csv(
        RES_DIR / "linear_coefficients.csv"
    )

    # Random-forest importances, grouped back to original features
    rf = fitted["Random forest (+ location)"]
    rf_names = rf.named_steps["pre"].get_feature_names_out()
    imp = pd.Series(rf.named_steps["model"].feature_importances_, index=rf_names)
    grouped = {}
    for name, value in imp.items():
        clean = name.replace("cat__", "").replace("num__", "")
        for prefix in ["property_type", "duration"]:
            if clean.startswith(prefix):
                clean = prefix
        grouped[clean] = grouped.get(clean, 0.0) + float(value)
    importance = pd.Series(grouped).sort_values(ascending=False)
    importance.to_csv(RES_DIR / "rf_feature_importance.csv", header=["importance"])

    # Error of best model by property type and price band
    test_out = test.assign(pred_price=np.exp(best_pred))
    test_out["abs_pct_error"] = (
        (test_out.pred_price - test_out.price).abs() / test_out.price * 100
    )
    err_by_type = test_out.groupby("property_type_label").agg(
        n=("price", "size"), median_price=("price", "median"),
        mae=("price", lambda s: np.abs(s - test_out.loc[s.index, "pred_price"]).mean()),
        median_abs_pct_error=("abs_pct_error", "median"),
    )
    err_by_type.to_csv(RES_DIR / "best_model_error_by_type.csv")

    # Figures ------------------------------------------------------------ #
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    # Hexbin in log10(price) coordinates (hexbinning on a log-scaled axis
    # directly would produce giant distorted hexagons).
    hb = ax.hexbin(np.log10(np.exp(y_test)), np.log10(np.exp(best_pred)),
                   gridsize=45, bins="log", cmap="viridis", mincnt=1)
    lims = [np.log10(30_000), np.log10(3_000_000)]
    ax.plot(lims, lims, color="#C44E52", lw=1.5, label="Perfect prediction")
    ax.set_xlim(lims); ax.set_ylim(lims)
    tick_vals = [50_000, 100_000, 200_000, 500_000, 1_000_000, 2_000_000]
    ax.set_xticks(np.log10(tick_vals)); ax.set_yticks(np.log10(tick_vals))
    ax.set_xticklabels([gbp(t) for t in tick_vals], rotation=30, ha="right")
    ax.set_yticklabels([gbp(t) for t in tick_vals])
    ax.set_xlabel("Actual price (log scale)")
    ax.set_ylabel("Predicted price (log scale)")
    ax.set_title(f"Predicted vs actual price, Aug-Sep 2026\n{best_name}")
    ax.legend(loc="upper left")
    fig.colorbar(hb, ax=ax, label="Sales per hexbin (log count)")
    fig.text(0.01, -0.01, SOURCE_NOTE, fontsize=7.5, color="grey")
    save(fig, "predicted_vs_actual")

    labels = {
        "district_te": "District (target-encoded)",
        "town_city_te": "Town/city (target-encoded)",
        "county_te": "County (target-encoded)",
        "property_type": "Property type",
        "duration": "Tenure",
        "new_build": "New build",
        "month": "Month",
        "month_sin": "Month (sin)",
        "month_cos": "Month (cos)",
    }
    plot_imp = importance.rename(index=labels).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(plot_imp.index, plot_imp.values, color="#4C72B0")
    for i, v in enumerate(plot_imp.values):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=9)
    ax.set_xlabel("Random-forest impurity importance (grouped)")
    ax.set_title("What drives predicted price? (random forest)")
    fig.text(0.01, -0.02, SOURCE_NOTE, fontsize=7.5, color="grey")
    save(fig, "feature_importance")

    return {
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "metrics": results, "best_model": best_name,
        "linear_coefficients": coef_summary,
        "rf_importance_grouped": {k: float(v) for k, v in importance.items()},
        "best_model_error_by_type": {
            k: {c: float(r[c]) for c in err_by_type.columns}
            for k, r in err_by_type.iterrows()
        },
    }


def main() -> None:
    import sys

    sys.stdout.reconfigure(line_buffering=True)
    df, info = load()
    print(f"Sample rows: {info['rows_in_sample']:,}; after price filter: "
          f"{info['rows_after_price_filter']:,} "
          f"(removed {info['rows_removed_by_price_filter']:,})")
    summary = {"data": info, "period": "2026-01-01 to 2026-09-30 (transfer date)"}
    summary.update(eda(df))
    summary["modelling"] = modelling(df)
    with open(RES_DIR / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print("Wrote results/summary.json")


if __name__ == "__main__":
    main()
