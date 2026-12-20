"""Reconstructed educational implementation based on the supplied Python for AI slides.

This is not the historical notebook and its results must not be confused with the
original slide results. No real dataset is bundled.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["budget", "runtime"]
CATEGORICAL = ["main_genre"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "revenue"
REQUIRED = {"budget", "runtime", "genres", "revenue"}


def parse_main_genre(value: Any) -> str:
    """Extract the first name from the Kaggle genres list without using eval()."""
    if isinstance(value, str):
        if not value.strip():
            return "Unknown"
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return "Unknown"
    if not isinstance(value, list) or not value:
        return "Unknown"
    first = value[0]
    if not isinstance(first, dict):
        return "Unknown"
    name = first.get("name")
    return name.strip() if isinstance(name, str) and name.strip() else "Unknown"


def clean_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    missing = REQUIRED - set(raw.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes : {', '.join(sorted(missing))}")
    df = raw[["budget", "runtime", "genres", "revenue"]].copy()
    count = len(df)
    for col in ("budget", "runtime", "revenue"):
        df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    # Slides: exclude invalid budgets/revenues. Runtime remains missing for the
    # training-only imputer; runtime <= 0 is treated as missing by this reproduction.
    df = df.loc[df["budget"].gt(0) & df["revenue"].gt(0)].copy()
    df.loc[df["runtime"].le(0), "runtime"] = np.nan
    df["main_genre"] = df["genres"].map(parse_main_genre)
    report = {
        "input_rows": int(count),
        "valid_rows": int(len(df)),
        "dropped_invalid_budget_or_revenue": int(count - len(df)),
        "missing_or_invalid_runtime": int(df["runtime"].isna().sum()),
        "unknown_main_genre": int(df["main_genre"].eq("Unknown").sum()),
    }
    if len(df) < 20:
        raise ValueError("Au moins 20 films valides sont nécessaires à cette démonstration.")
    return df[FEATURES + [TARGET]].reset_index(drop=True), report


def build_pipeline(seed: int = 42, trees: int = 200) -> Pipeline:
    if trees < 1:
        raise ValueError("Le nombre d'arbres doit être positif.")
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("genre", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([
        ("preprocess", preprocess),
        ("regressor", RandomForestRegressor(n_estimators=trees, random_state=seed, n_jobs=1)),
    ])


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def demo_data(n: int = 400, seed: int = 2026) -> pd.DataFrame:
    """Generate fictional metadata to test the pipeline only, not model quality."""
    rng = np.random.default_rng(seed)
    genres = np.array(["Drama", "Comedy", "Action", "Animation", "Thriller"])
    genre = rng.choice(genres, n)
    budget = rng.lognormal(np.log(12_000_000), 1.0, n).clip(100_000, 180_000_000)
    runtime = rng.normal(108, 18, n).clip(65, 200)
    effects = np.array([{"Drama": 1.0, "Comedy": 1.3, "Action": 2.1,
                         "Animation": 1.8, "Thriller": 1.4}[x] for x in genre])
    revenue = (budget * effects + 75_000 * runtime + rng.normal(0, 7_000_000, n)).clip(20_000)
    runtime[rng.random(n) < .07] = np.nan
    df = pd.DataFrame({"budget": budget, "runtime": runtime,
                       "genres": [str([{"name": str(x)}]) for x in genre], "revenue": revenue})
    # Explicit invalid samples exercise the cleaning path.
    df.loc[0, "budget"] = 0
    df.loc[1, "revenue"] = 0
    return df


def train_and_evaluate(clean: pd.DataFrame, seed: int = 42, trees: int = 200):
    X = clean[FEATURES]
    y = clean[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=seed)
    pipeline = build_pipeline(seed, trees)
    pipeline.fit(X_train, y_train)
    prediction = pipeline.predict(X_test)
    baseline = DummyRegressor(strategy="median").fit(X_train, y_train)
    metrics = {
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "test_fraction_requested": 0.20,
        "random_state_reconstruction": seed,
        "n_estimators_reconstruction": trees,
        "random_forest": regression_metrics(y_test, prediction),
        "median_baseline": regression_metrics(y_test, baseline.predict(X_test)),
    }
    predictions = X_test.copy()
    predictions["actual_revenue"] = y_test
    predictions["predicted_revenue"] = prediction
    predictions["residual"] = y_test - prediction
    return pipeline, metrics, predictions


def exploratory_analysis(clean: pd.DataFrame, output: Path, label: str) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    stats = {
        "budget_revenue_pearson": _finite_or_none(clean["budget"].corr(clean[TARGET])),
        "runtime_revenue_pearson": _finite_or_none(clean["runtime"].corr(clean[TARGET])),
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(clean["budget"], clean[TARGET], s=10, alpha=.36, color="#1e5b90")
    axes[0].set(xscale="log", yscale="log", xlabel="Budget (USD, log)",
                ylabel="Revenu (USD, log)", title="Budget et revenu")
    axes[1].scatter(clean["runtime"], clean[TARGET] / 1e6, s=10, alpha=.36, color="#168775")
    axes[1].set(xlabel="Durée (min)", ylabel="Revenu (millions USD)", title="Durée et revenu")
    fig.suptitle(label)
    fig.tight_layout()
    fig.savefig(output / "eda_scatter.png", dpi=150)
    plt.close(fig)
    genre = (clean.groupby("main_genre")[TARGET].agg(["mean", "count"])
             .sort_values("mean", ascending=False))
    genre.to_csv(output / "genre_summary.csv", encoding="utf-8")
    top = genre.head(15).sort_values("mean")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top.index, top["mean"] / 1e6, color="#346b9d")
    ax.set(xlabel="Revenu moyen (millions USD)", title="Revenu moyen par genre (15 premiers)")
    fig.suptitle(label)
    fig.tight_layout()
    fig.savefig(output / "genre_revenue.png", dpi=150)
    plt.close(fig)
    return stats


def _finite_or_none(value) -> float | None:
    return float(value) if np.isfinite(value) else None


def evaluation_plots(model: Pipeline, predictions: pd.DataFrame, output: Path, label: str) -> None:
    actual = predictions["actual_revenue"] / 1e6
    predicted = predictions["predicted_revenue"] / 1e6
    top = float(max(actual.max(), predicted.max()))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(actual, predicted, s=13, alpha=.5, color="#1e5b90")
    axes[0].plot([0, top], [0, top], "--", color="#777")
    axes[0].set(xlabel="Revenu réel (M USD)", ylabel="Revenu prédit (M USD)",
                title="Prédiction sur test")
    axes[1].scatter(predicted, predictions["residual"] / 1e6, s=13, alpha=.5, color="#168775")
    axes[1].axhline(0, linestyle="--", color="#777")
    axes[1].set(xlabel="Revenu prédit (M USD)", ylabel="Résidu (M USD)",
                title="Analyse des résidus")
    fig.suptitle(label)
    fig.tight_layout()
    fig.savefig(output / "evaluation.png", dpi=150)
    plt.close(fig)
    names = model.named_steps["preprocess"].get_feature_names_out()
    importance = pd.DataFrame({"feature": names,
                               "importance": model.named_steps["regressor"].feature_importances_})
    importance.sort_values("importance", ascending=False).to_csv(
        output / "feature_importance.csv", index=False)


def run_experiment(raw: pd.DataFrame, output: Path, *, source_label: str,
                   seed: int = 42, trees: int = 200, input_sha256: str | None = None) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    clean, cleaning = clean_data(raw)
    label = ("Démonstration SYNTHÉTIQUE — pas de résultats historiques"
             if source_label == "synthetic_demo" else "Reconstruction — données réelles fournies")
    eda = exploratory_analysis(clean, output, label)
    model, metrics, predictions = train_and_evaluate(clean, seed, trees)
    result = {
        "source": source_label,
        "input_sha256": input_sha256,
        "warning": "Résultats de la reconstruction, pas ceux des diapositives historiques.",
        "cleaning": cleaning,
        "eda": eda,
        "evaluation": metrics,
    }
    predictions.to_csv(output / "test_predictions.csv", index=False)
    evaluation_plots(model, predictions, output, label)
    joblib.dump(model, output / "model.joblib")
    (output / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="movies_metadata.csv (Kaggle)")
    source.add_argument("--demo", action="store_true", help="fictional data, smoke test only")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trees", type=int, default=200)
    args = parser.parse_args()
    if args.demo:
        raw = demo_data()
        output = args.output or Path("outputs/demo")
        source_label, digest = "synthetic_demo", None
    else:
        raw = pd.read_csv(args.data, low_memory=False)
        output = args.output or Path("outputs/real")
        source_label = "supplied_movies_metadata_csv"
        digest = hashlib.sha256(args.data.read_bytes()).hexdigest()
    result = run_experiment(raw, output, source_label=source_label,
                            seed=args.seed, trees=args.trees, input_sha256=digest)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
