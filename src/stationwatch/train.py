"""Train and compare StationWatch classification models."""

import json
import subprocess
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import Config
from .data import prepare_data
from .tracking import log_run


def get_code_version():
    """Return the current Git commit or unknown."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def evaluate_model(model, X, y, threshold=0.5):
    """Calculate binary classification metrics."""
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
    }


def build_model(model_type, settings, seed):
    """Build a model using the supplied experiment settings."""
    if model_type == "logistic_regression":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=settings["logistic_c"],
                max_iter=2000,
                random_state=seed,
                class_weight="balanced",
            ),
        )

    if model_type == "random_forest":
        return RandomForestClassifier(
            n_estimators=settings["forest_n_estimators"],
            max_depth=settings["forest_max_depth"],
            random_state=seed,
            class_weight="balanced",
            n_jobs=1,
        )

    raise ValueError(f"Unsupported model type: {model_type}")


def run_sweep(config_path="configs/base.yaml", overrides=None):
    """Run the baseline and six model experiments."""
    config = Config.from_sources(yaml_path=config_path, overrides=overrides)
    data = prepare_data(config.seed)

    train_df = data["train"]
    val_df = data["validation"]

    X_train = train_df.drop(columns=["runs_empty"])
    y_train = train_df["runs_empty"]

    X_val = val_df.drop(columns=["runs_empty"])
    y_val = val_df["runs_empty"]

    fingerprint = data["fingerprint"]
    code_version = get_code_version()

    output_dir = Path("reports")
    output_dir.mkdir(parents=True, exist_ok=True)

    runs_dir = Path(config.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)

    # Most-common-label baseline.
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)

    baseline_metrics = evaluate_model(baseline, X_val, y_val, config.threshold)

    baseline_record = {
        "run_type": "baseline",
        "model_type": "most_frequent",
        "settings": {"strategy": "most_frequent"},
        "seed": config.seed,
        "data_fingerprint": fingerprint,
        "code_version": code_version,
        "validation_metrics": baseline_metrics,
    }

    log_run(baseline_record, config.runs_dir)

    print("\nBASELINE")
    print(baseline_metrics)

    # Three Logistic Regression experiments.
    experiments = [
        {
            "model_type": "logistic_regression",
            "settings": {"logistic_c": 0.1},
        },
        {
            "model_type": "logistic_regression",
            "settings": {"logistic_c": 1.0},
        },
        {
            "model_type": "logistic_regression",
            "settings": {"logistic_c": 10.0},
        },
        {
            "model_type": "random_forest",
            "settings": {
                "forest_n_estimators": 100,
                "forest_max_depth": 5,
            },
        },
        {
            "model_type": "random_forest",
            "settings": {
                "forest_n_estimators": 200,
                "forest_max_depth": 8,
            },
        },
        {
            "model_type": "random_forest",
            "settings": {
                "forest_n_estimators": 300,
                "forest_max_depth": 12,
            },
        },
    ]

    records = []

    for number, experiment in enumerate(experiments, start=1):
        model_type = experiment["model_type"]
        settings = experiment["settings"]

        model = build_model(model_type, settings, config.seed)
        model.fit(X_train, y_train)

        metrics = evaluate_model(model, X_val, y_val, config.threshold)

        record = {
            "run_type": "model",
            "experiment": number,
            "model_type": model_type,
            "settings": settings,
            "seed": config.seed,
            "data_fingerprint": fingerprint,
            "code_version": code_version,
            "validation_metrics": metrics,
        }

        log_run(record, config.runs_dir)
        records.append(record)

        print(f"\nExperiment {number}: {model_type}")
        print("Settings:", settings)
        print("Validation:", metrics)

    # Save the experiment results.
    rows = []

    for record in records:
        row = {
            "experiment": record["experiment"],
            "model_type": record["model_type"],
            "settings": json.dumps(record["settings"]),
            **record["validation_metrics"],
        }
        rows.append(row)

    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "results.csv", index=False)

    # Choose using validation F1 only.
    winner = max(
        records,
        key=lambda record: record["validation_metrics"]["f1"],
    )

    with (output_dir / "best_config.json").open("w", encoding="utf-8") as file:
        json.dump(winner, file, indent=2)

    print("\nBEST MODEL")
    print("Model:", winner["model_type"])
    print("Settings:", winner["settings"])
    print("Validation metrics:", winner["validation_metrics"])

    print("\nResults saved to reports/results.csv")
    print("Run history saved to runs/runs.jsonl")

    return winner

    # if __name__ == "__main__":
    run_sweep()


def run_seed_repeats():
    """Repeat the selected configuration with three seeds."""

    seeds = [42, 123, 2026]
    settings = {"logistic_c": 1.0}
    results = []

    for seed in seeds:
        data = prepare_data(seed)

        train_df = data["train"]
        val_df = data["validation"]

        X_train = train_df.drop(columns=["runs_empty"])
        y_train = train_df["runs_empty"]

        X_val = val_df.drop(columns=["runs_empty"])
        y_val = val_df["runs_empty"]

        model = build_model(
            "logistic_regression",
            settings,
            seed,
        )
        model.fit(X_train, y_train)

        metrics = evaluate_model(model, X_val, y_val)

        # Repeat the same run to check reproducibility.
        repeated_model = build_model(
            "logistic_regression",
            settings,
            seed,
        )
        repeated_model.fit(X_train, y_train)

        repeated_metrics = evaluate_model(
            repeated_model,
            X_val,
            y_val,
        )

        if metrics != repeated_metrics:
            raise RuntimeError(f"Reproducibility check failed for seed {seed}")

        record = {
            "seed": seed,
            "model_type": "logistic_regression",
            "settings": settings,
            "data_fingerprint": data["fingerprint"],
            "validation_metrics": metrics,
            "reproducibility": True,
        }

        log_run(record)

        results.append(
            {
                "seed": seed,
                **metrics,
            }
        )

        print(f"\nSeed {seed}")
        print("Validation metrics:", metrics)
        print("Reproducibility: PASS")

    output = Path("reports")
    output.mkdir(exist_ok=True)

    pd.DataFrame(results).to_csv(
        output / "seed_results.csv",
        index=False,
    )

    print("\nThree-seed results saved.")
    print("File: reports/seed_results.csv")

    return results


if __name__ == "__main__":
    from .cli import parse_config_args

    config_path, overrides = parse_config_args()
    run_sweep(config_path=config_path, overrides=overrides)
    run_seed_repeats()
