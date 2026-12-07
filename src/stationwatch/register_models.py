"""Register two versioned StationWatch model candidates."""

from sklearn.dummy import DummyClassifier

from .card import generate_model_card
from .config import Config
from .data import prepare_data
from .registry import load_model, save_model
from .train import build_model, evaluate_model


def installed_library_versions():
    """Capture the runtime versions used when a model is registered."""
    from importlib.metadata import PackageNotFoundError, version

    packages = (
        "numpy",
        "pandas",
        "scikit-learn",
        "joblib",
        "PyYAML",
        "gradio",
        "pytest",
        "ruff",
    )
    recorded = {}
    for package in packages:
        try:
            recorded[package] = version(package)
        except PackageNotFoundError:
            recorded[package] = "not-installed"
    return recorded


def register_models():
    """Train, register and verify two model versions."""

    config = Config.from_sources("configs/base.yaml")
    data = prepare_data(seed=42)

    train_df = data["train"]
    val_df = data["validation"]

    X_train = train_df.drop(columns=["runs_empty"])
    y_train = train_df["runs_empty"]

    X_val = val_df.drop(columns=["runs_empty"])
    y_val = val_df["runs_empty"]

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    baseline_metrics = evaluate_model(baseline, X_val, y_val, config.threshold)

    # Two configurations using the same training and validation split.
    experiments = [
        {
            "model_type": "logistic_regression",
            "settings": {"logistic_c": 1.0},
            "seed": 42,
        },
        {
            "model_type": "logistic_regression",
            "settings": {"logistic_c": 10.0},
            "seed": 42,
        },
    ]

    for experiment in experiments:
        model_type = experiment["model_type"]
        settings = experiment["settings"]
        seed = experiment["seed"]

        print(f"\nRegistering {model_type}")
        print("Settings:", settings)

        model = build_model(model_type, settings, seed)
        model.fit(X_train, y_train)

        metrics = evaluate_model(
            model,
            X_val,
            y_val,
            config.threshold,
        )

        metadata = {
            "model_type": model_type,
            "settings": settings,
            "seed": seed,
            "data_fingerprint": data["fingerprint"],
            "validation_metrics": metrics,
            "threshold": config.threshold,
            "baseline_metrics": baseline_metrics,
            "library_versions": installed_library_versions(),
            "intended_use": (
                "Predict whether a bike-share station "
                "will run empty during the next hour."
            ),
        }

        # Save the model and its metadata.
        version_dir = save_model(
            model,
            metadata,
            config.registry_dir,
        )

        # Generate the model card.
        with (version_dir / "metadata.json").open(encoding="utf-8") as file:
            import json

            saved_metadata = json.load(file)

        generate_model_card(
            saved_metadata,
            version_dir / "MODEL_CARD.md",
        )

        # Verify the saved model before reporting success.
        _loaded_model, verified_metadata = load_model(version_dir)

        print("Registered version:", verified_metadata["version"])
        print("Validation F1:", metrics["f1"])
        print("SHA-256:", verified_metadata["sha256"])
        print("Integrity verification: PASS")
        print("Model card:", version_dir / "MODEL_CARD.md")

    print("\nModel registration completed successfully!")


if __name__ == "__main__":
    register_models()
