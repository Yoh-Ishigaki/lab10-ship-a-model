"""Score the selected registered model on the held-out test split once."""

from __future__ import annotations

import json
import os
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from bike_data import FEATURES, TARGET

from .data import prepare_data
from .registry import load_model


def evaluate_final() -> dict:
    """Evaluate the chosen registry version once and save reports/final.json."""
    model_root = Path(os.environ.get("MODEL_ROOT", "registry"))
    model_version = os.environ.get("MODEL_VERSION", "v0001")
    version_dir = model_root / model_version
    model, metadata = load_model(version_dir)

    output_path = Path("reports/final.json")
    if output_path.exists():
        raise FileExistsError(
            f"{output_path} already exists. Refusing to score the test split again."
        )

    seed = int(metadata["seed"])
    data = prepare_data(seed)
    if data["fingerprint"] != metadata["data_fingerprint"]:
        raise ValueError(
            "Training-data fingerprint does not match the registered model."
        )

    test_df = data["test"]
    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]
    threshold = float(metadata.get("threshold", 0.5))

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    actual = y_test.to_numpy()
    metrics = {
        "accuracy": float(accuracy_score(actual, predictions)),
        "precision": float(precision_score(actual, predictions, zero_division=0)),
        "recall": float(recall_score(actual, predictions, zero_division=0)),
        "f1": float(f1_score(actual, predictions, zero_division=0)),
    }
    false_negatives = int(((actual == 1) & (predictions == 0)).sum())
    false_positives = int(((actual == 0) & (predictions == 1)).sum())

    result = {
        "model_version": metadata["version"],
        "model_type": metadata["model_type"],
        "seed": seed,
        "data_fingerprint": data["fingerprint"],
        "test_rows": len(test_df),
        "threshold": threshold,
        "test_metrics": metrics,
        "false_negatives": false_negatives,
        "false_positives": false_positives,
        "test_scored_once": True,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Final test evaluation saved to reports/final.json")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    evaluate_final()
