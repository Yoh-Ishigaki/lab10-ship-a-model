"""Gradio application for the registered StationWatch model."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import gradio as gr
import pandas as pd

from bike_data import FEATURES, make_station_hours

from .registry import load_model

# Derive weather bounds from the same fixed, invented dataset used by the lab.
_REFERENCE_DATA = make_station_hours()
_TEMP_MIN = float(_REFERENCE_DATA["temp_c"].min())
_TEMP_MAX = float(_REFERENCE_DATA["temp_c"].max())
_RAIN_MAX = float(_REFERENCE_DATA["rain_mm"].max())
_CAPACITIES = {15, 19, 23, 27, 35}
_INTEGER_FEATURES = {
    "hour",
    "weekday",
    "capacity",
    "bikes_now",
    "event_nearby",
    "minutes_since_restock",
}


def available_versions(model_root: str | Path) -> list[str]:
    """Return registered version folder names in ascending order."""
    root = Path(model_root)
    return sorted(
        (path.name for path in root.glob("v[0-9][0-9][0-9][0-9]") if path.is_dir()),
        key=lambda value: int(value[1:]),
    )


def validate_inputs(
    values: tuple[object, ...],
) -> tuple[dict[str, float] | None, str | None]:
    """Validate the eight inputs and return ordered feature values or a message."""
    if len(values) != len(FEATURES):
        return None, "Input error: exactly eight station features are required."

    parsed: dict[str, float] = {}
    for name, value in zip(FEATURES, values, strict=True):
        if value is None or (isinstance(value, str) and not value.strip()):
            return None, f"Input error: {name} is required."
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None, f"Input error: {name} must be a number."
        if not math.isfinite(number):
            return None, f"Input error: {name} must be a finite number."
        if name in _INTEGER_FEATURES and not number.is_integer():
            return None, f"Input error: {name} must be a whole number."
        parsed[name] = number

    limits = {
        "hour": (5, 22),
        "weekday": (0, 6),
        "temp_c": (_TEMP_MIN, _TEMP_MAX),
        "rain_mm": (0, _RAIN_MAX),
        "capacity": (15, 35),
        "bikes_now": (0, 35),
        "event_nearby": (0, 1),
        "minutes_since_restock": (0, 719),
    }
    for name, (minimum, maximum) in limits.items():
        if not minimum <= parsed[name] <= maximum:
            return None, (
                f"Input error: {name} must be between {minimum:g} and "
                f"{maximum:g} for this Lab 10 dataset."
            )

    if int(parsed["capacity"]) not in _CAPACITIES:
        allowed = ", ".join(str(value) for value in sorted(_CAPACITIES))
        return None, f"Input error: capacity must be one of: {allowed}."
    if parsed["bikes_now"] > parsed["capacity"]:
        return None, "Input error: bikes_now cannot exceed station capacity."

    return parsed, None


def predict_station(*values: object, model=None, threshold: float = 0.5) -> str:
    """Return a readable empty-station probability or a validation message."""
    features, error = validate_inputs(values)
    if error:
        return error
    if model is None:
        return (
            "Prediction error: the registered model is not loaded. "
            "Restart the application."
        )

    row = pd.DataFrame([[features[name] for name in FEATURES]], columns=FEATURES)
    probability = float(model.predict_proba(row)[0][1])
    decision = (
        "WARNING: station may run empty"
        if probability >= threshold
        else "No empty-station warning"
    )
    return (
        f"{decision}\n"
        f"Estimated chance of running empty in the next hour: {probability:.1%}\n"
        f"Decision threshold: {threshold:.0%}"
    )


def load_served_model(model_root: str | Path, model_version: str):
    """Load a named model, verifying its saved SHA-256 hash first."""
    root = Path(model_root)
    version_dir = root / model_version
    if not version_dir.is_dir():
        choices = available_versions(root)
        available = ", ".join(choices) if choices else "none"
        raise ValueError(
            f"Model version '{model_version}' was not found in '{root}'. "
            f"Available versions: {available}."
        )
    model, metadata = load_model(version_dir)
    threshold = float(metadata.get("threshold", 0.5))
    if not 0 < threshold < 1:
        raise ValueError(f"Invalid threshold in {version_dir / 'metadata.json'}.")
    return model, metadata, threshold


def build_app(model, metadata, threshold: float) -> gr.Interface:
    """Create the Gradio interface using the registered model."""

    def predict(*values):
        return predict_station(*values, model=model, threshold=threshold)

    inputs = [
        gr.Number(label="Hour (5–22)", value=14, precision=0),
        gr.Number(label="Weekday (0=Monday, 6=Sunday)", value=2, precision=0),
        gr.Number(label=f"Temperature °C ({_TEMP_MIN:g} to {_TEMP_MAX:g})", value=14),
        gr.Number(label=f"Rainfall mm (0 to {_RAIN_MAX:g})", value=0),
        gr.Number(
            label="Station capacity (15, 19, 23, 27 or 35)",
            value=23,
            precision=0,
        ),
        gr.Number(label="Bikes currently available", value=12, precision=0),
        gr.Number(label="Nearby event (0=no, 1=yes)", value=0, precision=0),
        gr.Number(label="Minutes since restock (0–719)", value=360, precision=0),
    ]
    return gr.Interface(
        fn=predict,
        inputs=inputs,
        outputs=gr.Textbox(label="StationWatch prediction", lines=3),
        title="StationWatch – Bike Station Empty-Risk Warning",
        description=(
            f"Serving registered model {metadata['version']} "
            f"({metadata['model_type']}). Enter all eight station-hour features. "
            "The result estimates the chance that the station runs out of bikes "
            "during the following hour. This is a demonstration using invented data."
        ),
    )


def main() -> int:
    """Load the requested registry version and start the local Gradio server."""
    model_root = os.environ.get("MODEL_ROOT", "registry")
    model_version = os.environ.get("MODEL_VERSION", "v0001")
    try:
        model, metadata, threshold = load_served_model(model_root, model_version)
    except (OSError, ValueError, KeyError) as exc:
        print(f"StationWatch startup error: {exc}", file=sys.stderr)
        return 1

    app = build_app(model, metadata, threshold)
    print(
        f"StationWatch ready | model={metadata['version']} | "
        "address=http://127.0.0.1:7860",
        flush=True,
    )
    app.launch(server_name="127.0.0.1", server_port=7860, show_error=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
