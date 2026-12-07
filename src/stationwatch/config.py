"""Configuration management for StationWatch."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULTS = {
    "seed": 42,
    "model_type": "logistic_regression",
    "logistic_c": 1.0,
    "forest_n_estimators": 200,
    "forest_max_depth": 8,
    "threshold": 0.5,
    "runs_dir": "runs",
    "registry_dir": "registry",
}


@dataclass(frozen=True)
class Config:
    """Validated, immutable project configuration."""

    seed: int = 42
    model_type: str = "logistic_regression"
    logistic_c: float = 1.0
    forest_n_estimators: int = 200
    forest_max_depth: int = 8
    threshold: float = 0.5
    runs_dir: str = "runs"
    registry_dir: str = "registry"

    def __post_init__(self):
        if self.seed < 0:
            raise ValueError("seed must be non-negative")

        if self.model_type not in {
            "logistic_regression",
            "random_forest",
        }:
            raise ValueError("model_type must be logistic_regression or random_forest")

        if self.logistic_c <= 0:
            raise ValueError("logistic_c must be greater than zero")

        if self.forest_n_estimators < 1:
            raise ValueError("forest_n_estimators must be positive")

        if self.forest_max_depth < 1:
            raise ValueError("forest_max_depth must be positive")

        if not 0 < self.threshold < 1:
            raise ValueError("threshold must be between 0 and 1")

        if not self.runs_dir or not self.registry_dir:
            raise ValueError("Directory settings cannot be empty")

    @classmethod
    def from_sources(
        cls,
        yaml_path: str | Path | None = None,
        environ: dict[str, str] | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> "Config":
        """Load settings using defaults, YAML, environment, then overrides."""

        values = DEFAULTS.copy()
        valid_keys = set(DEFAULTS)

        def validate_keys(data):
            unknown = set(data) - valid_keys
            if unknown:
                raise ValueError(f"Unknown configuration setting(s): {sorted(unknown)}")

        if yaml_path is not None:
            with Path(yaml_path).open(encoding="utf-8") as file:
                loaded = yaml.safe_load(file) or {}

            if not isinstance(loaded, dict):
                raise ValueError("YAML configuration must contain a mapping")

            validate_keys(loaded)
            values.update(loaded)

        env = os.environ if environ is None else environ
        env_values = {}

        for key in valid_keys:
            env_key = f"STATIONWATCH_{key.upper()}"
            if env_key in env:
                env_values[key] = env[env_key]

        for key, value in env_values.items():
            default = DEFAULTS[key]
            if isinstance(default, bool):
                values[key] = value.lower() in {"true", "1", "yes"}
            elif isinstance(default, int):
                values[key] = int(value)
            elif isinstance(default, float):
                values[key] = float(value)
            else:
                values[key] = value

        unknown_env = [
            key
            for key in env
            if key.startswith("STATIONWATCH_")
            and key.removeprefix("STATIONWATCH_").lower() not in valid_keys
        ]
        if unknown_env:
            raise ValueError(f"Unknown environment setting(s): {unknown_env}")

        if overrides:
            validate_keys(overrides)
            values.update(overrides)

        return cls(**values)
