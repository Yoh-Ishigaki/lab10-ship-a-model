"""Tests for configuration, data, experiments, registry, and model cards."""

import json

import pytest
from sklearn.dummy import DummyClassifier

from bike_data import FEATURES, TARGET, make_station_hours
from stationwatch.card import generate_model_card
from stationwatch.cli import parse_config_args
from stationwatch.config import Config
from stationwatch.data import data_fingerprint, prepare_data, split_data
from stationwatch.registry import (
    latest_version,
    load_latest_model,
    load_model,
    save_model,
)
from stationwatch.tracking import best_run, load_runs, log_run
from stationwatch.train import build_model, evaluate_model


@pytest.mark.parametrize(
    ("environment", "overrides", "expected"),
    [
        ({}, {}, 0.1),
        ({"STATIONWATCH_LOGISTIC_C": "0.5"}, {}, 0.5),
        ({"STATIONWATCH_LOGISTIC_C": "0.5"}, {"logistic_c": 0.25}, 0.25),
    ],
)
def test_configuration_precedence(tmp_path, environment, overrides, expected):
    config_file = tmp_path / "settings.yaml"
    config_file.write_text("logistic_c: 0.1\n", encoding="utf-8")
    config = Config.from_sources(config_file, environment, overrides)
    assert config.logistic_c == expected


def test_invalid_and_misspelled_configuration_is_rejected(tmp_path):
    bad_file = tmp_path / "bad.yaml"
    bad_file.write_text("logisitic_c: 1.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown configuration"):
        Config.from_sources(bad_file, environ={})
    with pytest.raises(ValueError, match="threshold"):
        Config(threshold=1.0)


def test_split_sizes_and_partitions_do_not_overlap():
    frame = make_station_hours()
    train, validation, test = split_data(frame, seed=42)
    assert (len(train), len(validation), len(test)) == (3600, 1200, 1200)

    def row_keys(part):
        return set(map(tuple, part[FEATURES + [TARGET]].to_numpy()))

    train_rows, val_rows, test_rows = map(row_keys, (train, validation, test))
    assert train_rows.isdisjoint(val_rows)
    assert train_rows.isdisjoint(test_rows)
    assert val_rows.isdisjoint(test_rows)


def test_fingerprint_and_metrics_are_reproducible_by_seed():
    first = prepare_data(seed=42)
    repeat = prepare_data(seed=42)
    other = prepare_data(seed=123)
    assert first["fingerprint"] == repeat["fingerprint"]
    assert first["fingerprint"] != other["fingerprint"]

    train = first["train"]
    validation = first["validation"]
    model = build_model("logistic_regression", {"logistic_c": 1.0}, 42)
    model.fit(train[FEATURES], train[TARGET])
    metrics_a = evaluate_model(model, validation[FEATURES], validation[TARGET])
    repeated = build_model("logistic_regression", {"logistic_c": 1.0}, 42)
    repeated.fit(train[FEATURES], train[TARGET])
    metrics_b = evaluate_model(repeated, validation[FEATURES], validation[TARGET])
    assert metrics_a == metrics_b


def test_logistic_model_beats_most_common_baseline_on_f1():
    data = prepare_data(seed=42)
    train, validation = data["train"], data["validation"]
    baseline = DummyClassifier(strategy="most_frequent").fit(
        train[FEATURES], train[TARGET]
    )
    model = build_model("logistic_regression", {"logistic_c": 1.0}, 42)
    model.fit(train[FEATURES], train[TARGET])
    baseline_f1 = evaluate_model(baseline, validation[FEATURES], validation[TARGET])[
        "f1"
    ]
    model_f1 = evaluate_model(model, validation[FEATURES], validation[TARGET])["f1"]
    assert model_f1 > baseline_f1


def test_run_log_records_runs_and_finds_best(tmp_path):
    log_run(
        {"run_type": "baseline", "validation_metrics": {"f1": 0.0}},
        tmp_path,
    )
    first = {
        "run_type": "model",
        "model_type": "logistic_regression",
        "validation_metrics": {"f1": 0.68},
    }
    second = {
        "run_type": "model",
        "model_type": "random_forest",
        "validation_metrics": {"f1": 0.65},
    }
    log_run(first, tmp_path)
    log_run(second, tmp_path)
    assert len(load_runs(tmp_path)) == 3
    assert best_run(tmp_path)["model_type"] == "logistic_regression"


def test_registry_creates_two_versions_and_loads_latest(tmp_path):
    frame = make_station_hours()
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(max_iter=1000).fit(frame[FEATURES], frame[TARGET])
    metadata = {
        "model_type": "logistic_regression",
        "settings": {"logistic_c": 1.0},
        "seed": 42,
        "data_fingerprint": data_fingerprint(frame),
        "validation_metrics": {"f1": 0.5},
        "threshold": 0.5,
    }
    version_one = save_model(model, metadata, tmp_path)
    version_two = save_model(model, metadata, tmp_path)
    assert version_one.name == "v0001"
    assert version_two.name == "v0002"
    assert latest_version(tmp_path) == "v0002"
    _, by_name = load_model(version_one)
    _, latest = load_latest_model(tmp_path)
    assert by_name["version"] == "v0001"
    assert latest["version"] == "v0002"
    assert json.loads((version_one / "metadata.json").read_text())


def test_registry_refuses_a_damaged_model_file(tmp_path):
    from sklearn.linear_model import LogisticRegression

    frame = make_station_hours()
    model = LogisticRegression(max_iter=1000).fit(frame[FEATURES], frame[TARGET])
    version = save_model(
        model,
        {
            "model_type": "logistic_regression",
            "settings": {"logistic_c": 1.0},
            "seed": 42,
            "data_fingerprint": "test",
            "validation_metrics": {"f1": 0.5},
            "threshold": 0.5,
        },
        tmp_path,
    )
    with (version / "model.joblib").open("ab") as file:
        file.write(b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        load_model(version)


def test_model_card_contains_required_headings_and_baseline(tmp_path):
    destination = tmp_path / "MODEL_CARD.md"
    generate_model_card(
        {
            "version": "v0001",
            "model_type": "logistic_regression",
            "seed": 42,
            "settings": {"logistic_c": 1.0},
            "validation_metrics": {"f1": 0.68},
            "baseline_metrics": {"f1": 0.0},
            "data_fingerprint": "abc123",
            "sha256": "def456",
        },
        destination,
    )
    content = destination.read_text(encoding="utf-8")
    for heading in ("Intended use", "Model", "Data", "Results", "Limits"):
        assert f"## {heading}" in content
    assert "Most-common-label baseline" in content


def test_command_line_values_override_configuration_sources():
    config_path, overrides = parse_config_args(
        ["--config", "configs/forest.yaml", "--seed", "7", "--threshold", "0.6"]
    )
    assert config_path == "configs/forest.yaml"
    assert overrides == {"seed": 7, "threshold": 0.6}
