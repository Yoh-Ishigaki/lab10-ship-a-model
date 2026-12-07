"""Focused tests for the StationWatch serving application."""

import pytest
from sklearn.linear_model import LogisticRegression

from bike_data import FEATURES, make_station_hours
from stationwatch.registry import save_model
from stationwatch.serve import (
    available_versions,
    load_served_model,
    predict_station,
    validate_inputs,
)

VALID_INPUTS = (14, 2, 14.0, 0.0, 23, 12, 0, 360)


@pytest.fixture()
def fitted_model():
    data = make_station_hours()
    model = LogisticRegression(max_iter=1000).fit(data[FEATURES], data["runs_empty"])
    return model


def test_valid_inputs_are_returned_in_feature_order():
    features, error = validate_inputs(VALID_INPUTS)
    assert error is None
    assert list(features) == FEATURES


def test_missing_input_has_clear_message():
    values = list(VALID_INPUTS)
    values[0] = None
    _, error = validate_inputs(tuple(values))
    assert error == "Input error: hour is required."


def test_hour_out_of_range_has_clear_message():
    values = list(VALID_INPUTS)
    values[0] = 23
    _, error = validate_inputs(tuple(values))
    assert "hour must be between 5 and 22" in error


def test_capacity_must_be_an_allowed_station_size():
    values = list(VALID_INPUTS)
    values[4] = 20
    _, error = validate_inputs(tuple(values))
    assert "capacity must be one of" in error


def test_bikes_cannot_exceed_capacity():
    values = list(VALID_INPUTS)
    values[5] = 24
    _, error = validate_inputs(tuple(values))
    assert "bikes_now cannot exceed station capacity" in error


def test_event_flag_must_be_binary():
    values = list(VALID_INPUTS)
    values[6] = 2
    _, error = validate_inputs(tuple(values))
    assert "event_nearby must be between 0 and 1" in error


def test_prediction_returns_probability(fitted_model):
    result = predict_station(*VALID_INPUTS, model=fitted_model)
    assert "Estimated chance of running empty" in result
    assert "%" in result


def test_prediction_rejects_invalid_input_without_model(fitted_model):
    values = list(VALID_INPUTS)
    values[0] = 99
    result = predict_station(*values, model=fitted_model)
    assert result.startswith("Input error:")


def test_missing_registry_version_lists_available_versions(tmp_path):
    (tmp_path / "v0001").mkdir()
    with pytest.raises(ValueError, match="v9999.*Available versions: v0001"):
        load_served_model(tmp_path, "v9999")


def test_registry_load_checks_hash_and_version_metadata(tmp_path, fitted_model):
    metadata = {
        "model_type": "logistic_regression",
        "settings": {"logistic_c": 1.0},
        "seed": 42,
        "data_fingerprint": "test-fingerprint",
        "validation_metrics": {"f1": 0.5},
        "threshold": 0.5,
    }
    version_dir = save_model(fitted_model, metadata, tmp_path)
    model, saved_metadata, threshold = load_served_model(tmp_path, version_dir.name)
    assert model is not None
    assert saved_metadata["version"] == "v0001"
    assert threshold == 0.5


def test_available_versions_are_sorted(tmp_path):
    (tmp_path / "v0002").mkdir()
    (tmp_path / "v0001").mkdir()
    assert available_versions(tmp_path) == ["v0001", "v0002"]
