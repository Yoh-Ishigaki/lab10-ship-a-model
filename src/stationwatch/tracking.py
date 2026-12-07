"""Experiment tracking for StationWatch."""

import json
from pathlib import Path


def log_run(run, runs_dir="runs"):
    """Append one experiment record to the JSONL run log."""
    directory = Path(runs_dir)
    directory.mkdir(parents=True, exist_ok=True)

    log_file = directory / "runs.jsonl"

    with log_file.open("a", encoding="utf-8") as file:
        file.write(json.dumps(run, sort_keys=True) + "\n")


def load_runs(runs_dir="runs"):
    """Load all recorded experiment runs."""
    log_file = Path(runs_dir) / "runs.jsonl"

    if not log_file.exists():
        return []

    with log_file.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def best_run(runs_dir="runs"):
    """Return the run with the highest validation F1-score."""
    runs = load_runs(runs_dir)

    candidates = [run for run in runs if run.get("run_type") == "model"]

    if not candidates:
        raise ValueError("No model experiments have been recorded")

    return max(
        candidates,
        key=lambda run: run["validation_metrics"]["f1"],
    )
