"""Command-line configuration overrides for StationWatch experiments."""

import argparse


def parse_config_args(argv=None):
    """Return a YAML path and non-None overrides parsed from CLI arguments."""
    parser = argparse.ArgumentParser(description="Run the StationWatch sweep")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--model-type",
        choices=("logistic_regression", "random_forest"),
    )
    parser.add_argument("--logistic-c", type=float)
    parser.add_argument("--forest-n-estimators", type=int)
    parser.add_argument("--forest-max-depth", type=int)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--runs-dir")
    parser.add_argument("--registry-dir")
    args = vars(parser.parse_args(argv))
    config_path = args.pop("config")
    overrides = {key: value for key, value in args.items() if value is not None}
    return config_path, overrides
