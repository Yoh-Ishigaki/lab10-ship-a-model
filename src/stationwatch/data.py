"""Dataset preparation and reproducible data splitting."""

import hashlib

import pandas as pd
from sklearn.model_selection import train_test_split

from bike_data import FEATURES, TARGET, make_station_hours


def load_data():
    """Generate the original station-hour dataset."""
    return make_station_hours()


def split_data(df, seed=42):
    """Create stratified 60/20/20 training, validation and test splits."""

    train_df, remaining_df = train_test_split(
        df,
        test_size=0.4,
        random_state=seed,
        stratify=df[TARGET],
    )

    val_df, test_df = train_test_split(
        remaining_df,
        test_size=0.5,
        random_state=seed,
        stratify=remaining_df[TARGET],
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def data_fingerprint(train_df):
    """Return a SHA-256 fingerprint of the training rows."""

    ordered = train_df.sort_values(by=FEATURES + [TARGET]).reset_index(drop=True)

    hashed_rows = pd.util.hash_pandas_object(
        ordered,
        index=False,
    ).values

    return hashlib.sha256(hashed_rows.tobytes()).hexdigest()


def prepare_data(seed=42):
    """Load, split and fingerprint the dataset."""

    df = load_data()

    train_df, val_df, test_df = split_data(df, seed)

    fingerprint = data_fingerprint(train_df)

    return {
        "train": train_df,
        "validation": val_df,
        "test": test_df,
        "fingerprint": fingerprint,
    }
