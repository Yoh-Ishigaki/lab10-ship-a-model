"""Versioned model registry with SHA-256 integrity checks."""

import hashlib
import json
from pathlib import Path

import joblib


def calculate_hash(file_path):
    """Calculate SHA-256 hash of a file."""
    digest = hashlib.sha256()

    with Path(file_path).open("rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            digest.update(chunk)

    return digest.hexdigest()


def save_model(model, metadata, registry_dir="registry"):
    """Save a model as the next available version."""

    root = Path(registry_dir)
    root.mkdir(parents=True, exist_ok=True)

    existing = [
        int(path.name[1:])
        for path in root.glob("v[0-9][0-9][0-9][0-9]")
        if path.is_dir()
    ]

    version_number = max(existing, default=0) + 1
    version = f"v{version_number:04d}"

    version_dir = root / version
    version_dir.mkdir()

    model_path = version_dir / "model.joblib"
    joblib.dump(model, model_path)

    model_hash = calculate_hash(model_path)

    saved_metadata = {
        **metadata,
        "version": version,
        "model_file": "model.joblib",
        "sha256": model_hash,
    }

    with (version_dir / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(saved_metadata, file, indent=2)

    return version_dir


def load_model(version_dir):
    """Verify the model hash before loading."""

    directory = Path(version_dir)

    with (directory / "metadata.json").open(encoding="utf-8") as file:
        metadata = json.load(file)

    model_path = directory / metadata["model_file"]
    actual_hash = calculate_hash(model_path)

    if actual_hash != metadata["sha256"]:
        raise ValueError("Model SHA-256 verification failed")

    return joblib.load(model_path), metadata


def latest_version(registry_dir="registry"):
    """Return the newest registered version name, or raise if none exist."""
    root = Path(registry_dir)
    versions = [
        path.name for path in root.glob("v[0-9][0-9][0-9][0-9]") if path.is_dir()
    ]
    if not versions:
        raise FileNotFoundError(f"No registered model versions in {root}")
    return max(versions, key=lambda name: int(name[1:]))


def load_latest_model(registry_dir="registry"):
    """Load the newest registered model after checking its file hash."""
    version = latest_version(registry_dir)
    return load_model(Path(registry_dir) / version)
