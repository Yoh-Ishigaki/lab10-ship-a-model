# stationwatch: will this station run out of bikes?

Model card: [registry/v0001/MODEL_CARD.md](registry/v0001/MODEL_CARD.md)  
Run: set `MODEL_ROOT=registry` and `MODEL_VERSION=v0001`, then run `python -m stationwatch.serve`.

## What it does

StationWatch estimates the chance that a bike-share station will run out of bikes during the next hour. It uses eight station-hour inputs and displays a warning when the estimated probability reaches the configured 50% threshold. The supplied data are synthetic and this application is a classroom demonstration.

## How to run it

Use Python 3.12. From the repository root:

```bash
conda env create -f environment.yml
conda activate lab10-ship-a-model
python -m pip install -e .
```

Run the validation sweep and the three-seed repeat:

```bash
python -m stationwatch.train
```

This recreates `reports/results.csv`, `reports/best_config.json`, `reports/seed_results.csv`, and appends the run history to `runs/runs.jsonl`. It does not evaluate the held-out test split.

Start the application in Windows PowerShell:

```powershell
$env:MODEL_ROOT = "registry"
$env:MODEL_VERSION = "v0001"
python -m stationwatch.serve
```

Open `http://127.0.0.1:7860`. To run the checks:

```bash
python -m ruff format --check .
python -m ruff check .
python -m pytest
```

The selected model's one-time held-out evaluation is already stored in `reports/final.json`. Do not rerun `python -m stationwatch.evaluate_final` against the same project copy: it deliberately refuses to overwrite that evidence or score the test split a second time.

## Configuration

`Config` is a frozen dataclass and validates values when constructed. Settings are applied in this order, from weakest to strongest: code defaults, YAML file, `STATIONWATCH_*` environment variables, then explicit command-line/programmatic overrides. Unknown YAML keys, unknown `STATIONWATCH_*` variables, and invalid values raise clear errors. Example names and non-secret values are in `.env.example`; copy it to `.env` only if you want a local reference. The application selects its registry using `MODEL_ROOT` and `MODEL_VERSION`.

## Data and split

`bike_data.py` is the supplied, unchanged generator and creates 6,000 invented station-hour rows. `src/stationwatch/data.py` makes a stratified 60/20/20 split using the configured seed. The SHA-256 fingerprint of the training rows is saved with every experiment and registered model. Features are hour, weekday, temperature, rainfall, capacity, bikes available, nearby event, and minutes since restock; the target is `runs_empty`.

## Experiments

The sweep compares a most-common-label baseline with three logistic-regression settings and three random-forest settings. Model choice uses validation F1 rather than accuracy because the positive class is the empty-station event. Logistic regression C=1 and C=10 tie at validation F1=0.68245; C=1 is selected as the simpler setting. The best forest run scored F1=0.67158. The selected settings were repeated with seeds 42, 123 and 2026; mean F1 was 0.6860, with a range of 0.6648–0.7107. See `reports/results.csv`, `reports/seed_results.csv`, and `runs/runs.jsonl`.

## Versions

- `v0001`: logistic regression, `logistic_c=1.0`; selected deployment version.
- `v0002`: logistic regression, `logistic_c=10.0`; tied validation result, retained as a second registered candidate.

Each version contains `model.joblib`, `metadata.json`, and `MODEL_CARD.md`. Metadata records settings, validation metrics, data fingerprint, library requirements and the model-file SHA-256. Loading verifies the hash before deserializing the file. **Joblib files use Python pickle-based serialization and can execute code when loaded. Only load registry artifacts created and reviewed by this project; never load an untrusted model file from another person or source.**

## Running the app

The app reads `MODEL_ROOT` (default `registry`) and `MODEL_VERSION` (default `v0001`). The version actually shipped in this hand-over is `v0001`. It validates all eight inputs and reports a human-readable message for missing or out-of-range values. `reports/app_check.txt` records the observed startup line, sample prediction, out-of-range message, and the `v9999` missing-version message.

## Tests

The test suite covers serving input validation and prediction, configuration precedence and invalid settings, stratified split sizes and overlap, deterministic fingerprints and metrics, baseline comparison, run logging and best-run selection, versioned saves and latest-version loading, hash-tampering rejection, and model-card content. Run it with `python -m pytest`.

## Limitations

All records are invented. The model has not been evaluated with live station data, real rider demand, special events at scale, holidays, transit disruptions, production weather feeds, calibration, fairness, drift, or operator dispatch outcomes. The displayed probability is not a guarantee. False negatives can leave stations empty; false positives can cause unnecessary van trips. Human review is required before operational action.
