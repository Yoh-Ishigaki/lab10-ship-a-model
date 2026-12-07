# StationWatch — Lab 10 hand-over report

StationWatch estimates whether an invented Lakeshore Bike Share station-hour record will run out of bikes in the following hour. I selected and registered logistic regression version **v0001** (`logistic_c=1.0`). From the repository root, install the project with `pip install -e .`, set `MODEL_ROOT=registry` and `MODEL_VERSION=v0001`, then start it with `python -m stationwatch.serve`.

I chose validation F1 because the positive class is the operational event of interest and a most-common-label model can obtain reasonable accuracy while detecting no empty stations. The baseline reached 0.7483 accuracy but 0.0000 precision, recall and F1. Of six model runs, logistic regression with C=1 and C=10 tied at validation F1=0.68245. I shipped C=1 as the simpler regularization choice. The strongest forest run reached F1=0.67158, so the evidence does not show a meaningful forest advantage.

Across seeds 42, 123 and 2026, the selected settings produced mean validation F1 **0.6860**, ranging from **0.6648 to 0.7107**. The selected version was evaluated once on the held-out 1,200-row test split: accuracy 0.8242, precision 0.6129, recall 0.8179 and F1 0.7007. Accuracy alone hides the operational cost: the model missed **55** empty-station events and raised **156** false alarms at the 0.5 threshold.

The six-run table is in `reports/results.csv`; run records, settings, seed, code version and training-data fingerprint are in `runs/runs.jsonl`. Three-seed results are in `reports/seed_results.csv`. Each registry version stores its model, metadata, SHA-256 hash and model card. `reports/final.json` records the one-time test evaluation. Run `python -m stationwatch.train` to recreate the validation sweep and seed-repeat reports; do not rerun the final test evaluation.

This is a demonstration trained on synthetic data, not live bike-share operations. It has not been tested against real stations, holidays, service disruptions, rider behaviour, production weather feeds, calibration, drift or operator workflows. A missed alert can leave a station empty, while a false alert can waste a van trip. Operators must verify conditions before dispatch.
