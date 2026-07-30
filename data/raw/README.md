Place the original `cardio_base.csv` (semicolon-separated, ~70k rows) here.

It was not included in this handoff — `src/final_pipeline.py` expects it at
`data/raw/cardio_base.csv` to reproduce `data/processed/cardio_clean_final.csv`
and the model artifacts in `models/`. Those already-generated outputs are
committed to this repo, so re-running the pipeline is only needed to verify
reproducibility, not to use the results.
