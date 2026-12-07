# NBA Shot Model

An expected-points model for NBA shots, built from shot location and shot type using `nba_api`. On top of the model, the project computes shrinkage-adjusted shot-making ratings per player (actual points minus expected points, with empirical Bayes shrinkage) and tests them for year-over-year stability. Later stages add player clustering, similarity search, and a Streamlit app. Known limitation: public shot data has no defender distance, so the model captures shot selection and location, not contest quality.

## Status

In progress: building the data pipeline.

## Setup

```bash
brew install libomp   # macOS only: OpenMP library required by LightGBM
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/pull.py
```

`pull.py` is resumable: files already saved under `data/raw/shots/` are skipped, so you can rerun it after an interruption.
