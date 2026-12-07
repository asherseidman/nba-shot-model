# NBA Shot Model

Solo, resume-quality NBA analytics project in Python by a CS and economics student at the University of Michigan who is still learning.

## Project
An expected-points model for NBA shots, built from shot location and shot type using nba_api. Then shrinkage-adjusted shot-making ratings per player (actual points minus expected points, with empirical Bayes shrinkage), tested for year-over-year stability. Then player clustering and similarity search, and eventually a Streamlit app.

## Modeling rules
- Baseline logistic regression, then LightGBM.
- Validate with GroupKFold by GAME_ID plus a time-based holdout (train on earlier seasons, test on the latest).
- Never use player ID as a feature.
- Evaluate with log loss, Brier score, and calibration plots, and compare against a league-average baseline.
- Only rank players with at least 300 FGA.
- Known limitation: public shot data has no defender distance, so the model captures shot selection and location, not contest quality.

## Workflow preferences
- Explain what you do and why; the user is learning.
- Show each command before running it.
- Don't write large chunks of code without walking through them.
- Run src/pull.py only when I ask.

## Layout
- `src/` code, `data/raw` and `data/processed` (gitignored), `notebooks/`, `reports/`
- Virtual environment: `.venv/`

## Data rules
- 2025-26 is the holdout season. 2026-27 is live and partial: never use it for training or validation metrics.
- Shots in the Backcourt zone or missing location are excluded (see src/build_dataset.py). Do not state a cause for the 2025-26 heave decline until it is sourced.

## Open questions
- ACTION_TYPE labels drift across seasons (plain "Jump Shot" falls from about 47% of shots in 2015-16 to 29% in 2025-26). Test its effect with an ablation at the modeling stage.
