# NBA Shot Model

How much of a player's shot results is left after accounting for where each shot was taken and whether it was worth two or three points? And does that location-adjusted shot-making carry over from one season to the next?

A Streamlit app is planned.

## Headline results

- **Shot model, 2025-26 final** (log loss, shots up to 35 ft, lower is better): LightGBM 0.64895, spline logistic 0.65169, distance + three-point flag 0.66054, league average 0.69149.
- **Spread between players:** pooled tau 6.719 points per 100 shots [5.994, 7.368], 2017-18 to 2025-26.
- **Persistence:** pooled raw year-over-year r over eight season pairs 0.544 [0.472, 0.604].
- **Newest pair, 2024-25 to 2025-26:** raw r 0.523 [0.374, 0.645].
- **Sensitivities:** every season-level rank correlation between the primary ratings and a variant was at least 0.9732. Rating levels do depend on the shrinkage target: shrinking toward zero moved them by 1.1937 points per 100 shots on average (2017-18 to 2024-25).

## What is measured

A rating is actual minus expected points per shot, relative to the season's average over all rated shots, shrunk toward the typical qualifying player (empirical Bayes). Ratings cover shots from 10 to 35 ft and players with at least 300 such shots in a season. Tau is the estimated standard deviation of true location-adjusted shot-making among those players. Brackets are 95% bootstrap intervals.

## Figures

![Tau by season with intervals](reports/figures/tau_by_season.png)

Tau is the estimated standard deviation of true shot-making among players with 300+ shots from 10 to 35 ft. Bars are 95% player-bootstrap intervals.

![Shrunken ratings, 2024-25 against 2025-26](reports/figures/ratings_scatter.png)

Shrunken ratings in points per 100 shots, for players with 300+ in-scope shots in both seasons (112 players). Raw r 0.523 [0.374, 0.645], shrunken r 0.534 [0.391, 0.651]. Pooled over eight pairs, raw r 0.544 [0.472, 0.604]. The shrunken correlation is expected to look higher for partly mechanical reasons, so the raw one is the evidence.

![Observed against predicted make rate by decile, one panel per season](reports/figures/calibration_by_season.png)

Primary spline logistic, out-of-fold predictions. Error bars are 95% binomial intervals that treat shots as independent and are probably too narrow, so read them as at least that wide. The 2025-26 decile table is computed from saved predictions and was not printed in the final reports.

![Recorded dunk distance by season](reports/figures/dunk_distance.png)

The 2017 line marks the change in how dunk locations are recorded; the 2020 line marks the change in shots recorded at (0,0). Dunks at 3+ ft were 13.36% in 2025-26 against 15.65% in 2024-25, so the rise is not steady. No cause is claimed.

## Validation protocol

- **Two models.** The *forecasting* model (the four-way comparison above) trains on the 3 seasons before the one it scores. The *ratings* model is a spline logistic fit within each season, predicting each player's shots from a model trained without that player.
- **Validation season.** Choices about the forecasting model used 2024-25; the training-window check also used 2022-23 and 2023-24. Ratings design choices used 2017-18 to 2024-25.
- **Holdout.** 2025-26 was not used for any modeling decision. Its long-shot counts did prompt the 35 ft distance cap, so it was not entirely unseen.
- **Written rules.** Rules and amendments are in [CLAUDE.md](CLAUDE.md), most committed before the results they govern; those written after seeing something say so. One exception to pre-registration: the tie-break behind the 3-season training window was decided after seeing the window results.
- **Append-only amendments.** Earlier text is marked as superseded, never rewritten, so a reader can see what was decided before and after each result.
- **Tags.** `ratings-v1` marks the ratings through 2024-25, and `final-2025-26` marks the one-time holdout outputs in [reports/final_2025-26/](reports/final_2025-26/).

## Limitations

- **Location and shot value only.** There is no defender distance and no information about how the shot was created (off the dribble, assisted, shot clock). The results describe location-adjusted shot-making.
- **10 to 35 ft only.** Shots at the rim are not rated, because location alone cannot tell a dunk from a tip.
- **Recording changes.** Dunks recorded at 0 ft fell from 96.96% (2016-17) to 43.96% (2017-18), and shots recorded at exactly (0,0) rose from 0.03% (2019-20) to 2.67% (2020-21). No cause is claimed.
- **Make rates rose.** From 10 to 15 ft, the make rate was 0.4149 in 2017-18 and 0.4438 in 2024-25. No cause is claimed. Ratings are relative to each season.
- **Shot-type labels excluded.** The primary model leaves out `ACTION_TYPE`, because scorers assign the labels and we cannot verify they are independent of whether the shot went in. A variant that includes coarse label groups is reported as a sensitivity.
- **Team changes.** The movers-versus-stayers test could not distinguish the groups: the difference in raw r was -0.061 [-0.273, 0.106] (2017-18 to 2024-25).
- **Calibration.** Slopes ran slightly below 1: 0.942 to 0.979 for 2017-18 to 2024-25, and 0.979 [0.909, 1.049] for 2025-26. The recalibration gate (0.9 to 1.1) applies to each season's point estimate, not its interval (Amendment 7), so no recalibration was triggered.
- **No home-team term.** One was planned and dropped. Arena differences persisted mainly near the rim, outside the rated range, and a home team's own players take so many of the shots in its arena that the term would have absorbed real shot-making.
- **Arena and team context on threes.** The ratings do not adjust for either. For three-pointers, arena mean residuals spread wider than a shuffled-arena benchmark at both ends in 6 of 8 seasons, 2017-18 to 2024-25. "Wider at both ends" means the observed minimum is below and the observed maximum is above the shuffled-arena averages; ties are not counted. This is a descriptive comparison, not a test, and it does not identify a cause.
- **Who persistence describes.** The headline persistence figures cover only players with 300+ in-scope shots in both seasons. No direction is claimed for how other players would differ.

## Data and attribution

The data come from NBA.com: stats.nba.com shot chart data, retrieved with the [`nba_api`](https://github.com/swar/nba_api) package. This is a non-commercial project, for education and portfolio use. It is not affiliated with or endorsed by the NBA or any team. Raw shot data are not distributed in this repo; the scripts retrieve them from the source.

## Reproduce

Written for macOS.

```bash
brew install libomp            # OpenMP library required by LightGBM
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run in this order:

```bash
python src/pull.py             # downloads from nba_api; resumable
python src/check_data.py
python src/build_dataset.py

python src/baseline.py
python src/ratings_expected.py
python src/ratings.py
python src/ratings_extra.py

python src/check_location_break.py --final
python src/check_zero_location.py --final
python src/baseline.py --final
python src/ratings_expected.py --final
python src/ratings.py --final
python src/ratings_extra.py --final

python src/make_figures.py
```

- **Runtimes.** `ratings_expected.py` took 172.1s. In `baseline.py --final`, the LightGBM fit and prediction took about 1 second. The data pull was not timed, and other runtimes were not recorded.
- **Saved reports.** The commands above print to the terminal and leave the committed reports alone. `src/run_final.sh` was used for the one-time final run and refuses to overwrite its outputs.
- **Data revisions.** `make_figures.py` stops if any number it checks differs from the committed reports, which could happen if the downloaded data has since changed.

Tests: `python -m pytest`.

## Repo layout

| Path | Contents |
|---|---|
| `src/` | Data pull and build, models, ratings, diagnostics, figures |
| Design diagnostics (in `src/`) | `diagnose_drift.py`, `window_robustness.py`, `audit_action_type.py`, `label_diagnostics.py`, `check_location_break.py`, `check_zero_location.py`, `check_arena_effect.py` |
| `tests/` | Tests for evaluation, shrinkage, holdout guards, and figure checks |
| `reports/` | Saved text outputs of each ratings run |
| `reports/final_2025-26/` | Holdout outputs |
| `reports/figures/` | The figures above |
| `data/` | Raw and processed data (not committed) |
| `CLAUDE.md` | Modeling rules and amendments |
