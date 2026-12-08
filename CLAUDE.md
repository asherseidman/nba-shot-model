# NBA Shot Model

Solo, resume-quality NBA analytics project in Python by a CS and economics student at the University of Michigan who is still learning.

## CURRENT RATINGS SPEC
This section is a summary; the amendments are append-only and win if they differ.
- Scope: 2017-18 through 2024-25, 10 <= SHOT_DISTANCE <= 35. Features: distance, abs(LOC_X), LOC_Y, is_three, shot angle. No ACTION_TYPE or player, team, or arena terms.
- Expected values: spline logistic, fit within each season, 10 player-grouped folds, fixed seed; no recalibration was applied (Amendments 1 and 4(c)).
- Rating: mean of points minus value * p per shot, centered on the season's all-shot mean.
- Shrinkage: normal-normal empirical Bayes toward mu_hat (random-effects weights), tau^2 by DerSimonian-Laird per season; mu_hat and tau^2 from players with >= 300 in-scope shots. If tau^2 is 0, no rankings or posterior sds (Amendments 2 and 3).
- Display: only players with >= 300 in-scope shots; posterior mean (ranked), posterior sd, and posterior mean minus mu_hat (Amendment 6).
- Stability evidence: raw year-over-year r and cov of consecutive ratings vs tau^2, with player-clustered bootstrap intervals (Amendment 4(b)).
- Reliability: split-half vs a simulated null (Amendments 4(a) and 5(a)).
- Sensitivities: p_recal, L(4, 500), game folds, other mu_hat weights, shrinkage toward 0, pooled tau, 8 and 12 ft cutoffs, coarse ACTION_TYPE groups; also movers vs stayers (descriptive).
- Names: printed last and once, 2024-25 only (Amendments 4(d) and 6).
- 2025-26 only through --final, after all rules are fixed; run the location diagnostics on it first.
- Recalibration gate: a season's point-estimate calibration slope outside [0.9, 1.1] (Amendments 1 and 7).

## Project
An expected-points model for NBA shots, built from shot location and shot type using nba_api. Then shrinkage-adjusted shot-making ratings per player (actual points minus expected points, with empirical Bayes shrinkage), tested for year-over-year stability. Then player clustering and similarity search, and eventually a Streamlit app.

## Modeling rules
- Baseline logistic regression, then LightGBM.
- Group folds by GAME_ID in any cross-validation. Decisions across seasons (features, training window, distance cap, model choice) use 2024-25 as a validation season, with training through 2023-24. [SUPERSEDED by Amendment 1 for the ratings expected-value model only; ratings folds are by PLAYER_ID per the Ratings design] No model has been scored on or chosen using 2025-26. The distance cap was prompted by observing a drop in long-shot counts in 2025-26 (shot counts only, no model performance). Report 2025-26 once, at the end, with --final.
- Decision rule, fixed before results: select the model with the best capped 2024-25 validation log loss; compare that model trained with vs. without the cap (max_shot_distance=35), both scored on the same <=35 ft shots; drop the cap only if the capped version is worse by more than 0.0005.
- Keep all 9 training seasons for the forecasting model unless a shorter window improves the selected model's 2024-25 log loss by more than 0.0005. Calibration bias is reported alongside but does not override this rule.
- Window decision (made after seeing the 2024-25 window table, so the tie-break was not pre-registered): 3 training seasons, the lowest 2024-25 log loss (0.65091 vs 0.65290 for 9). Windows of 2, 3, and 5 seasons are within 0.00031 of each other. Robustness rule, fixed before running: for validation seasons 2022-23, 2023-24, and 2024-25, train LightGBM on the previous 1, 2, 3, and 5 seasons and on all available seasons; adopt the window with the lowest mean log loss, but keep 3 unless another window beats it by more than 0.0005.
- Window rule applied as pre-registered: the lowest 3-validation-season mean was window 2 (0.65082), 0.00008 below window 3 (0.65090), under the 0.0005 margin, so window 3 is kept. Windows 1-3 are effectively tied (within 0.0002). Using all seasons is the worst in every validation season (about 0.0024 worse than 3). The 2022-23 window of 3 includes the COVID-affected 2019-20 and 2020-21 seasons.
- Never use player ID as a feature.
- Evaluate with log loss, Brier score, and calibration plots, and compare against a league-average baseline.
- Only rank players with at least 300 FGA. [SUPERSEDED by the Ratings design: 300 in-scope shots in a season]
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

## Recording breaks
- Recording breaks, descriptive only, no cause claimed: (1) between 2016-17 and 2017-18, dunks recorded at 0 ft fall from 97% to 44%; (2) between 2019-20 and 2020-21, shots at exactly (0,0) rise from 0.03% to 2.67%. Distance bands are not comparable across these breaks, so cross-season changes in band make rates are not read as changes in finishing. The window comparison is confounded with the breaks; do not describe it as drift. Ratings are fit within each season and use 2017-18 onward. At --final, run the location-break diagnostics on 2025-26 and report them; no rule changes based on them.

- Descriptive only, no cause claimed: From 2020-21, about 2.7% of shots sit at (0,0), spread across all home teams and 93-98% of games. About 82% carry tip or putback labels, with a make rate near 63%. The count of tip/putback shots at 0 ft is similar before and after (about 4,610 in 2019-20 vs 4,640 in 2020-21 including (0,0)). Mean dunk SHOT_DISTANCE varies by home arena (0.45-2.88 ft in 2024-25).

## Rating scope (fixed before any ratings exist)
- Rating scope: primary ratings use shots with SHOT_DISTANCE >= 10 ft and <= 35 ft, 2017-18 onward, location and shot value only. Sensitivity: cutoffs at 8 and 12 ft; a home-team term. [home-team term SUPERSEDED by the Ratings design: dropped] Shots under 10 ft are analyzed separately and descriptively, with coarse label groups, and are not ranked. Reason: location alone cannot distinguish dunks from tips at the rim, and the (0,0) recording change alters that across 2019-20 to 2020-21.

## Ratings design
Ratings design, fixed before any ratings exist (amends the earlier rating-scope entry):
- Scope: 2017-18 through 2024-25, 10 <= SHOT_DISTANCE <= 35. Features: SHOT_DISTANCE, abs(LOC_X), LOC_Y, is_three, shot angle. No ACTION_TYPE and no player, team, or arena terms. Shots under 10 ft are not ranked.
- Expected values: fit within each season. Out-of-fold predictions use folds grouped by PLAYER_ID (10 folds, fixed seed). Primary model: capped LightGBM with the make_models settings. [SUPERSEDED by Amendment 1] Sensitivities: the spline logistic model, and folds grouped by GAME_ID. [spline logistic SUPERSEDED by Amendment 3 as the sensitivity model; game folds stand]
- Residual per shot: points minus value * p_oof (value 3 for threes, else 2). Rating: mean residual per shot, centered on the season's league mean.
- Shrinkage: normal-normal empirical Bayes toward zero, [target SUPERSEDED by Amendment 2] with sampling variance value^2 * p * (1 - p) per shot, tau^2 by DerSimonian-Laird. Report posterior mean and sd.
- Minimum: a rating is displayed only for players with >= 300 in-scope shots in that season.
- Validation, fixed before results: (a) split-half reliability by odd/even games; (b) year-over-year correlation of raw and shrunken ratings for consecutive seasons, players with >= 300 in-scope shots in both (sensitivity 150), with 2019-20 to 2020-21 reported separately; (c) compare within-season tau^2 with the covariance of consecutive-season ratings; (d) mean residual by season and band. If ratings do not persist, report that plainly.
- Arena: the home-team term is dropped. Arena mean residuals correlate 0.81 across consecutive seasons at 0-3 ft but 0.19-0.33 at 10 ft and beyond, and a home team's own players supply about half its arena's shots, so a term would absorb real shot-making. Replaced by a permutation benchmark (shuffle home-team labels across games within a season).
- 2025-26 enters only through --final, after all rules are fixed. The two location diagnostics need --final options and must be run on 2025-26 first.

Amendment 1, made after the first run and before any rating was computed. Default-setting LightGBM fit within season was overdispersed: the observed spread of make rates across predicted-probability deciles was roughly half to two-thirds of the predicted spread, with lowest and highest decile residuals of +7 to +11 and -5 to -10 points per 100 shots in every season. A shot-mix-dependent bias would persist across seasons and inflate year-over-year stability, so it must be fixed first. Supersedes the 'primary model' line. Candidates, all fit within season with player-grouped 10-fold OOF and a fixed seed: S = spline logistic (make_models settings); L(k, m) = LightGBM with num_leaves k in {4, 8, 16}, min_child_samples m in {500, 2000}, learning_rate 0.05, n_estimators 150, reg_lambda 10. Selection: the simplest candidate whose mean OOF log loss over 2017-18 to 2024-25 is within 0.0005 of the best (simplicity order: S, then fewer leaves, then larger m). Calibration gate on the selected model: per season, the slope of the make flag on logit(p_oof), with a game-clustered bootstrap interval. If any season's slope is outside [0.9, 1.1], apply within-season recalibration (intercept and slope on the logit scale, fit on that season's OOF predictions) and use the recalibrated p everywhere. Parameter values are judgment calls. No player names, ratings, or player-level rankings are printed in these runs. Also fixed now: the year-over-year result is reported pooled over seasons with a player-clustered bootstrap interval, since about 150 players qualify per season.

Amendment 2, made before any rating exists. (a) Shrinkage target: the precision-weighted mean mu_hat of the qualifying players' mean residuals, not 0; report mu_hat per season; shrinking toward 0 is a sensitivity. Reason: qualifiers are selected on volume, which correlates with skill. (b) tau^2: DerSimonian-Laird, estimated per season (primary), with a version pooled across seasons assuming constant tau as a sensitivity. Report tau with a player-level bootstrap 95% interval. If a season's estimate is 0, report that season as 'no detectable spread in shot-making beyond sampling noise' and display no rankings or posterior sds for it. (c) Cross-check: compare the mean implied reliability tau^2/(tau^2 + sampling_var) with the split-half Spearman-Brown reliability; a mean gap above 0.1 is reported as a possible misspecification of the sampling variance. The 0.1 value is a judgment call. [all of 2(c) SUPERSEDED by Amendment 4]

Amendment 3, made before any rating exists. (a) mu_hat uses random-effects weights 1 / (tau^2 + sampling_var). Report mu_hat under random-effects weights (primary), weights 1 / sampling_var, and unweighted, plus shrinkage toward 0, with the Spearman correlation of the resulting rankings across the four variants. Neither weighting is unbiased if skill and volume are correlated among qualifiers; this is not tested. (b) The sensitivity expected-value model is the LightGBM candidate with the lowest mean OOF log loss over 2017-18 to 2024-25, ties to the simpler; it is fixed by rule, not chosen after seeing ratings.

Amendment 4, made before any rating or player-level quantity exists.
(a) Reliability cross-check: the 0.1 gap threshold in Amendment 2(c) is replaced. Simulate players with the real in-scope shot counts, tau and sampling variances from the fitted model, 1,000 replications, and compute the gap between mean implied reliability and split-half Spearman-Brown reliability when the model is exactly right. Flag the real gap only if it lies above the 95th percentile of the simulated gap. Implied reliability for the comparison is computed from half-sample sampling variances.
(b) Estimands, all reported as pooled over seasons with player-clustered bootstrap 95% intervals (2,000 resamples): the year-over-year correlation of shrunken ratings and of raw ratings for consecutive seasons, players with >= 300 in-scope shots in both (sensitivity 150); the pair 2019-20 to 2020-21 reported separately, and pairs within the same recording regime separately from the pair that crosses a break. Also report tau per season with intervals. A shrunken-rating correlation is expected to look higher than the raw one for reasons that are partly mechanical, so the raw correlation and the tau comparison (within-season tau^2 versus the covariance of consecutive-season ratings) are the stability evidence.
(c) The expected-value model for the headline numbers is the primary spline logistic; p_recal replaces p only if any season's calibration slope interval fell outside [0.9, 1.1], which they did not. p_recal and L(4, 500) are sensitivities, reported as Spearman and mean absolute difference of the ratings.
(d) Player names are printed last. Order: all stability results and diagnostics first; then the top and bottom 15 players by shrunken rating, with shot counts and posterior sds, from one pre-chosen season (2024-25), printed once. After that, no method change is made on the basis of who appears on the list; any later change is logged in CLAUDE.md as made after seeing names.

Note added with Amendment 4, before any rating was computed (changes no rule):
- ratings_expected.py had already computed per-player mean residuals in memory for its fold comparisons; only aggregates were printed and nothing player-level was saved.
- On (c): every season's slope point estimate was inside [0.9, 1.1] (the Amendment 1 gate) and no interval lay entirely outside it, but intervals extend below 0.9 in 7 of 8 seasons.
- Implementation readings: odd/even halves are by GAME_ID parity. The gap in (a) is mean tau^2/(tau^2 + half-sample variance) minus the Spearman-Brown value, and each simulated replication re-estimates tau^2. tau^2 and mu_hat come from players with >= 300 in-scope shots and are applied to all players (including the 150 sensitivity).

Amendment 5, written after ratings run 1 aggregates were seen and before any player name was printed. It adds descriptive analyses and changes no estimand, rule, or earlier decision.
(a) Reliability, same units: beside the Amendment 4(a) flag, report raw half-sample r next to implied half-sample reliability, implied full-sample reliability next to the Spearman-Brown value, and the two-sided percentile of the observed gap in the simulated null. Amendment 4(a) compares a half-length implied reliability with a full-length corrected one; the null absorbs this, so the flag stands, but the raw gap has no direct interpretation.
(b) Movers vs stayers: for each consecutive-season pair among players with >= 300 in-scope shots in both seasons, a stayer has >= 80% of in-scope shots with one TEAM_ID in both seasons and the same team; a mover has >= 80% with one TEAM_ID in each season and different teams; everyone else is excluded, with counts printed. Report pairs, raw and shrunken r, and cov/tau^2 for each group, and the movers-minus-stayers difference with player-clustered bootstrap 95% intervals (2,000 resamples). If the interval is wide, report that the data cannot distinguish.
(c) Remaining pre-registered sensitivities: cutoffs of 8 ft and 12 ft (expected values refit within season, same method), and the coarse ACTION_TYPE variant (spline logistic plus dummies for the fixed keyword groups and is_bank, same folds). For players with >= 300 in-scope shots under both the primary and the variant scope, report the Spearman and mean absolute difference per 100 shots of shrunken ratings, tau per season and pooled, and pooled year-over-year r. Differences under the ACTION_TYPE variant are expected, since it changes what 'expected' means, and are not a robustness failure.
(d) The rule that names are printed last is unchanged.

Amendment 6, written after run 2 aggregates were seen and before any name was printed. Display convention only; no estimand changes. Shrunken ratings are points per 100 in-scope shots relative to the season's all-shot mean, so a typical qualifier sits near mu_hat (about +2 to +3.5), not 0. Show two columns: posterior mean, and posterior mean minus mu_hat ('vs typical qualifier'); rank by the posterior mean. The names step prints once, for 2024-25 only: the top and bottom 15 by shrunken rating (name, in-scope shots, raw mean, posterior mean, posterior sd, vs typical qualifier), then the 10 players whose 2024-25 shrunken rating moves most under the ACTION_TYPE variant (rating and rank change). Names come from PLAYER_NAME in data/processed/shots.parquet joined on PLAYER_ID. No other season's names are printed. Any method change prompted by who appears is logged in CLAUDE.md as made after seeing names.

Amendment 7, written after run 2 aggregates were seen. It clarifies wording; no result changes. Amendment 1 governs the recalibration gate: recalibrate when a season's point-estimate calibration slope is outside [0.9, 1.1], which is what the code does. Amendment 4(c)'s phrase 'slope interval fell outside' is read as the same rule. Point estimates ran 0.942 to 0.979, so no recalibration was applied. Under the reading 'any part of the interval outside', several seasons would have triggered it; p_recal (Spearman 0.9998 with the primary, mean absolute difference 0.04 per 100 shots) shows the choice is immaterial. This was noticed after seeing results.

Amendment 8, the 2025-26 final run, pre-registered after the names step and tag ratings-v1. It changes no earlier rule. (a) Runs, each once: baseline.py --final (3-season window: train 2022-23 to 2024-25, score 2025-26, all four models, both cap settings, like-for-like table); the location-break and zero-location diagnostics extended to 2025-26; ratings for 2025-26 with the identical code path (expected values fit within season, player-grouped 10-fold, primary spline, calibration gate as written in Amendment 7), including tau, mu_hat, split-half reliability with the simulated null, and the sensitivities p_recal and ACTION_TYPE; year-over-year stability for the pair 2024-25 to 2025-26 and pooled over all eight pairs. (b) Everything is reported whatever it shows. No model, cutoff, window, or rule changes in response. If a calibration slope is outside [0.9, 1.1], the gate is applied as written and both versions reported. (c) No names are printed for 2025-26 in this step. (d) A rerun is allowed only to fix a bug; both outputs are kept, and the bug and the fix are logged in CLAUDE.md.

Amendment 9, written before any 2025-26 data was used. It only adds to Amendment 8. For 2025-26, also report: (a) mean residual by distance band (10-15 ft, 16+ ft twos, threes) from the primary expected-value model, as in earlier runs; (b) mu_hat under random-effects weights (primary), fixed weights, and unweighted, plus shrinkage toward 0, with the Spearman of the resulting rankings; (c) the 2024-25 to 2025-26 year-over-year correlation under the ACTION_TYPE variant, only if its 2024-25 ratings are saved on disk; otherwise state that it was not computed.

## ACTION_TYPE rules
- Design decision, made before any label diagnostics were run: the primary rating model excludes ACTION_TYPE, because its labels are assigned by scorers and we cannot verify they are independent of the shot's outcome. A variant including the coarse groups is a sensitivity analysis only. The earlier 2-point veto rule was withdrawn before any results existed, because it cannot distinguish outcome-dependent labeling from labels that honestly describe easier or harder shots.
- label_diagnostics.py and the ACTION_TYPE forecasting ablation are descriptive; no decision depends on their results. For the sensitivity analysis, report the rank correlation of ratings with and without ACTION_TYPE and the players whose ratings move most.
- Keyword grouping (fixed; the mapping is not to be changed after seeing validation scores). Case-insensitive, first match wins: Dunk -> dunk; Hook -> hook; Layup or Finger Roll -> layup; Step Back -> step_back; Pull -> pull_up; Floating -> floater; Fadeaway or Turnaround -> fadeaway; otherwise jump_shot. Separate is_bank flag for labels containing Bank.

## Code notes
- Pandas groupby on category columns needs observed=True.
