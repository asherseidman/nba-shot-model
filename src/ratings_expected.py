"""Out-of-fold make probabilities for in-scope shots. No ratings or shrinkage.

Design: see "Ratings design" and "Amendment 1" in CLAUDE.md. Reads 2017-18 through 2024-25.
--final (Amendment 8) reads 2025-26 alone, uses the spline without reselecting,
and writes to a separate file.
Output: data/processed/shot_expectations.parquet
"""

import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

from baseline import make_models
from diagnose_drift import distance_band
from evaluate import HOLDOUT_SEASON
from features import PROJECT_ROOT, build_features, load_modeling_table
from final_run import is_final, refuse_existing

SEASONS = [f"{y}-{str(y + 1)[-2:]}" for y in range(2017, 2025)]  # to 2024-25
MIN_FEET, MAX_FEET = 10, 35
SPLINE = "2. logistic: all + distance spline"
N_FOLDS = 10
SEED = 42
SECOND_SEED = 43  # to see how much the fold assignment alone moves results
MARGIN = 0.0005  # log loss allowance when preferring a simpler model
SLOPE_RANGE = (0.9, 1.1)
N_BOOTSTRAP = 1000
MIN_SHOTS = 300
BANDS = ["10-15 ft", "16+ ft two", "three"]
N_PERMUTATIONS = 1000
VARIANTS = ["player", "game"]  # which column the folds are grouped by
OUT_PATH = PROJECT_ROOT / "data" / "processed" / "shot_expectations.parquet"
FINAL_PATH = OUT_PATH.with_name(f"shot_expectations_{HOLDOUT_SEASON}.parquet")
SAVE_COLUMNS = ["season", "GAME_ID", "GAME_EVENT_ID", "PLAYER_ID", "SHOT_MADE_FLAG",
                "value", "p_oof_player", "p_oof_game", "model"]


def load_in_scope(seasons=SEASONS) -> pd.DataFrame:
    shots = load_modeling_table(MAX_FEET, seasons=seasons)
    shots["season"] = shots["season"].astype(str)
    assert set(shots["season"]) == set(seasons), "unexpected seasons loaded"
    shots = shots[shots["SHOT_DISTANCE"] >= MIN_FEET].reset_index(drop=True)
    shots["GAME_ID"] = shots["GAME_ID"].astype(str)
    shots["value"] = np.where(
        shots["SHOT_TYPE"].astype(str).str.startswith("3PT"), 3, 2)
    return shots


def candidates() -> dict:
    """name -> function returning a fresh model, listed simplest first."""
    models = {"S": lambda: make_models()[SPLINE][0]}
    for leaves in [4, 8, 16]:
        for min_child in [2000, 500]:  # larger m counts as simpler
            models[f"L({leaves}, {min_child})"] = (
                lambda k=leaves, m=min_child: LGBMClassifier(
                    num_leaves=k, min_child_samples=m, learning_rate=0.05,
                    n_estimators=150, reg_lambda=10, random_state=SEED, verbose=-1))
    return models


def oof_probabilities(shots, X, make_model, group_col, seed,
                      seasons=SEASONS) -> np.ndarray:
    """Within each season, predict each shot from a model trained without its group."""
    p = np.full(len(shots), np.nan)
    for season in seasons:
        rows = np.flatnonzero(shots["season"] == season)
        X_s, y_s = X.iloc[rows], shots["SHOT_MADE_FLAG"].iloc[rows]
        folds = GroupKFold(N_FOLDS, shuffle=True, random_state=seed)
        for train_idx, test_idx in folds.split(X_s, y_s, shots[group_col].iloc[rows]):
            model = make_model()
            model.fit(X_s.iloc[train_idx], y_s.iloc[train_idx])
            p[rows[test_idx]] = model.predict_proba(X_s.iloc[test_idx])[:, 1]
    assert not np.isnan(p).any(), "some shots never got a prediction"
    return p


def select_model(shots, X):
    """Score every candidate and apply the pre-set selection rule."""
    preds, rows = {}, []
    for name, make_model in candidates().items():
        start = time.perf_counter()
        preds[name] = oof_probabilities(shots, X, make_model, "PLAYER_ID", SEED)
        losses = {season: log_loss(shots.loc[shots["season"] == season, "SHOT_MADE_FLAG"],
                                   preds[name][shots["season"] == season])
                  for season in SEASONS}
        rows.append({"model": name, "mean": np.mean(list(losses.values())), **losses,
                     "seconds": time.perf_counter() - start})
    table = pd.DataFrame(rows)  # still in simplicity order
    print("a. OOF log loss by candidate (simplest first)")
    print(table.to_string(index=False, float_format="%.5f"))

    best = table["mean"].min()
    selected = table.loc[table["mean"] <= best + MARGIN, "model"].iloc[0]
    print(f"\nlowest mean {best:.5f} ({table.loc[table['mean'].idxmin(), 'model']}); "
          f"simplest within {MARGIN}: {selected}")
    return selected, preds


def fit_logit_line(x, y, weights):
    """Intercept and slope of an unpenalized logistic regression (Newton's method)."""
    beta = np.array([0.0, 1.0])
    for _ in range(50):
        mu = expit(beta[0] + beta[1] * x)
        error = weights * (y - mu)
        var = weights * mu * (1 - mu)
        gradient = np.array([error.sum(), error @ x])
        hessian = np.array([[var.sum(), var @ x], [var @ x, var @ (x * x)]])
        step = np.linalg.solve(hessian, gradient)
        beta += step
        if np.abs(step).max() < 1e-8:
            return beta
    raise RuntimeError("calibration fit did not converge")


def slope_table(shots, p, seasons=SEASONS) -> pd.DataFrame:
    """Per-season calibration slope with a game-clustered bootstrap interval."""
    rng = np.random.default_rng(SEED)
    rows = []
    for season in seasons:
        mask = (shots["season"] == season).to_numpy()
        x = logit(p[mask])
        y = shots["SHOT_MADE_FLAG"].to_numpy()[mask].astype(float)
        game, games = pd.factorize(shots["GAME_ID"].to_numpy()[mask])
        draws = []
        for _ in range(N_BOOTSTRAP):
            # Resample whole games: weight = how often each game was drawn.
            times = np.bincount(rng.integers(0, len(games), len(games)),
                                minlength=len(games))
            draws.append(fit_logit_line(x, y, times[game])[1])
        low, high = np.percentile(draws, [2.5, 97.5])
        rows.append({"season": season,
                     "slope": fit_logit_line(x, y, np.ones(len(y)))[1],
                     "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def recalibrate(shots, p, seasons=SEASONS) -> np.ndarray:
    """Within each season, refit intercept and slope on the logit scale."""
    out = np.full(len(p), np.nan)
    for season in seasons:
        mask = (shots["season"] == season).to_numpy()
        x = logit(p[mask])
        y = shots["SHOT_MADE_FLAG"].to_numpy()[mask].astype(float)
        a, b = fit_logit_line(x, y, np.ones(len(y)))
        out[mask] = expit(a + b * x)
    assert not np.isnan(out).any(), "some shots were not recalibrated"
    return out


def save_atomic(shots: pd.DataFrame, path=OUT_PATH, columns=SAVE_COLUMNS):
    tmp_path = path.with_suffix(".parquet.tmp")
    shots[columns].to_parquet(tmp_path, index=False)
    tmp_path.replace(path)
    print(f"\nsaved {len(shots):,} rows to {path}")


def points_residual(shots: pd.DataFrame, variant: str) -> pd.Series:
    """Points scored minus expected points."""
    return shots["value"] * (shots["SHOT_MADE_FLAG"] - shots[f"p_oof_{variant}"])


def print_calibration(shots: pd.DataFrame):
    """By band and decile: predicted, observed, and mean residual."""
    for variant in ["player"]:
        df = pd.DataFrame({
            "season": shots["season"],
            "band": distance_band(shots),
            "predicted": shots[f"p_oof_{variant}"],
            "observed": shots["SHOT_MADE_FLAG"],
            "resid per 100": points_residual(shots, variant) * 100,
        })
        # Deciles are cut within each season: 1 = lowest predicted probability.
        df["decile"] = df.groupby("season")["predicted"].transform(
            lambda p: pd.qcut(p, 10, labels=False, duplicates="drop") + 1)
        for by in ["band", "decile"]:
            for column in ["predicted", "observed", "resid per 100"]:
                table = df.pivot_table(index="season", columns=by, values=column,
                                       aggfunc="mean")
                if by == "band":
                    table = table[BANDS]
                fmt = "%.2f" if column == "resid per 100" else "%.4f"
                print(f"\n{variant} folds | {column} by {by}")
                print(table.to_string(float_format=fmt))


def player_means(df: pd.DataFrame, variant: str, eligible) -> pd.Series:
    """Centered mean residual per player. Used only for aggregate comparisons."""
    resid = points_residual(df, variant)
    return (resid - resid.mean()).groupby(df["PLAYER_ID"]).mean().loc[eligible]


def print_summary(shots: pd.DataFrame):
    """Counts, plus how much fold grouping and fold seed move player means."""
    rows = []
    for season, df in shots.groupby("season"):
        counts = df["PLAYER_ID"].value_counts()
        eligible = counts[counts >= MIN_SHOTS].index
        base = player_means(df, "player", eligible)
        row = {"season": season, "shots": len(df), f"players >= {MIN_SHOTS}": len(eligible)}
        for label, other in [("vs game folds", "game"), ("vs seed 2", "seed2")]:
            values = player_means(df, other, eligible)
            row[f"spearman {label}"] = spearmanr(base, values).statistic
            row[f"abs diff/100 {label}"] = (base - values).abs().mean() * 100
        rows.append(row)
    print("\nFold comparisons for qualifying players (aggregates only)")
    print(pd.DataFrame(rows).to_string(index=False, float_format="%.4f"))


def spread(game_sum, game_n, game_team, n_teams) -> np.ndarray:
    """Min, median, max across teams of the mean residual in their home games."""
    means = (np.bincount(game_team, weights=game_sum, minlength=n_teams)
             / np.bincount(game_team, weights=game_n, minlength=n_teams))
    return np.array([means.min(), np.median(means), means.max()])


def print_arena_benchmark(shots: pd.DataFrame):
    df = pd.DataFrame({
        "season": shots["season"],
        "game": shots["GAME_ID"],
        "home": shots["HTM"].astype(str),
        "band": distance_band(shots),
        "resid": points_residual(shots, "player") * 100,
    })
    rng = np.random.default_rng(SEED)
    rows = []
    for season, in_season in df.groupby("season"):
        home = in_season.groupby("game")["home"].first()  # one home team per game
        team_code, teams = pd.factorize(home)
        # Same shuffles for every band; whole games move together.
        shuffles = [rng.permutation(team_code) for _ in range(N_PERMUTATIONS)]
        for band in BANDS:
            games = (in_season[in_season["band"] == band].groupby("game")["resid"]
                     .agg(["sum", "size"]).reindex(home.index, fill_value=0))
            game_sum, game_n = games["sum"].to_numpy(), games["size"].to_numpy()
            observed = spread(game_sum, game_n, team_code, len(teams))
            null = np.mean([spread(game_sum, game_n, s, len(teams))
                            for s in shuffles], axis=0)
            rows.append({"season": season, "band": band,
                         "obs min": observed[0], "perm min": null[0],
                         "obs median": observed[1], "perm median": null[1],
                         "obs max": observed[2], "perm max": null[2]})
    print(f"\nArena mean residuals (points per 100 shots): observed vs. mean of "
          f"{N_PERMUTATIONS:,} permutations")
    print(pd.DataFrame(rows).to_string(index=False, float_format="%.2f"))


def run_final():
    """2025-26: spline, player folds, Amendment 7 gate. No selection step."""
    refuse_existing(FINAL_PATH)
    seasons = [HOLDOUT_SEASON]
    shots = load_in_scope(seasons)
    raw = oof_probabilities(shots, build_features(shots), candidates()["S"],
                            "PLAYER_ID", SEED, seasons)
    slopes = slope_table(shots, raw, seasons)
    print(f"{HOLDOUT_SEASON}: {len(shots):,} in-scope shots")
    print("\nCalibration slope, spline logistic, before any recalibration")
    print(slopes.to_string(index=False, float_format="%.3f"))
    gated = not slopes["slope"].between(*SLOPE_RANGE).all()
    p = recalibrate(shots, raw, seasons) if gated else raw
    print(f"\ngate {SLOPE_RANGE}: "
          f"{'triggered; recalibrated, both versions kept' if gated else 'not triggered'}")
    shots["p_oof_player"], shots["p_oof_raw"] = p, raw
    shots["model"] = "S + recalibration" if gated else "S"
    columns = [c for c in SAVE_COLUMNS if c != "p_oof_game"]
    columns += ["p_oof_raw", "SHOT_DISTANCE", "SHOT_TYPE"]  # for the band table
    save_atomic(shots, FINAL_PATH, columns)


def main(argv=None):
    if is_final(argv):
        return run_final()
    start = time.perf_counter()
    shots = load_in_scope()
    X = build_features(shots)
    selected, preds = select_model(shots, X)
    make_model = candidates()[selected]

    final = {
        "player": preds[selected],
        "game": oof_probabilities(shots, X, make_model, "GAME_ID", SEED),
        "seed2": oof_probabilities(shots, X, make_model, "PLAYER_ID", SECOND_SEED),
    }

    before = slope_table(shots, final["player"])
    print(f"\nb. Calibration slopes, {selected}, before recalibration")
    print(before.to_string(index=False, float_format="%.3f"))
    outside = before[~before["slope"].between(*SLOPE_RANGE)]
    if len(outside):
        print(f"\ngate: {len(outside)} season(s) outside {SLOPE_RANGE}; "
              "recalibrating every season")
        final = {name: recalibrate(shots, p) for name, p in final.items()}
        print("\nSlopes after recalibration (point estimate is 1 by construction)")
        print(slope_table(shots, final["player"]).to_string(index=False, float_format="%.3f"))
    else:
        print(f"\ngate: all seasons inside {SLOPE_RANGE}; no recalibration")

    if selected != "S":
        print("\nc. Calibration slopes, spline logistic (not selected, not recalibrated)")
        print(slope_table(shots, preds["S"]).to_string(index=False, float_format="%.3f"))
    else:
        print("\nc. The spline logistic was selected; its slopes are shown above.")

    for name, p in final.items():
        shots[f"p_oof_{name}"] = p
    shots["model"] = selected + (" + recalibration" if len(outside) else "")
    save_atomic(shots)
    print_summary(shots)
    print_calibration(shots)
    print_arena_benchmark(shots)
    print(f"\ntotal: {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
