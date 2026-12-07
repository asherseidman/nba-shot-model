"""Out-of-fold make probabilities for in-scope shots. No ratings or shrinkage.

Design: see "Ratings design" in CLAUDE.md. Reads 2017-18 through 2024-25 only.
Output: data/processed/shot_expectations.parquet
"""

import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

from baseline import make_models
from diagnose_drift import distance_band
from features import PROJECT_ROOT, build_features, load_modeling_table

SEASONS = [f"{y}-{str(y + 1)[-2:]}" for y in range(2017, 2025)]  # to 2024-25
MIN_FEET, MAX_FEET = 10, 35
MODEL = "3. LightGBM: all (untuned)"
N_FOLDS = 10
SEED = 42
MIN_SHOTS = 300
BANDS = ["10-15 ft", "16+ ft two", "three"]
N_PERMUTATIONS = 1000
VARIANTS = {"player": "PLAYER_ID", "game": "GAME_ID"}  # fold grouping column
OUT_PATH = PROJECT_ROOT / "data" / "processed" / "shot_expectations.parquet"


def load_in_scope() -> pd.DataFrame:
    shots = load_modeling_table(MAX_FEET, seasons=SEASONS)
    shots["season"] = shots["season"].astype(str)
    assert set(shots["season"]) == set(SEASONS), "unexpected seasons loaded"
    shots = shots[shots["SHOT_DISTANCE"] >= MIN_FEET].reset_index(drop=True)
    shots["GAME_ID"] = shots["GAME_ID"].astype(str)
    shots["value"] = np.where(
        shots["SHOT_TYPE"].astype(str).str.startswith("3PT"), 3, 2)
    return shots


def oof_probabilities(X, y, groups) -> np.ndarray:
    """Each shot is predicted by a model trained without its group."""
    p = np.full(len(y), np.nan)
    folds = GroupKFold(N_FOLDS, shuffle=True, random_state=SEED)
    for train_idx, test_idx in folds.split(X, y, groups):
        model, _ = make_models()[MODEL]  # fresh, unfitted
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        p[test_idx] = model.predict_proba(X.iloc[test_idx])[:, 1]
    assert not np.isnan(p).any(), "some shots never got a prediction"
    return p


def add_predictions(shots: pd.DataFrame) -> pd.DataFrame:
    X = build_features(shots)
    runtimes = []
    for name in VARIANTS:
        shots[f"p_oof_{name}"] = np.nan
    for season in SEASONS:
        rows = shots.index[shots["season"] == season]
        row = {"season": season}
        for name, group_col in VARIANTS.items():
            start = time.perf_counter()
            shots.loc[rows, f"p_oof_{name}"] = oof_probabilities(
                X.loc[rows], shots.loc[rows, "SHOT_MADE_FLAG"],
                shots.loc[rows, group_col])
            row[f"{name} folds (s)"] = time.perf_counter() - start
        runtimes.append(row)
    print("Runtimes")
    print(pd.DataFrame(runtimes).to_string(index=False, float_format="%.1f"))
    return shots


def save_atomic(shots: pd.DataFrame):
    columns = ["GAME_ID", "GAME_EVENT_ID", "season", "PLAYER_ID", "value",
               "p_oof_player", "p_oof_game"]
    tmp_path = OUT_PATH.with_suffix(".parquet.tmp")
    shots[columns].to_parquet(tmp_path, index=False)
    tmp_path.replace(OUT_PATH)
    print(f"\nsaved {len(shots):,} rows to {OUT_PATH}")


def points_residual(shots: pd.DataFrame, variant: str) -> pd.Series:
    """Points scored minus expected points."""
    return shots["value"] * (shots["SHOT_MADE_FLAG"] - shots[f"p_oof_{variant}"])


def print_calibration(shots: pd.DataFrame):
    """By band and decile: predicted, observed, and mean residual."""
    for variant in VARIANTS:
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


def print_summary(shots: pd.DataFrame):
    """Shot and player counts, plus how much the two fold variants differ."""
    rows = []
    for season, df in shots.groupby("season"):
        eligible = df["PLAYER_ID"].value_counts()
        eligible = eligible[eligible >= MIN_SHOTS].index
        per_player = {}
        for variant in VARIANTS:
            resid = points_residual(df, variant)
            centered = resid - resid.mean()  # season league mean
            per_player[variant] = centered.groupby(df["PLAYER_ID"]).mean().loc[eligible]
        gap = per_player["player"] - per_player["game"]
        rows.append({
            "season": season,
            "shots": len(df),
            f"players >= {MIN_SHOTS}": len(eligible),
            "mean resid per 100 (player)": points_residual(df, "player").mean() * 100,
            "mean resid per 100 (game)": points_residual(df, "game").mean() * 100,
            "spearman": spearmanr(per_player["player"], per_player["game"]).statistic,
            "mean abs diff per 100": gap.abs().mean() * 100,
        })
    print("\nPer-season summary and fold-variant comparison")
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


def main():
    start = time.perf_counter()
    shots = add_predictions(load_in_scope())
    save_atomic(shots)
    print_summary(shots)
    print_calibration(shots)
    mark = time.perf_counter()
    print_arena_benchmark(shots)
    print(f"\narena benchmark: {time.perf_counter() - mark:.1f}s | "
          f"total: {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
