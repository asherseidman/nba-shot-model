"""Compare untuned shot-make models.

Usage:
    python src/baseline.py          # validation: train 2021-22 to 2023-24, score 2024-25
    python src/baseline.py --final  # final: train 2022-23 to 2024-25, score 2025-26
    python src/baseline.py --window 5  # train on the 5 seasons before the scored one
"""

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save plots to file without opening a window

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from evaluate import (HOLDOUT_SEASON, calibration_table, plot_calibration,
                      score_predictions, time_split)
from features import build_features, load_modeling_table

VALIDATION_SEASON = "2024-25"
DEFAULT_WINDOW = 3  # see the window rule in CLAUDE.md
REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"
DISTANCE_SETTINGS = [35, None]
COMMON_HOLDOUT_FEET = 35  # like-for-like: every model scored on these shots
SIMPLE_COLS = ["SHOT_DISTANCE", "is_three"]
# Fixed knot locations in feet, denser where make rate changes quickly
# (near the rim and around the three-point line).
DISTANCE_KNOTS = [0, 2, 4, 6, 10, 14, 18, 22, 24, 26, 30, 35]


def make_models() -> dict:
    """name -> (unfitted model, columns it uses; None means all features)."""
    # Scaling and the spline are Pipeline steps: .fit(train rows) learns them
    # from training data only, and predict_proba reuses what was learned.
    spline_and_scale = ColumnTransformer(
        [("distance_spline",
          SplineTransformer(knots=np.array(DISTANCE_KNOTS).reshape(-1, 1),
                            degree=3, include_bias=False),
          ["SHOT_DISTANCE"])],
        remainder=StandardScaler(),  # scale the other four features
    )
    return {
        "1. logistic: distance + is_three": (
            Pipeline([("scale", StandardScaler()),
                      ("model", LogisticRegression(max_iter=1000))]),
            SIMPLE_COLS,
        ),
        "2. logistic: all + distance spline": (
            Pipeline([("spline_and_scale", spline_and_scale),
                      ("model", LogisticRegression(max_iter=1000))]),
            None,
        ),
        "3. LightGBM: all (untuned)": (
            LGBMClassifier(random_state=42, verbose=-1),
            None,
        ),
    }


def describe_split(seasons, train_idx, test_idx) -> str:
    """The seasons actually in the training and scored rows."""
    train, scored = (", ".join(sorted(set(seasons.iloc[i]))) for i in (train_idx, test_idx))
    return f"training seasons: {train} | scored season: {scored}"


def run_setting(max_shot_distance, score_season, window):
    shots = load_modeling_table(max_shot_distance)
    X = build_features(shots)
    y = shots["SHOT_MADE_FLAG"]
    train_idx, test_idx = time_split(shots["season"].astype(str),
                                   holdout=score_season, window=window)
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    if score_season == HOLDOUT_SEASON:
        print(describe_split(shots["season"].astype(str), train_idx, test_idx))

    # Model 0: every shot gets the training seasons' make rate.
    start = time.perf_counter()
    preds = {"0. league average": np.full(len(test_idx), y_train.mean())}
    seconds = {"0. league average": time.perf_counter() - start}
    for name, (model, cols) in make_models().items():
        X_used = X if cols is None else X[cols]
        start = time.perf_counter()
        model.fit(X_used.iloc[train_idx], y_train)
        preds[name] = model.predict_proba(X_used.iloc[test_idx])[:, 1]
        seconds[name] = time.perf_counter() - start  # fit + predict

    rows = []
    for name, p in preds.items():
        scores = score_predictions(y_test, p, y_train)
        rows.append({"model": name, "log_loss": scores["log_loss"],
                     "brier": scores["brier"],
                     "seconds": round(seconds[name], 1)})
    table = pd.DataFrame(rows)

    label = "no cap" if max_shot_distance is None else f"{max_shot_distance} ft"
    print(f"\nmax_shot_distance = {label} | train {len(train_idx):,} | "
          f"{score_season} scored {len(test_idx):,}")
    print(table.to_string(index=False, float_format="%.5f"))

    best = table.loc[table["log_loss"].idxmin(), "model"]
    ax = plot_calibration(calibration_table(y_test, preds[best]), label=best)
    ax.set_title(f"Calibration, {score_season} ({label})")
    suffix = "nocap" if max_shot_distance is None else f"max{max_shot_distance}"
    out_path = REPORTS_DIR / f"calibration_{score_season}_{suffix}_w{window}.png"
    ax.figure.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(ax.figure)
    print(f"best: {best} -> {out_path}")

    # Score the same predictions on the common shots only.
    common = (shots["SHOT_DISTANCE"].iloc[test_idx] <= COMMON_HOLDOUT_FEET).to_numpy()
    like_rows = []
    for name, p in preds.items():
        scores = score_predictions(y_test[common], p[common], y_train)
        like_rows.append({"model": name, "trained_with": label,
                          "holdout_shots": int(common.sum()),
                          "log_loss": scores["log_loss"], "brier": scores["brier"]})
    return like_rows


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Compare baseline shot models.",
                                     allow_abbrev=False)  # "--fin" must fail
    parser.add_argument("--final", action="store_true",
                        help=f"score {HOLDOUT_SEASON}; run once, at the end")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW,
                        help="train on this many seasons before the scored season")
    return parser.parse_args(argv)


def main():
    args = parse_args()
    score_season = HOLDOUT_SEASON if args.final else VALIDATION_SEASON

    print(f"training window: {args.window} season(s) before {score_season}")

    REPORTS_DIR.mkdir(exist_ok=True)
    like_rows = []
    for setting in DISTANCE_SETTINGS:
        like_rows += run_setting(setting, score_season, args.window)

    like = pd.DataFrame(like_rows).sort_values(["model", "trained_with"])
    assert like["holdout_shots"].nunique() == 1, "scored shots differ between settings"
    print(f"\nLike-for-like: all models scored on {score_season} shots "
          f"<= {COMMON_HOLDOUT_FEET} ft")
    print(like.to_string(index=False, float_format="%.5f"))


if __name__ == "__main__":
    main()
