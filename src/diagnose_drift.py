"""Diagnose underprediction on the 2024-25 validation season.

Uses seasons through 2024-25 only. There is deliberately no --final option.
"""

import pandas as pd

from baseline import VALIDATION_SEASON, make_models  # same specs as the ladder
from evaluate import calibration_table, score_predictions
from features import build_features, load_modeling_table

MAX_FEET = 35
WINDOWS = [1, 2, 3, 5, 9]  # number of seasons ending 2023-24
ABLATION_MODELS = ["2. logistic: all + distance spline", "3. LightGBM: all (untuned)"]
LIGHTGBM = ABLATION_MODELS[1]
BANDS = ["0-3 ft", "4-9 ft", "10-15 ft", "16+ ft two", "three"]
# 9-season validation log loss reported by baseline.py; must be reproduced.
EXPECTED_LOG_LOSS = {ABLATION_MODELS[0]: 0.65579, ABLATION_MODELS[1]: 0.65290}
TOLERANCE = 1e-5


def load_through_validation() -> pd.DataFrame:
    shots = load_modeling_table(MAX_FEET)
    shots["season"] = shots["season"].astype(str)
    # Drop later seasons immediately, so nothing below can see them.
    return shots[shots["season"] <= VALIDATION_SEASON].reset_index(drop=True)


def distance_band(shots: pd.DataFrame) -> pd.Series:
    """Two-pointers by distance (left edge included); all threes together."""
    band = pd.cut(shots["SHOT_DISTANCE"], bins=[0, 4, 10, 16, float("inf")],
                  right=False, labels=BANDS[:4]).astype(str)
    band[shots["SHOT_TYPE"].astype(str).str.startswith("3PT")] = "three"
    return band


def print_band_tables(shots: pd.DataFrame):
    df = pd.DataFrame({"season": shots["season"], "band": distance_band(shots),
                       "made": shots["SHOT_MADE_FLAG"]})

    rate = df.pivot_table(index="season", columns="band", values="made",
                          aggfunc="mean")[BANDS]
    rate["all"] = df.groupby("season")["made"].mean()
    count = pd.crosstab(df["season"], df["band"])[BANDS]
    share = count.div(count.sum(axis=1), axis=0)
    count["all"] = count.sum(axis=1)

    print("\n1a. Make rate by distance band")
    print(rate.to_string(float_format="%.4f"))
    print("\n1b. Share of shots by distance band")
    print(share.to_string(float_format="%.4f"))
    print("\n1c. Shot count by distance band")
    print(count.to_string())


def fit_predict(name, shots, X, n_seasons):
    """Train on the last n_seasons before validation, predict validation."""
    earlier = sorted(s for s in shots["season"].unique() if s < VALIDATION_SEASON)
    train = shots["season"].isin(earlier[-n_seasons:])
    valid = shots["season"] == VALIDATION_SEASON
    y = shots["SHOT_MADE_FLAG"]

    model, cols = make_models()[name]  # a fresh, unfitted model each call
    X_used = X if cols is None else X[cols]
    model.fit(X_used[train], y[train])
    return model.predict_proba(X_used[valid])[:, 1], y[valid], y[train]


def print_calibration(shots, X):
    p, y_valid, _ = fit_predict(LIGHTGBM, shots, X, n_seasons=max(WINDOWS))
    table = calibration_table(y_valid, p)
    table.index = range(1, len(table) + 1)
    table.index.name = "bin"
    table["pred_minus_obs"] = table["mean_predicted"] - table["observed_rate"]

    print(f"\n2. LightGBM trained through 2023-24, calibration on {VALIDATION_SEASON}")
    print(table.to_string(float_format="%.4f"))
    print(f"overall: n={len(p):,} | mean predicted {p.mean():.4f} | "
          f"observed {y_valid.mean():.4f} | difference {p.mean() - y_valid.mean():+.4f}")

    band = distance_band(shots).loc[y_valid.index]
    by_band = (
        pd.DataFrame({"band": band, "p": p, "y": y_valid})
        .groupby("band")
        .agg(count=("y", "size"), mean_predicted=("p", "mean"),
             observed_rate=("y", "mean"))
        .loc[BANDS]
    )
    by_band["pred_minus_obs"] = by_band["mean_predicted"] - by_band["observed_rate"]
    print("\n2b. Same model and shots, by distance band")
    print(by_band.to_string(float_format="%.4f"))


def print_window_ablation(shots, X):
    rows = []
    for name in ABLATION_MODELS:
        for n in WINDOWS:
            p, y_valid, y_train = fit_predict(name, shots, X, n)
            scores = score_predictions(y_valid, p, y_train)
            if n == max(WINDOWS):
                gap = abs(scores["log_loss"] - EXPECTED_LOG_LOSS[name])
                if gap > TOLERANCE:
                    raise SystemExit(
                        f"FAILED reproduction check for {name}: got "
                        f"{scores['log_loss']:.6f}, expected {EXPECTED_LOG_LOSS[name]}")
            top = calibration_table(y_valid, p).iloc[-1]  # highest predictions
            rows.append({
                "model": name,
                "seasons": n,
                "log_loss": scores["log_loss"],
                "brier": scores["brier"],
                "bias": p.mean() - y_valid.mean(),
                "top_bin_bias": top["mean_predicted"] - top["observed_rate"],
            })

    print(f"\n3. Training-window ablation, scored on {VALIDATION_SEASON} "
          f"(<= {MAX_FEET} ft). Bias = predicted minus observed.")
    print(pd.DataFrame(rows).to_string(index=False, float_format="%.5f"))


def main():
    shots = load_through_validation()
    X = build_features(shots)
    print_band_tables(shots)
    print_calibration(shots, X)
    print_window_ablation(shots, X)


if __name__ == "__main__":
    main()
