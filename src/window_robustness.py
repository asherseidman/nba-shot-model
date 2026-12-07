"""Is the 3-season training window robust across validation seasons?

Reads seasons 2015-16 through 2024-25 only. There is deliberately no --final.
"""

import pandas as pd

from baseline import make_models
from diagnose_drift import BANDS, distance_band
from evaluate import score_predictions, time_split
from features import build_features, load_modeling_table

SEASONS = [f"{y}-{str(y + 1)[-2:]}" for y in range(2015, 2025)]  # to 2024-25
VALIDATION_SEASONS = ["2022-23", "2023-24", "2024-25"]
INDEPENDENT_SEASONS = ["2022-23", "2023-24"]  # not used to pick the 3-season window
WINDOWS = [1, 2, 3, 5, "all"]
MODEL = "3. LightGBM: all (untuned)"
CURRENT_WINDOW = 3
MARGIN = 0.0005
# 2024-25 log loss from diagnose_drift.py; must be reproduced.
EXPECTED_2024_25 = {1: 0.65137, 2: 0.65102, 3: 0.65091, 5: 0.65122, "all": 0.65290}
TOLERANCE = 1e-5


def run_one(shots, X, valid_season, window) -> dict:
    y = shots["SHOT_MADE_FLAG"]
    # time_split gives every season before valid_season; trim to the window.
    train_idx, valid_idx = time_split(shots["season"], holdout=valid_season)
    if window != "all":
        earlier = sorted(shots["season"].iloc[train_idx].unique())
        keep = shots["season"].iloc[train_idx].isin(earlier[-window:]).to_numpy()
        train_idx = train_idx[keep]

    model, _ = make_models()[MODEL]  # fresh, unfitted
    model.fit(X.iloc[train_idx], y.iloc[train_idx])
    p = model.predict_proba(X.iloc[valid_idx])[:, 1]

    y_valid = y.iloc[valid_idx]
    scores = score_predictions(y_valid, p, y.iloc[train_idx])
    error = p - y_valid.to_numpy()  # averaging this gives predicted minus observed
    band_bias = pd.Series(error).groupby(
        distance_band(shots.iloc[valid_idx]).to_numpy()).mean()
    return {
        "valid_season": valid_season,
        "window": window,
        "n_train_seasons": shots["season"].iloc[train_idx].nunique(),
        "log_loss": scores["log_loss"],
        "brier": scores["brier"],
        "bias": error.mean(),
        **{f"bias {band}": band_bias[band] for band in BANDS},
    }


def apply_rule(mean_loss: pd.Series):
    """Keep CURRENT_WINDOW unless the lowest mean beats it by more than MARGIN."""
    assert CURRENT_WINDOW in mean_loss.index, f"window {CURRENT_WINDOW} was not run"
    lowest = mean_loss.idxmin()
    gap = mean_loss[CURRENT_WINDOW] - mean_loss[lowest]  # >= 0, lower loss is better
    adopted = lowest if gap > MARGIN else CURRENT_WINDOW

    print("\nDecision rule")
    print(f"lowest mean log loss:   {mean_loss[lowest]:.5f} (window {lowest})")
    print(f"window-{CURRENT_WINDOW} mean log loss (avg over {len(VALIDATION_SEASONS)} "
          f"validation seasons): {mean_loss[CURRENT_WINDOW]:.5f}")
    print(f"gap:                    {gap:.5f} (must exceed {MARGIN} to switch)")
    print(f"adopted window:         {adopted}")


def main():
    shots = load_modeling_table(35, seasons=SEASONS)
    shots["season"] = shots["season"].astype(str)
    assert set(shots["season"]) == set(SEASONS), "unexpected seasons loaded"
    X = build_features(shots)

    results = pd.DataFrame([run_one(shots, X, season, window)
                            for season in VALIDATION_SEASONS
                            for window in WINDOWS])

    check = results[results["valid_season"] == "2024-25"]
    for window, got in zip(check["window"], check["log_loss"]):
        if abs(got - EXPECTED_2024_25[window]) > TOLERANCE:
            raise SystemExit(f"FAILED reproduction check, window {window}: got "
                             f"{got:.6f}, expected {EXPECTED_2024_25[window]}")

    print("Bias = mean predicted minus observed.")
    for season, table in results.groupby("valid_season"):
        print(f"\nValidation season {season}")
        print(table.drop(columns="valid_season")
              .to_string(index=False, float_format="%.5f"))

    winners = results.loc[results.groupby("valid_season")["log_loss"].idxmin(),
                          ["valid_season", "window", "log_loss"]]
    print("\nLowest log loss in each validation season")
    print(winners.to_string(index=False, float_format="%.5f"))

    # Reported for information; the rule does not use the two-season mean.
    independent = results[results["valid_season"].isin(INDEPENDENT_SEASONS)]
    means = pd.DataFrame({
        "mean_3_seasons (rule)": results.groupby("window", sort=False)["log_loss"].mean(),
        "mean_2022-24 only": independent.groupby("window", sort=False)["log_loss"].mean(),
    })
    print("\nMean log loss per window")
    print(means.to_string(float_format="%.5f"))

    apply_rule(means["mean_3_seasons (rule)"])


if __name__ == "__main__":
    main()
