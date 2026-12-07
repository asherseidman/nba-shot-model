"""The names step (Amendments 4(d) and 6): 2024-25 only, written once."""

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

from features import PROJECT_ROOT, SHOTS_PATH, build_features
from ratings import PROCESSED, rate_season
from ratings_expected import (MIN_SHOTS, N_FOLDS, SEED, SLOPE_RANGE, candidates,
                              fit_logit_line)
from ratings_extra import PRIMARY_FEET, action_features, load_scope

SEASON = "2024-25"
OUT_PATH = PROJECT_ROOT / "reports" / f"ratings_names_{SEASON}.txt"


def action_variant() -> pd.Series:
    """2024-25 shrunken ratings under the ACTION_TYPE variant, as in run 2b."""
    shots = load_scope(PRIMARY_FEET)
    shots = shots[shots["season"] == SEASON].reset_index(drop=True)
    X = build_features(shots).join(action_features(shots))
    y = shots["SHOT_MADE_FLAG"]
    p = np.full(len(shots), np.nan)
    folds = GroupKFold(N_FOLDS, shuffle=True, random_state=SEED)
    for train_idx, test_idx in folds.split(X, y, shots["PLAYER_ID"]):
        model = candidates()["S"]()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        p[test_idx] = model.predict_proba(X.iloc[test_idx])[:, 1]
    slope = fit_logit_line(logit(p), y.to_numpy().astype(float), np.ones(len(y)))[1]
    assert SLOPE_RANGE[0] <= slope <= SLOPE_RANGE[1], "calibration gate would trigger"
    return rate_season(shots.assign(p=p), p_col="p")[0]["shrunk"]


def main():
    if OUT_PATH.exists():
        raise SystemExit(f"{OUT_PATH} already exists; names are printed once.")

    ratings = pd.read_parquet(PROCESSED / "ratings.parquet")
    q = ratings[(ratings["season"] == SEASON) & (ratings["n"] >= MIN_SHOTS)]
    q = q.set_index("PLAYER_ID")
    variant = action_variant().loc[q.index]

    # Must match the 2024-25 ACTION_TYPE row of run 2b before any name is printed.
    assert len(q) == 168
    assert round(float(spearmanr(q["shrunk"], variant).statistic), 4) == 0.9910
    assert round(float((q["shrunk"] - variant).abs().mean() * 100), 4) == 0.5293

    names = pd.read_parquet(SHOTS_PATH, columns=["PLAYER_ID", "PLAYER_NAME"],
                            filters=[("season", "in", [SEASON])])
    names = names.drop_duplicates("PLAYER_ID").set_index("PLAYER_ID")["PLAYER_NAME"]

    table = pd.DataFrame({
        "name": names.loc[q.index].astype(str),
        "shots": q["n"],
        "raw mean": q["raw"] * 100,
        "post mean": q["shrunk"] * 100,
        "post sd": q["post_sd"] * 100,
        "vs typical": (q["shrunk"] - q["mu"]) * 100,
        "variant": variant * 100,
    })
    table["rank"] = table["post mean"].rank(ascending=False).astype(int)
    table["variant rank"] = table["variant"].rank(ascending=False).astype(int)
    table = table.sort_values("rank")
    table["change"] = table["variant"] - table["post mean"]
    table["rank change"] = table["rank"] - table["variant rank"]  # positive = moves up

    columns = ["rank", "name", "shots", "raw mean", "post mean", "post sd", "vs typical"]
    movers = table.loc[table["change"].abs().sort_values(ascending=False).index[:10]]
    mover_columns = ["name", "post mean", "variant", "change", "rank", "variant rank",
                     "rank change"]

    def show(frame):
        return frame.to_string(index=False, float_format="%.2f")

    text = "\n".join([
        f"{SEASON} shot-making ratings, {len(table)} players with >= {MIN_SHOTS} shots "
        f"from {PRIMARY_FEET} to 35 ft.",
        "Units: points per 100 in-scope shots relative to the season's all-shot mean.",
        f"mu_hat (typical qualifier) = {q['mu'].iloc[0] * 100:+.2f}",
        "", "Top 15 by posterior mean", show(table.head(15)[columns]),
        "", "Bottom 15 by posterior mean", show(table.tail(15)[columns]),
        "", "10 largest moves under the ACTION_TYPE variant "
            "(rank change: positive = moves up)",
        show(movers[mover_columns]), "",
    ])
    OUT_PATH.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
