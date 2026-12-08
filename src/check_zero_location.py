"""Describe shots recorded at (0, 0) and how they are spread. No models.

Reads seasons 2015-16 through 2024-25; --final adds 2025-26.
"""

import math

import numpy as np
import pandas as pd

from evaluate import HOLDOUT_SEASON
from features import load_modeling_table
from final_run import is_final

SEASONS = [f"{y}-{str(y + 1)[-2:]}" for y in range(2015, 2025)]  # to 2024-25
FINAL_SEASONS = SEASONS + [HOLDOUT_SEASON]
GROUPS = ["dunk", "tip/putback", "layup", "other"]


def load(seasons=SEASONS) -> pd.DataFrame:
    shots = load_modeling_table(max_shot_distance=None, seasons=seasons)
    assert "HTM" in shots.columns, "HTM column is missing"
    label = shots["ACTION_TYPE"].astype(str).str.lower()
    at_origin = (shots["LOC_X"] == 0) & (shots["LOC_Y"] == 0)
    df = pd.DataFrame({
        "season": shots["season"].astype(str),
        "game": shots["GAME_ID"].astype(str),
        "home": shots["HTM"].astype(str),
        "made": shots["SHOT_MADE_FLAG"],
        "distance": shots["SHOT_DISTANCE"],
        "at_origin": at_origin,
        # np.select takes the first condition that matches.
        "group": np.select(
            [label.str.contains("dunk"),
             label.str.contains("tip|putback"),
             label.str.contains("layup|finger roll")],
            GROUPS[:3], default=GROUPS[3]),
    })
    assert set(df["season"]) == set(seasons), "unexpected seasons loaded"
    return df


def print_origin_vs_zero_feet(df: pd.DataFrame, seasons=SEASONS):
    sets = {
        "at (0,0)": df[df["at_origin"]],
        "0 ft, not at (0,0)": df[(df["distance"] == 0) & ~df["at_origin"]],
    }
    for name, subset in sets.items():
        by_season = subset.groupby("season")
        table = pd.DataFrame({"count": by_season.size(),
                              "make_rate": by_season["made"].mean()})
        share = pd.crosstab(subset["season"], subset["group"], normalize="index") * 100
        share = share.reindex(columns=GROUPS, fill_value=0).add_suffix(" %")
        print(f"\na. Shots {name}")
        print(table.join(share).reindex(seasons).to_string(float_format="%.3f", na_rep="."))


def min_median_max(values: pd.Series) -> dict:
    """Spread of a (season, home team) series across teams, per season."""
    return values.groupby(level="season").agg(["min", "median", "max"])


def print_concentration(df: pd.DataFrame):
    team_share = df.groupby(["season", "home"])["at_origin"].mean() * 100
    print("\nb. Share of shots at (0,0) in each home team's games (%), across teams")
    print(min_median_max(team_share).to_string(float_format="%.2f"))

    rows = []
    for season, games in df.groupby(["season", "game"])["at_origin"].sum().groupby("season"):
        top_n = math.ceil(len(games) * 0.10)
        total = games.sum()
        rows.append({
            "season": season,
            "games": len(games),
            "shots_at_00": int(total),
            "% games with any": (games > 0).mean() * 100,
            "% of (0,0) shots in top 10% games":
                games.nlargest(top_n).sum() / total * 100 if total else np.nan,
        })
    print("\nb. Concentration by game")
    print(pd.DataFrame(rows).to_string(index=False, float_format="%.2f", na_rep="."))


def main(argv=None):
    seasons = FINAL_SEASONS if is_final(argv) else SEASONS
    df = load(seasons)
    print_origin_vs_zero_feet(df, seasons)
    print_concentration(df)

    dunks = df[df["group"] == "dunk"]
    print("\nc. Mean dunk SHOT_DISTANCE (ft) per home team, across teams")
    print(min_median_max(dunks.groupby(["season", "home"])["distance"].mean())
          .to_string(float_format="%.2f"))


if __name__ == "__main__":
    main()
