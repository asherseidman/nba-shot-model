"""Is ACTION_TYPE labeling related to whether the shot went in? No models.

Reads seasons 2015-16 through 2024-25 only. There is deliberately no --final.
"""

import pandas as pd

from diagnose_drift import BANDS, distance_band
from features import load_modeling_table

SEASONS = [f"{y}-{str(y + 1)[-2:]}" for y in range(2015, 2025)]  # to 2024-25
GENERIC = ["Jump Shot", "Layup Shot", "Dunk Shot", "Hook Shot"]
TOP_N = 25
THRESHOLD_POINTS = 2.0


def load() -> pd.DataFrame:
    shots = load_modeling_table(35, seasons=SEASONS)
    df = pd.DataFrame({
        "season": shots["season"].astype(str),
        "label": shots["ACTION_TYPE"].astype(str),
        "made": shots["SHOT_MADE_FLAG"],
        "distance": shots["SHOT_DISTANCE"],
        "shot_type": shots["SHOT_TYPE"].astype(str),
        "band": distance_band(shots),
    })
    assert set(df["season"]) == set(SEASONS), "unexpected seasons loaded"
    return df


def print_label_tables(df: pd.DataFrame):
    # Make rate of all shots from the same season, distance foot and shot type.
    expected = df.groupby(["season", "distance", "shot_type"])["made"].transform("mean")
    df = df.assign(excess=df["made"] - expected)

    top = df["label"].value_counts().head(TOP_N).index  # pooled over all seasons
    grouped = df[df["label"].isin(top)].groupby(["label", "season"])
    tables = [
        ("shots", grouped.size(), "%.0f"),
        ("make rate", grouped["made"].mean(), "%.3f"),
        ("mean distance (ft)", grouped["distance"].mean(), "%.1f"),
        ("mean (made - same season, foot, shot type rate)",
         grouped["excess"].mean(), "%+.3f"),
    ]
    for title, values, fmt in tables:
        print(f"\na. {title}")
        print(values.unstack("season").loc[top]
              .to_string(float_format=lambda v: fmt % v, na_rep="."))


def generic_share_gap(df: pd.DataFrame) -> pd.DataFrame:
    """Percent of makes and of misses with a generic label, per season and band."""
    df = df.assign(generic=df["label"].isin(GENERIC))
    share = df.groupby(["season", "band", "made"])["generic"].mean().unstack("made") * 100
    table = pd.DataFrame({"pct_of_makes": share[1], "pct_of_misses": share[0]})
    table["diff_points"] = table["pct_of_makes"] - table["pct_of_misses"]
    return table.reindex(pd.MultiIndex.from_product(
        [SEASONS, BANDS], names=["season", "band"]))


def print_gap_tables(table: pd.DataFrame):
    print("\nb. Generic-label share among makes vs. misses")
    print(table.to_string(float_format="%.2f"))

    over = table[table["diff_points"].abs() > THRESHOLD_POINTS]
    print(f"\nc. Cells differing by more than {THRESHOLD_POINTS} points (either direction)")
    print(over.to_string(float_format="%.2f") if len(over) else "none")


def main():
    df = load()
    print_label_tables(df)
    print_gap_tables(generic_share_gap(df))


if __name__ == "__main__":
    main()
