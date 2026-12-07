"""Describe differences between home arenas. No models.

Reads seasons 2017-18 through 2024-25 only. "Arena" means the home team (HTM).
"""

import pandas as pd

from diagnose_drift import BANDS, distance_band
from features import load_modeling_table

SEASONS = [f"{y}-{str(y + 1)[-2:]}" for y in range(2017, 2025)]  # to 2024-25
LATEST = SEASONS[-1]


def load() -> pd.DataFrame:
    shots = load_modeling_table(35, seasons=SEASONS)
    df = pd.DataFrame({
        "season": shots["season"].astype(str),
        "home": shots["HTM"].astype(str),
        "label": shots["ACTION_TYPE"].astype(str),
        "distance": shots["SHOT_DISTANCE"],
        "band": distance_band(shots),
    })
    # Residual: made minus the league make rate for the same season, foot, shot type.
    keys = [df["season"], df["distance"], shots["SHOT_TYPE"].astype(str)]
    made = shots["SHOT_MADE_FLAG"]
    df["residual"] = made - made.groupby(keys).transform("mean")
    assert set(df["season"]) == set(SEASONS), "unexpected seasons loaded"
    return df


def consecutive_correlations(values: pd.Series) -> list:
    """Correlation across arenas between each pair of neighboring seasons.

    values is indexed by (season, home).
    """
    wide = values.unstack("season")[SEASONS]
    return [wide[a].corr(wide[b]) for a, b in zip(SEASONS, SEASONS[1:])]


def print_residuals(df: pd.DataFrame):
    cells = df.groupby(["season", "band", "home"])["residual"].agg(["size", "mean"])
    cells["mean"] *= 100  # percentage points

    spread = cells.groupby(level=["season", "band"]).agg(["min", "median", "max"])
    spread.columns = [f"{'shots' if col == 'size' else 'resid'} {stat}"
                      for col, stat in spread.columns]
    spread = spread.reindex(pd.MultiIndex.from_product(
        [SEASONS, BANDS], names=["season", "band"]))
    print("1. Per arena: shot count and mean residual (points), across 30 home teams")
    print(spread.to_string(float_format="%.2f"))

    rows = []
    for band in BANDS:
        r = consecutive_correlations(cells.xs(band, level="band")["mean"])
        rows.append({"band": band, "pairs": len(r), "mean_r": sum(r) / len(r),
                     "min_r": min(r), "max_r": max(r)})
    print("\n2. Consecutive-season correlation of arena mean residual")
    print(pd.DataFrame(rows).to_string(index=False, float_format="%.3f"))


def print_dunks(df: pd.DataFrame):
    dunks = df[df["label"].str.contains("Dunk")]
    stats = dunks.groupby(["season", "home"])["distance"].agg(["size", "median", "mean"])

    counts = pd.crosstab(stats.index.get_level_values("season"), stats["median"].to_numpy())
    counts.index.name, counts.columns.name = "season", "median dunk ft"
    print("\n3. Number of arenas at each median dunk SHOT_DISTANCE")
    print(counts.to_string())

    r = consecutive_correlations(stats["median"])
    print("\n4. Consecutive-season correlation of median dunk distance")
    print(f"mean r {pd.Series(r).mean():.3f} | pairs: "
          + ", ".join(f"{v:.3f}" for v in r))

    # Medians are whole feet and tie often, so the mean breaks ties.
    latest = stats.loc[LATEST].sort_values(["median", "mean"], ascending=False)
    latest.columns = ["dunks", "median_ft", "mean_ft"]
    print(f"\n5. Five highest arenas, {LATEST} (ties ordered by mean)")
    print(latest.head(5).to_string(float_format="%.2f"))
    print(f"\n6. Five lowest arenas, {LATEST} (lowest last)")
    print(latest.tail(5).to_string(float_format="%.2f"))


def main():
    df = load()
    print_residuals(df)
    print_dunks(df)


if __name__ == "__main__":
    main()
