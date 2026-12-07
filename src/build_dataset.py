"""Combine raw shot files into one modeling table and log what was excluded.

Outputs (data/processed/):
    shots.parquet           kept shots, with a `season` column
    excluded_shots.parquet  dropped shots, with an `exclusion_reason` column
"""

from pathlib import Path

import pandas as pd

from pull import COMPLETED_SEASONS  # live season is deliberately not included

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "shots"
OUT_DIR = PROJECT_ROOT / "data" / "processed"

LOCATION_COLS = ["LOC_X", "LOC_Y", "SHOT_DISTANCE", "SHOT_ZONE_BASIC"]
LONG_SHOT_FEET = 35


def load_raw() -> pd.DataFrame:
    frames = []
    for season in COMPLETED_SEASONS:
        files = sorted((RAW_DIR / season).glob("*.parquet"))
        if len(files) != 30:
            raise SystemExit(f"{season}: found {len(files)} files, want 30. Run pull.py.")
        df = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
        df["season"] = season
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def exclusion_reason(shots: pd.DataFrame) -> pd.Series:
    """Reason each shot is dropped, or missing (NA) if it is kept.

    Uses shot attributes only, so every season is treated the same way.
    Each row gets at most one reason: missing_location takes precedence.
    """
    reason = pd.Series(pd.NA, index=shots.index, dtype="string")
    reason[shots["SHOT_ZONE_BASIC"] == "Backcourt"] = "backcourt_zone"
    # Assigned last so it overwrites backcourt_zone when both apply.
    reason[shots[LOCATION_COLS].isna().any(axis=1)] = "missing_location"
    return reason


def check_unique_shots(kept: pd.DataFrame):
    """Stop the build if any shot appears more than once, across all seasons."""
    dups = kept.duplicated(["GAME_ID", "GAME_EVENT_ID"], keep=False)
    if dups.any():
        print(kept.loc[dups, ["season", "GAME_ID", "GAME_EVENT_ID", "PLAYER_NAME"]].head(10))
        raise SystemExit(f"FAILED: {dups.sum()} rows share a (GAME_ID, GAME_EVENT_ID). "
                         "Nothing was written.")


def to_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Store repeated text as category codes to save memory."""
    text_cols = df.select_dtypes(include=["object", "string"]).columns
    return df.astype({col: "category" for col in text_cols})


def long_shot_report(shots: pd.DataFrame) -> pd.DataFrame:
    """Shots beyond LONG_SHOT_FEET per season, split by zone (before filtering)."""
    long = shots["SHOT_DISTANCE"] > LONG_SHOT_FEET
    backcourt = shots["SHOT_ZONE_BASIC"] == "Backcourt"
    flags = pd.DataFrame({
        "season": shots["season"],
        "over_35ft": long,
        "in_backcourt_zone": long & backcourt,
        "outside_backcourt_zone": long & ~backcourt,
    })
    table = flags.groupby("season").sum()
    table["pct_of_all_shots"] = (flags.groupby("season")["over_35ft"].mean() * 100).round(3)
    return table


def main():
    shots = load_raw()

    print(f"Shots over {LONG_SHOT_FEET} ft, before filtering:")
    print(long_shot_report(shots).to_string(), "\n")

    reason = exclusion_reason(shots)
    kept = shots[reason.isna()]
    excluded = shots[reason.notna()].assign(exclusion_reason=reason[reason.notna()])
    assert len(kept) + len(excluded) == len(shots)
    check_unique_shots(kept)

    print("Rows dropped per season and reason:")
    dropped = pd.crosstab(excluded["season"], excluded["exclusion_reason"],
                          margins=True, margins_name="total")
    print(dropped.to_string(), "\n")

    kept = to_categories(kept)
    excluded = to_categories(excluded)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    kept.to_parquet(OUT_DIR / "shots.parquet", index=False)
    excluded.to_parquet(OUT_DIR / "excluded_shots.parquet", index=False)

    print(f"raw rows:      {len(shots):,}")
    print(f"kept rows:     {len(kept):,}")
    print(f"excluded rows: {len(excluded):,}")
    for name, df in [("kept", kept), ("excluded", excluded)]:
        mb = df.memory_usage(deep=True).sum() / 1e6
        print(f"memory usage ({name}): {mb:,.1f} MB")


if __name__ == "__main__":
    main()
