"""Per-season sanity check of the raw shot files in data/raw/shots/."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "shots"

FULL_SEASON_GAMES = 1230
# Shortened COVID seasons have their own expected game counts.
EXPECTED_GAMES = {"2019-20": 1059, "2020-21": 1080}
LIVE_SEASON = "2026-27"


def check_season(season_dir: Path) -> dict:
    season = season_dir.name
    files = sorted(season_dir.glob("*.parquet"))
    shots = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)

    games = shots.GAME_ID.nunique()
    dups = int(shots.duplicated(["GAME_ID", "GAME_EVENT_ID"]).sum())

    notes = []
    if season == LIVE_SEASON:
        notes.append("PARTIAL (live)")
    else:
        if len(files) != 30:
            notes.append(f"FLAG: {len(files)} files, want 30")
        expected = EXPECTED_GAMES.get(season, FULL_SEASON_GAMES)
        if games != expected:
            notes.append(f"FLAG: {games} games, want {expected}")
    if dups > 0:
        notes.append("FLAG: duplicate shots")

    return {
        "season": season,
        "files": len(files),
        "rows": len(shots),
        "games": games,
        "dup_shots": dups,
        "fg_pct": round(shots.SHOT_MADE_FLAG.mean(), 3),
        "notes": "; ".join(notes),
    }


def main():
    season_dirs = sorted(p for p in RAW_DIR.iterdir() if p.is_dir())
    if not season_dirs:
        print(f"No season folders found in {RAW_DIR}")
        return
    rows = [check_season(d) for d in season_dirs]
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
