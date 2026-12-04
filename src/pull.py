"""Resumable pull of NBA shot-chart data, one parquet file per team per season.

Usage:
    python src/pull.py                    # completed seasons only; skips existing files
    python src/pull.py --refresh-current  # re-pull and overwrite the live season only
"""

import argparse
import sys
import time
from pathlib import Path

from nba_api.stats.endpoints import ShotChartDetail
from nba_api.stats.static import teams

# 2015-16 ... 2025-26. 2025-26 is the holdout season.
COMPLETED_SEASONS = [f"{y}-{str(y + 1)[-2:]}" for y in range(2015, 2026)]
# In progress and partial: never used for training or validation metrics.
CURRENT_SEASON = "2026-27"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "shots"

MAX_RETRIES = 3
RETRY_SLEEP = 5      # seconds between retries for one team
TEAM_SLEEP = 1.5     # seconds between teams (rate limiting)


def fetch_team_shots(team_id: int, season: str):
    """Download all regular-season FGA for one team. Returns a DataFrame."""
    resp = ShotChartDetail(
        team_id=team_id,
        player_id=0,  # 0 = all players on the team
        season_nullable=season,
        season_type_all_star="Regular Season",
        context_measure_simple="FGA",
        timeout=120,
    )
    df = resp.get_data_frames()[0]
    if df.empty:
        raise ValueError("API returned zero shots")
    return df


def save_atomic(df, out_path: Path):
    """Write to a temp file, then rename, so an interrupted run never leaves
    a half-written parquet that the skip check would mistake for finished."""
    tmp_path = out_path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp_path, index=False)
    tmp_path.replace(out_path)


def pull_season(season: str, all_teams: list, overwrite: bool, failures: list):
    out_dir = RAW_DIR / season
    out_dir.mkdir(parents=True, exist_ok=True)

    for team in all_teams:
        abbr = team["abbreviation"]
        out_path = out_dir / f"{team['id']}.parquet"

        if out_path.exists() and not overwrite:
            print(f"skip  {season} {abbr} (already saved)")
            continue

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                df = fetch_team_shots(team["id"], season)
                save_atomic(df, out_path)
                print(f"saved {season} {abbr}: {len(df)} shots")
                break
            except Exception as e:
                print(f"fail  {season} {abbr} attempt {attempt}/{MAX_RETRIES}: {e}")
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_SLEEP)
        else:
            failures.append((season, abbr))

        time.sleep(TEAM_SLEEP)


def main():
    parser = argparse.ArgumentParser(description="Pull NBA shot charts.")
    parser.add_argument(
        "--refresh-current",
        action="store_true",
        help=f"re-pull and overwrite {CURRENT_SEASON} (live season) only",
    )
    args = parser.parse_args()

    all_teams = teams.get_teams()
    failures = []

    if args.refresh_current:
        pull_season(CURRENT_SEASON, all_teams, overwrite=True, failures=failures)
    else:
        for season in COMPLETED_SEASONS:
            pull_season(season, all_teams, overwrite=False, failures=failures)

    if failures:
        print(f"\n{len(failures)} team-season(s) failed all {MAX_RETRIES} retries:")
        for season, abbr in failures:
            print(f"  {season} {abbr}")
        print("Rerun the same command to retry them.")
        sys.exit(1)
    print("\nDone. No failures.")


if __name__ == "__main__":
    main()
