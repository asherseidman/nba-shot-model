"""Resumable pull of NBA shot-chart data, one parquet file per team per season."""

import time
from pathlib import Path

from nba_api.stats.endpoints import ShotChartDetail
from nba_api.stats.static import teams

SEASONS = ["2023-24"]

RAW_DIR = Path("data/raw/shots")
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
    return resp.get_data_frames()[0]


def main():
    all_teams = teams.get_teams()
    for season in SEASONS:
        out_dir = RAW_DIR / season
        out_dir.mkdir(parents=True, exist_ok=True)

        for team in all_teams:
            team_id = team["id"]
            out_path = out_dir / f"{team_id}.parquet"

            if out_path.exists():
                print(f"skip  {season} {team['abbreviation']} (already saved)")
                continue

            for attempt in range(1, MAX_RETRIES + 1):
                try:
                    df = fetch_team_shots(team_id, season)
                    df.to_parquet(out_path, index=False)
                    print(f"saved {season} {team['abbreviation']}: {len(df)} shots")
                    break
                except Exception as e:
                    print(f"fail  {season} {team['abbreviation']} "
                          f"attempt {attempt}/{MAX_RETRIES}: {e}")
                    if attempt < MAX_RETRIES:
                        time.sleep(RETRY_SLEEP)
            else:
                print(f"GAVE UP on {season} {team['abbreviation']}; rerun to retry")

            time.sleep(TEAM_SLEEP)


if __name__ == "__main__":
    main()
