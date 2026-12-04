import pandas as pd
from pathlib import Path

files = sorted(Path("data/raw/shots/2023-24").glob("*.parquet"))
shots = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)

print("team files:", len(files), "(want 30)")
print("rows:", len(shots))
print("games:", shots.GAME_ID.nunique(), "(regular season is 1,230)")
print("players:", shots.PLAYER_ID.nunique())
print("duplicate shots:", shots.duplicated(["GAME_ID", "GAME_EVENT_ID"]).sum(), "(want 0)")
print("nulls in key columns:")
print(shots[["LOC_X", "LOC_Y", "SHOT_DISTANCE", "SHOT_TYPE", "ACTION_TYPE", "SHOT_MADE_FLAG"]].isna().sum())
print("overall FG%:", round(shots.SHOT_MADE_FLAG.mean(), 3), "(expect about 0.47)")
print(shots.groupby("SHOT_TYPE").SHOT_MADE_FLAG.agg(["size", "mean"]))