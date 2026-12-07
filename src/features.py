"""Load the modeling table and turn shots into model features."""

from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import LIVE_SEASON

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SHOTS_PATH = PROJECT_ROOT / "data" / "processed" / "shots.parquet"


def load_modeling_table(max_shot_distance=35, seasons=None) -> pd.DataFrame:
    """Completed-season shots, optionally capped at max_shot_distance feet.

    The cap applies identically to every season. None means no cap.
    If seasons is given, only those seasons are read from disk.
    The live season is never returned.
    """
    filters = None if seasons is None else [("season", "in", list(seasons))]
    shots = pd.read_parquet(SHOTS_PATH, filters=filters)
    shots = shots[shots["season"].astype(str) < LIVE_SEASON]
    if max_shot_distance is not None:
        shots = shots[shots["SHOT_DISTANCE"] <= max_shot_distance]
    return shots.reset_index(drop=True)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Location and shot-value features only: no IDs, season, or ACTION_TYPE."""
    abs_x = df["LOC_X"].abs()  # fold left and right sides together
    return pd.DataFrame({
        "SHOT_DISTANCE": df["SHOT_DISTANCE"],
        "abs_loc_x": abs_x,
        "LOC_Y": df["LOC_Y"],
        "is_three": df["SHOT_TYPE"].astype(str).str.startswith("3PT").astype(int),
        # 0 = straight on, pi/2 = level with the hoop, above pi/2 = behind it
        "shot_angle": np.arctan2(abs_x, df["LOC_Y"]),
    }, index=df.index)
