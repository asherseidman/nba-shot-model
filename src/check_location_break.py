"""Describe how shot-location fields vary by season. No models.

Reads seasons 2015-16 through 2024-25; --final adds 2025-26.
"""

import numpy as np
import pandas as pd

from evaluate import HOLDOUT_SEASON
from features import load_modeling_table
from final_run import is_final

SEASONS = [f"{y}-{str(y + 1)[-2:]}" for y in range(2015, 2025)]  # to 2024-25
FINAL_SEASONS = SEASONS + [HOLDOUT_SEASON]


def main(argv=None):
    seasons = FINAL_SEASONS if is_final(argv) else SEASONS
    shots = load_modeling_table(max_shot_distance=None, seasons=seasons)
    season = shots["season"].astype(str)
    label = shots["ACTION_TYPE"].astype(str)
    dist, x, y = shots["SHOT_DISTANCE"], shots["LOC_X"], shots["LOC_Y"]
    assert set(season) == set(seasons), "unexpected seasons loaded"

    dunk = label.str.contains("Dunk")
    dunks = pd.DataFrame({
        "0 ft": dist[dunk] == 0,
        "1 ft": dist[dunk] == 1,
        "2 ft": dist[dunk] == 2,
        "3+ ft": dist[dunk] >= 3,
    }).groupby(season[dunk]).mean() * 100
    dunks.insert(0, "dunks", season[dunk].value_counts())
    dunks["mean LOC_Y"] = y[dunk].groupby(season[dunk]).mean()
    dunks["std LOC_Y"] = y[dunk].groupby(season[dunk]).std()
    print("a. Dunk labels: share by SHOT_DISTANCE (%), LOC_Y in tenths of feet")
    print(dunks.to_string(float_format="%.2f"))

    origin = pd.DataFrame({
        "SHOT_DISTANCE == 0": dist == 0,
        "LOC_X == 0 and LOC_Y == 0": (x == 0) & (y == 0),
    }).groupby(season).mean() * 100
    origin.insert(0, "shots", season.value_counts())
    print("\nb. All shots (%)")
    print(origin.to_string(float_format="%.2f"))

    diff = dist - np.hypot(x, y) / 10  # recorded minus recomputed, in feet
    match = pd.DataFrame({
        "mean diff (ft)": diff.groupby(season).mean(),
        "mean abs diff (ft)": diff.abs().groupby(season).mean(),
        "% differing > 1 ft": (diff.abs() > 1).groupby(season).mean() * 100,
    })
    print("\nc. SHOT_DISTANCE minus distance recomputed from LOC_X, LOC_Y")
    print(match.to_string(float_format="%.3f"))

    layup = label.str.contains("Layup")
    top = label[layup].value_counts().head(10).index  # pooled over all seasons
    keep = label.isin(top)
    means = dist[keep].groupby([label[keep], season[keep]]).mean().unstack().loc[top]
    print("\nd. Mean SHOT_DISTANCE (ft), 10 most common Layup labels")
    print(means.to_string(float_format="%.2f", na_rep="."))


if __name__ == "__main__":
    main()
