"""How do ACTION_TYPE labels change across seasons? Counting only, no models.

Reads seasons 2015-16 through 2024-25 only.
"""

import pandas as pd

from evaluate import time_split
from features import load_modeling_table

SEASONS = [f"{y}-{str(y + 1)[-2:]}" for y in range(2015, 2025)]  # to 2024-25
VALIDATION_SEASONS = ["2022-23", "2023-24", "2024-25"]
WINDOW = 3
TOP_N = 25


def main():
    shots = load_modeling_table(35, seasons=SEASONS)
    season = shots["season"].astype(str)
    label = shots["ACTION_TYPE"].astype(str)  # str drops unused categories
    assert set(season) == set(SEASONS), "unexpected seasons loaded"

    # Percent of each season's shots carrying each label (columns sum to 100).
    share = pd.crosstab(label, season, normalize="columns") * 100
    top = pd.DataFrame({s: share[s].nlargest(TOP_N) for s in SEASONS})
    top = top.loc[top.mean(axis=1).fillna(0).sort_values(ascending=False).index]
    top = top.sort_values("2024-25", ascending=False, na_position="last")

    print(f"1. Top {TOP_N} ACTION_TYPE labels by share of shots (%). "
          f"'.' = not in that season's top {TOP_N}.")
    print(top.to_string(float_format="%.2f", na_rep="."))

    summary = pd.DataFrame({
        "distinct_labels": label.groupby(season).nunique(),
        f"top_{TOP_N}_share_pct": top.sum(),
    })
    print("\n2. Distinct labels per season")
    print(summary.to_string(float_format="%.2f"))

    print(f"\n3. Validation-season shots whose label never appears in the "
          f"{WINDOW} training seasons")
    rows, unseen_rows = [], []
    for valid in VALIDATION_SEASONS:
        train_idx, valid_idx = time_split(season, holdout=valid, window=WINDOW)
        unseen = ~label.iloc[valid_idx].isin(set(label.iloc[train_idx]))
        rows.append({"valid_season": valid,
                     "train_seasons": ", ".join(sorted(season.iloc[train_idx].unique())),
                     "shots": len(valid_idx),
                     "unseen_shots": int(unseen.sum()),
                     "unseen_pct": unseen.mean() * 100})
        for name, n in label.iloc[valid_idx][unseen].value_counts().items():
            unseen_rows.append({"valid_season": valid, "label": name, "shots": n})
    print(pd.DataFrame(rows).to_string(index=False, float_format="%.4f"))

    if unseen_rows:
        print("\nWhich labels were unseen")
        print(pd.DataFrame(unseen_rows).to_string(index=False))


if __name__ == "__main__":
    main()
