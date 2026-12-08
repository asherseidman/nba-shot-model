"""Write the small, shot-free files the app reads. Fits nothing.

Usage: python src/export_app_data.py
Rating columns are in points per shot, as stored; tau is in points per 100 shots.
"""

import re

import numpy as np
import pandas as pd

from features import PROJECT_ROOT, SHOTS_PATH
from make_figures import parse_tau

PROCESSED = PROJECT_ROOT / "data" / "processed"
REPORTS = PROJECT_ROOT / "reports"
OUT_DIR = PROJECT_ROOT / "app" / "data"
HOLDOUT = "2025-26"
MIN_SHOTS = 300
Z95 = 1.959964
# stored name -> public name; nothing outside this list (plus names) is written
RENAME = {"PLAYER_ID": "PLAYER_ID", "season": "season", "n": "shots", "raw": "raw_mean",
          "shrunk": "posterior_mean", "post_sd": "posterior_sd", "mu": "mu_hat"}
COLUMNS = ["PLAYER_ID", "PLAYER_NAME", "season", "shots", "raw_mean", "posterior_mean",
           "posterior_sd", "mu_hat", "ci_low", "ci_high"]


def load_qualifiers() -> pd.DataFrame:
    frames = [pd.read_parquet(PROCESSED / name, columns=list(RENAME) + ["tau2"])
              for name in ["ratings.parquet", f"ratings_{HOLDOUT}.parquet"]]
    ratings = pd.concat(frames, ignore_index=True)
    return ratings[ratings["n"] >= MIN_SHOTS].reset_index(drop=True)


def one_name_each(pairs: pd.DataFrame, ids) -> pd.Series:
    """PLAYER_ID -> PLAYER_NAME; stop if an ID has several names or none."""
    pairs = pairs[pairs["PLAYER_ID"].isin(ids)].astype({"PLAYER_NAME": str})
    pairs = pairs.drop_duplicates()
    several = pairs.loc[pairs["PLAYER_ID"].duplicated(), "PLAYER_ID"].unique()
    if len(several):
        raise SystemExit(f"PLAYER_IDs with more than one name: {sorted(several)}")
    missing = set(ids) - set(pairs["PLAYER_ID"])
    if missing:
        raise SystemExit(f"PLAYER_IDs with no name: {sorted(missing)}")
    return pairs.set_index("PLAYER_ID")["PLAYER_NAME"]


def public_table(qualifiers, names) -> pd.DataFrame:
    out = qualifiers.rename(columns=RENAME)
    out["PLAYER_NAME"] = out["PLAYER_ID"].map(names)
    out["ci_low"] = out["posterior_mean"] - Z95 * out["posterior_sd"]
    out["ci_high"] = out["posterior_mean"] + Z95 * out["posterior_sd"]
    return out[COLUMNS].sort_values(["season", "PLAYER_ID"]).reset_index(drop=True)


def report_counts() -> dict:
    """Qualifiers per season as printed in the saved reports."""
    earlier = (REPORTS / "ratings_expected_run2.txt").read_text()
    block = earlier.split("Fold comparisons for qualifying players", 1)[1].split("\n\n")[0]
    counts = {season: int(n) for season, n in
              re.findall(r"^(\d{4}-\d{2})\s+\d+\s+(\d+)\s", block, flags=re.M)}
    final = (REPORTS / f"final_{HOLDOUT}" / "ratings.txt").read_text()
    counts[HOLDOUT] = int(re.search(rf"^{HOLDOUT}: (\d+) qualifiers", final,
                                    flags=re.M).group(1))
    return counts


def verify(table_path, tau_path, qualifiers):
    """Check the files on disk against the source ratings and reports."""
    written = pd.read_parquet(table_path)
    assert list(written.columns) == COLUMNS, "unexpected columns"
    source = qualifiers.rename(columns=RENAME)
    both = written.merge(source, on=["PLAYER_ID", "season"], suffixes=("", "_src"),
                         validate="one_to_one")
    assert len(both) == len(written) == len(source), "rows do not match the source"
    for column in ["shots", "raw_mean", "posterior_mean", "posterior_sd", "mu_hat"]:
        assert np.array_equal(both[column], both[f"{column}_src"]), f"{column} differs"
    half = Z95 * both["posterior_sd_src"]
    assert np.allclose(both["ci_low"], both["posterior_mean_src"] - half, rtol=0, atol=1e-12)
    assert np.allclose(both["ci_high"], both["posterior_mean_src"] + half, rtol=0, atol=1e-12)
    assert not written.isna().any().any(), "missing values"

    counts = written["season"].value_counts().to_dict()
    assert counts == report_counts(), f"row counts {counts} != reports {report_counts()}"

    tau = pd.read_csv(tau_path, dtype=str).set_index("season")
    assert sorted(tau.index) == sorted(counts), "tau seasons differ"
    for season, tau2 in source.groupby("season")["tau2"].first().items():
        assert f"{np.sqrt(tau2) * 100:.3f}" == tau.loc[season, "tau"], f"tau {season}"


def main():
    qualifiers = load_qualifiers()
    pairs = pd.read_parquet(SHOTS_PATH, columns=["PLAYER_ID", "PLAYER_NAME"])
    names = one_name_each(pairs, qualifiers["PLAYER_ID"].unique())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table_path = OUT_DIR / "ratings_public.parquet"
    tau_path = OUT_DIR / "tau_by_season.csv"
    public_table(qualifiers, names).to_parquet(table_path, index=False)
    report = (REPORTS / f"final_{HOLDOUT}" / "ratings.txt").read_text()
    parse_tau(report).rename(columns={"estimate": "tau"}).to_csv(tau_path)

    verify(table_path, tau_path, qualifiers)
    print("all checks passed\n\nrows per season")
    print(pd.read_parquet(table_path)["season"].value_counts().sort_index().to_string())
    for path in [table_path, tau_path]:
        print(f"{path.relative_to(PROJECT_ROOT)}: {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
