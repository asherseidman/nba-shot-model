import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

import data_loading as dl  # noqa: E402

ALLOWED = ["PLAYER_ID", "PLAYER_NAME", "season", "shots", "raw_mean", "posterior_mean",
           "posterior_sd", "mu_hat", "ci_low", "ci_high"]


def toy():
    names = ["Zed Young", "Luka Dončić", "Al Able"]
    return pd.DataFrame({
        "season": "S1", "PLAYER_NAME": names, "name_key": [dl.plain(n) for n in names],
        "shots": [300, 1200, 400], "posterior_mean": [5.0, 1.0, -2.0],
        "ci_low": [1.0, -3.0, -6.0], "ci_high": [9.0, 5.0, 2.0],
        "vs_typical": [3.0, -1.0, -4.0]})


def test_public_file_has_exactly_the_allowed_columns():
    assert list(pd.read_parquet(dl.RATINGS_PATH).columns) == ALLOWED


def test_player_id_is_unique_within_each_season():
    ratings = pd.read_parquet(dl.RATINGS_PATH)
    assert not ratings.duplicated(["season", "PLAYER_ID"]).any()


def test_each_player_id_has_one_name():
    ratings = pd.read_parquet(dl.RATINGS_PATH)
    assert (ratings.groupby("PLAYER_ID")["PLAYER_NAME"].nunique() == 1).all()


def test_extra_column_is_refused(tmp_path):
    path = tmp_path / "ratings.parquet"
    pd.read_parquet(dl.RATINGS_PATH).assign(LOC_X=0).to_parquet(path)
    with pytest.raises(ValueError, match="unexpected columns"):
        dl.load_ratings(path)


def test_ratings_are_shown_per_100_shots():
    stored, shown = pd.read_parquet(dl.RATINGS_PATH), dl.load_ratings()
    for column in dl.PER_SHOT:
        assert np.allclose(shown[column], 100 * stored[column])
    assert np.allclose(shown["vs_typical"], 100 * (stored["posterior_mean"] - stored["mu_hat"]))


def test_intervals_surround_the_mean_at_95_percent():
    ratings = dl.load_ratings()
    assert (ratings["ci_low"] < ratings["posterior_mean"]).all()
    assert (ratings["posterior_mean"] < ratings["ci_high"]).all()
    assert dl.interval_level(ratings) == 95


def test_tau_covers_the_same_seasons_as_the_ratings():
    assert sorted(dl.load_tau()["season"]) == sorted(dl.load_ratings()["season"].unique())


def test_default_sort_is_by_name_and_the_limit_comes_after_sorting():
    rows, matches = dl.select_players(toy(), "S1", rows=2)
    assert list(rows["PLAYER_NAME"]) == ["Al Able", "Luka Dončić"] and matches == 3
    rows, _ = dl.select_players(toy(), "S1", sort="Rating, high to low", rows=1)
    assert list(rows["PLAYER_NAME"]) == ["Zed Young"]


def test_search_ignores_case_and_accents():
    rows, matches = dl.select_players(toy(), "S1", search=" DONCIC ")
    assert list(rows["PLAYER_NAME"]) == ["Luka Dončić"] and matches == 1


def test_table_has_an_interval_and_no_rank():
    table = dl.display_table(toy(), "PLAYER_NAME", 95)
    assert list(table.columns) == ["Player", "In-scope shots", "Posterior mean",
                                   "95% interval", "vs typical qualifier"]
    assert table.iloc[1].tolist() == ["Luka Dončić", "1,200", "+1.0", "-3.0 to +5.0", "-1.0"]


def test_readme_has_what_the_method_page_needs():
    readme = dl.readme_text()
    assert "defender distance" in dl.readme_section(readme, "Limitations")
    assert dl.readme_section(readme, "What is measured")
    assert "tau" in dl.readme_bullet(readme, "Spread between players")
    assert "year-over-year" in dl.readme_bullet(readme, "Persistence")


def test_readme_lists_every_committed_figure():
    listed = {path for _, path, _ in dl.readme_figures(dl.readme_text())}
    assert listed == set((dl.ROOT / "reports" / "figures").glob("*.png"))


@pytest.mark.parametrize("read", [dl.readme_section, dl.readme_bullet])
def test_missing_readme_text_is_an_error(read):
    with pytest.raises(ValueError, match="README.md"):
        read("# empty\n", "Limitations")
