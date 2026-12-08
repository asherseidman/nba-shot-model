"""Guards on the --final paths. Synthetic data only: no shot file is read."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import baseline
import check_location_break
import check_zero_location
import final_run
import ratings
import ratings_expected
import ratings_extra

HOLDOUT = "2025-26"
SCRIPTS = [check_location_break, check_zero_location, ratings_expected, ratings,
           ratings_extra]


class Stop(Exception):
    """Raised by the fake loaders so nothing runs past the load."""


def requested_seasons(monkeypatch, module, argv):
    """Run module.main(argv) and return the seasons it first asks the loader for."""
    seen = []

    def fake(*args, seasons=None, **kwargs):
        seen.append(list(seasons))
        raise Stop

    monkeypatch.setattr(module, "load_modeling_table", fake)
    with pytest.raises(Stop):
        module.main(argv)
    return seen[0]


def test_flag_is_off_unless_given_in_full():
    assert final_run.is_final([]) is False
    assert final_run.is_final(["--final"]) is True
    for bad in ["--fin", "--finall", "final"]:
        with pytest.raises(SystemExit):
            final_run.is_final([bad])


@pytest.mark.parametrize("module", SCRIPTS)
def test_default_season_lists_exclude_holdout(module):
    assert HOLDOUT not in module.SEASONS
    assert max(module.SEASONS) == "2024-25"


@pytest.mark.parametrize("module", [check_location_break, check_zero_location])
def test_diagnostics_load_holdout_only_with_final(monkeypatch, module):
    plain = requested_seasons(monkeypatch, module, [])
    final = requested_seasons(monkeypatch, module, ["--final"])
    assert plain == module.SEASONS
    assert final == plain + [HOLDOUT]


def test_expected_values_final_loads_only_holdout(monkeypatch, tmp_path):
    monkeypatch.setattr(ratings_expected, "FINAL_PATH", tmp_path / "new.parquet")
    assert requested_seasons(monkeypatch, ratings_expected, ["--final"]) == [HOLDOUT]


def test_expected_values_default_does_not_load_holdout(monkeypatch):
    assert HOLDOUT not in requested_seasons(monkeypatch, ratings_expected, [])


@pytest.mark.parametrize("module,attr", [(ratings_expected, "FINAL_PATH"),
                                         (ratings, "FINAL_RATINGS_PATH")])
def test_final_refuses_to_overwrite(monkeypatch, tmp_path, module, attr):
    path = tmp_path / "done.parquet"
    path.write_text("first run")
    monkeypatch.setattr(module, attr, path)
    with pytest.raises(SystemExit, match="already exists"):
        module.main(["--final"])
    assert path.read_text() == "first run"


def test_final_outputs_are_separate_files():
    assert ratings_expected.FINAL_PATH != ratings_expected.OUT_PATH
    assert ratings.FINAL_RATINGS_PATH != ratings.RATINGS_PATH


def test_wrong_seasons_in_a_saved_file_are_rejected():
    final_run.require_seasons(pd.DataFrame({"season": [HOLDOUT]}), [HOLDOUT])
    with pytest.raises(SystemExit):
        final_run.require_seasons(pd.DataFrame({"season": ["2024-25", HOLDOUT]}),
                                  [HOLDOUT])


def toy_ratings(seasons):
    return pd.DataFrame([{"PLAYER_ID": i, "season": s, "n": 400, "raw": 0.01 * i,
                          "shrunk": 0.005 * i} for s in seasons for i in range(3)])


def test_pairs_include_holdout_only_when_asked():
    table = toy_ratings(ratings.ALL_SEASONS)
    assert "2024-25" not in set(ratings.yearly_pairs(table, 300)["pair"])
    pairs = ratings.yearly_pairs(table, 300, ratings.ALL_SEASONS)
    assert pairs["pair"].nunique() == 8


def test_zero_location_table_keeps_the_holdout_row(capsys):
    seasons = check_zero_location.FINAL_SEASONS
    df = pd.DataFrame({"season": seasons, "made": 1, "distance": 0,
                       "at_origin": True, "group": "layup"})
    check_zero_location.print_origin_vs_zero_feet(df, seasons)
    assert HOLDOUT in capsys.readouterr().out


def test_recalibrate_rejects_shots_outside_the_listed_seasons():
    shots = pd.DataFrame({"season": ["2024-25"] * 4 + [HOLDOUT],
                          "SHOT_MADE_FLAG": [0, 1, 0, 1, 1]})
    with pytest.raises(AssertionError):
        ratings_expected.recalibrate(shots, np.array([0.3, 0.4, 0.5, 0.6, 0.5]),
                                     ["2024-25"])


def rows_including_holdout(seasons):
    """Fake shot rows: every expected season plus 2025-26."""
    seasons = list(seasons) + [HOLDOUT]
    return pd.DataFrame({
        "season": seasons, "GAME_ID": "1", "GAME_EVENT_ID": range(len(seasons)),
        "PLAYER_ID": 1, "TEAM_ID": 1, "HTM": "AAA", "SHOT_MADE_FLAG": 1,
        "SHOT_TYPE": "2PT Field Goal", "ACTION_TYPE": "Dunk Layup", "SHOT_DISTANCE": 12,
        "LOC_X": 0, "LOC_Y": 0})


@pytest.mark.parametrize("module", [check_location_break, check_zero_location,
                                    ratings_expected, ratings_extra])
def test_holdout_rows_without_final_raise(monkeypatch, module):
    monkeypatch.setattr(module, "load_modeling_table",
                        lambda *a, **k: rows_including_holdout(module.SEASONS))
    with pytest.raises(AssertionError, match="unexpected seasons"):
        module.main([])


def test_holdout_rows_in_saved_expectations_without_final_raise(monkeypatch):
    monkeypatch.setattr(ratings.pd, "read_parquet",
                        lambda *a, **k: rows_including_holdout(ratings.SEASONS))
    with pytest.raises(AssertionError, match="unexpected seasons"):
        ratings.main([])


@pytest.mark.parametrize("module", SCRIPTS)
def test_misspelled_flag_fails_in_every_script(module):
    for bad in ["--fin", "--finall"]:
        with pytest.raises(SystemExit):
            module.main([bad])


def test_baseline_rejects_misspelled_flag():
    assert baseline.parse_args(["--final"]).final is True
    for bad in ["--fin", "--finall"]:
        with pytest.raises(SystemExit):
            baseline.parse_args([bad])


def run_wrapper(tmp_path):
    """run_final.sh with echo standing in for Python, so nothing real runs."""
    script = Path(__file__).resolve().parent.parent / "src" / "run_final.sh"
    env = {**os.environ, "OUT_DIR": str(tmp_path), "PYTHON": "/bin/echo"}
    return subprocess.run(["sh", str(script), "demo"], env=env, capture_output=True)


def test_report_is_not_overwritten(tmp_path):
    assert run_wrapper(tmp_path).returncode == 0
    report = tmp_path / "demo.txt"
    assert "--final" in report.read_text()
    report.write_text("first run")
    assert run_wrapper(tmp_path).returncode != 0
    assert report.read_text() == "first run"


def test_ratings_final_rejects_unexpected_seasons(monkeypatch, tmp_path):
    monkeypatch.setattr(ratings, "FINAL_RATINGS_PATH", tmp_path / "new.parquet")
    monkeypatch.setattr(ratings.pd, "read_parquet", lambda *a, **k: pd.DataFrame(
        {"season": ["2024-25", HOLDOUT]}))
    with pytest.raises(SystemExit, match="expected seasons"):
        ratings.main(["--final"])


def test_ratings_extra_final_loads_only_holdout(monkeypatch):
    monkeypatch.setattr(ratings_extra.pd, "read_parquet",
                        lambda *a, **k: pd.DataFrame({"season": [HOLDOUT]}))
    assert requested_seasons(monkeypatch, ratings_extra, ["--final"]) == [HOLDOUT]


def test_baseline_final_split_and_its_printout():
    seasons = pd.Series(["2021-22", "2022-23", "2023-24", "2024-25", HOLDOUT])
    train, test = baseline.time_split(seasons, holdout=HOLDOUT, window=3)
    assert baseline.describe_split(seasons, train, test) == (
        "training seasons: 2022-23, 2023-24, 2024-25 | scored season: 2025-26")
