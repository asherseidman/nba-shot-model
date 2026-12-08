"""Tests for reading report tables and the mismatch stop. No data files are read."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import make_figures

SAMPLE = """tau (points per 100 shots), player bootstrap, 2,000 resamples
             estimate  ci_low  ci_high
tau 2017-18     6.999   5.562    8.185
tau 2025-26     6.977   5.650    8.083
tau pooled      6.719   5.994    7.368

tau^2 x1e4 | all 8 pairs | >=300              44.744  35.618   54.012
"""


def test_tau_table_keeps_seasons_only_as_printed():
    tau = make_figures.parse_tau(SAMPLE)
    assert list(tau.index) == ["2017-18", "2025-26"]  # not pooled, not tau^2
    assert list(tau.loc["2025-26"]) == ["6.977", "5.650", "8.083"]


def test_tau_table_in_the_committed_final_report():
    tau = make_figures.parse_tau((make_figures.FINAL / "ratings.txt").read_text())
    assert list(tau.index) == make_figures.SEASONS
    t = tau.astype(float)
    assert ((t["ci_low"] < t["estimate"]) & (t["estimate"] < t["ci_high"])).all()


def test_missing_tau_table_stops():
    with pytest.raises(SystemExit):
        make_figures.parse_tau("nothing here")


def test_check_stops_only_beyond_printed_precision():
    make_figures.check("ok", 6.9774, "6.977", 3)
    make_figures.check("ok", -0.1401, "-0.14", 2)
    for value, printed in [(6.9776, "6.977"), (0.14, "-0.14")]:
        with pytest.raises(SystemExit, match="MISMATCH"):
            make_figures.check("bad", value, printed, len(printed.split(".")[1]))
