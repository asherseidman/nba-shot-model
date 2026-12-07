"""Tests for src/evaluate.py. All data is synthetic."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw off-screen so tests never open a window

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import baseline
import evaluate


def test_score_predictions_matches_hand_computation():
    scores = evaluate.score_predictions(
        y_true=[1, 0], y_pred=[0.8, 0.4], y_train=[1, 0, 0, 0]
    )

    assert scores["log_loss"] == pytest.approx(-(np.log(0.8) + np.log(0.6)) / 2)
    assert scores["brier"] == pytest.approx((0.2**2 + 0.4**2) / 2)
    # Baseline predicts the training make rate (0.25) for every shot.
    assert scores["baseline_log_loss"] == pytest.approx(
        -(np.log(0.25) + np.log(0.75)) / 2
    )
    assert scores["baseline_brier"] == pytest.approx((0.75**2 + 0.25**2) / 2)


def test_score_predictions_handles_all_makes():
    scores = evaluate.score_predictions([1, 1], [0.5, 0.5], y_train=[1, 0])

    assert scores["log_loss"] == pytest.approx(np.log(2))


def test_calibration_table_bins_into_deciles():
    y_pred = np.arange(100) / 100  # 0.00 ... 0.99
    y_true = (y_pred >= 0.5).astype(int)
    shuffle = np.random.default_rng(0).permutation(100)

    table = evaluate.calibration_table(y_true[shuffle], y_pred[shuffle])

    assert list(table["count"]) == [10] * 10
    assert table["mean_predicted"].iloc[0] == pytest.approx(0.045)
    assert table["mean_predicted"].iloc[-1] == pytest.approx(0.945)
    assert list(table["observed_rate"]) == [0] * 5 + [1] * 5


def test_calibration_table_keeps_tied_predictions_together():
    y_pred = [0.3] * 80 + [0.6] * 20
    y_true = [0] * 100

    table = evaluate.calibration_table(y_true, y_pred)

    assert table["count"].sum() == 100
    assert table["mean_predicted"].is_unique


def test_calibration_table_with_one_distinct_prediction():
    table = evaluate.calibration_table([1, 0, 0, 0], [0.45] * 4)

    assert len(table) == 1
    assert table["observed_rate"].iloc[0] == pytest.approx(0.25)


def test_plot_calibration_draws_model_and_diagonal():
    table = evaluate.calibration_table([0, 1, 0, 1], [0.1, 0.4, 0.6, 0.9])

    ax = evaluate.plot_calibration(table, label="logistic")

    diagonal, model = ax.get_lines()
    assert list(diagonal.get_xdata()) == [0, 1]
    assert list(model.get_xdata()) == list(table["mean_predicted"])
    assert list(model.get_ydata()) == list(table["observed_rate"])
    assert model.get_label() == "logistic"
    plt.close(ax.figure)


class UnseenGameSpy(BaseEstimator):
    """Predicts 1.0 for a row whose game was in training, else the game id/100."""

    def fit(self, X, y):
        self.seen_ = set(X["game"])
        return self

    def predict_proba(self, X):
        p = np.array([1.0 if g in self.seen_ else g / 100 for g in X["game"]])
        return np.column_stack([1 - p, p])


def test_oof_predictions_never_trains_on_the_predicted_game():
    games = np.repeat(np.arange(10), 5)
    np.random.default_rng(0).shuffle(games)
    X = pd.DataFrame({"game": games}, index=np.arange(50) + 1000)
    y = pd.Series(np.arange(50) % 2, index=X.index)
    model = UnseenGameSpy()

    preds = evaluate.oof_predictions(model, X, y, groups=X["game"])

    # Row order is preserved and no game leaked into its own training fold.
    np.testing.assert_allclose(preds, games / 100)
    assert not hasattr(model, "seen_")  # the caller's model stays unfitted


def test_oof_predictions_works_with_logistic_regression_and_arrays():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 2))
    y = (X[:, 0] + rng.normal(size=500) > 0).astype(int)
    groups = np.repeat(np.arange(50), 10)

    preds = evaluate.oof_predictions(LogisticRegression(), X, y, groups)

    assert preds.shape == (500,)
    assert preds[y == 1].mean() > preds[y == 0].mean() + 0.2


SEASONS = pd.Series(
    ["2025-26", "2023-24", "2026-27", "2024-25", "2025-26"],
    index=[10, 11, 12, 13, 14],
)


def test_time_split_defaults_to_2025_26_and_drops_later_seasons():
    train_idx, test_idx = evaluate.time_split(SEASONS)

    # Positions, not index labels. The live 2026-27 row (2) is in neither.
    assert list(train_idx) == [1, 3]
    assert list(test_idx) == [0, 4]


def test_time_split_default_holdout_guarantees():
    # Every season from 2015-16 through the live 2026-27, in shuffled order.
    labels = [f"{year}-{(year + 1) % 100:02d}" for year in range(2015, 2027)]
    seasons = np.random.default_rng(0).permutation(np.repeat(labels, 20))

    train_idx, test_idx = evaluate.time_split(seasons)

    assert all(s < "2025-26" for s in seasons[train_idx])
    assert set(seasons[train_idx]) == set(labels[:-2])
    assert set(seasons[test_idx]) == {"2025-26"}
    assert set(train_idx).isdisjoint(test_idx)
    assert "2026-27" not in seasons[np.concatenate([train_idx, test_idx])]


@pytest.mark.parametrize("bad", ["Unknown", "2025", "2025/26", "2025-27"])
def test_time_split_names_an_unknown_season_label(bad):
    with pytest.raises(ValueError, match=f"unknown season label.*{bad}"):
        evaluate.time_split(["2024-25", bad, "2025-26"])
    with pytest.raises(ValueError, match=f"unknown season label.*{bad}"):
        evaluate.time_split(["2024-25", "2025-26"], holdout=bad)


def test_time_split_accepts_an_earlier_holdout():
    train_idx, test_idx = evaluate.time_split(SEASONS, holdout="2024-25")

    assert list(train_idx) == [1]
    assert list(test_idx) == [3]


def test_time_split_validation_season_never_touches_2025_26():
    labels = [f"{year}-{(year + 1) % 100:02d}" for year in range(2015, 2027)]
    seasons = np.random.default_rng(0).permutation(np.repeat(labels, 20))

    train_idx, test_idx = evaluate.time_split(seasons, holdout="2024-25")

    assert set(seasons[train_idx]) == set(labels[:-3])  # 2015-16 ... 2023-24
    assert set(seasons[test_idx]) == {"2024-25"}
    used = seasons[np.concatenate([train_idx, test_idx])]
    assert "2025-26" not in used
    assert "2026-27" not in used


@pytest.mark.parametrize(
    "holdout, expected_train",
    [
        ("2024-25", {"2021-22", "2022-23", "2023-24"}),
        ("2025-26", {"2022-23", "2023-24", "2024-25"}),
    ],
)
def test_time_split_window_keeps_only_the_seasons_just_before(holdout, expected_train):
    labels = [f"{year}-{(year + 1) % 100:02d}" for year in range(2015, 2027)]
    seasons = np.random.default_rng(0).permutation(np.repeat(labels, 20))

    train_idx, test_idx = evaluate.time_split(seasons, holdout=holdout, window=3)

    assert set(seasons[train_idx]) == expected_train
    assert set(seasons[test_idx]) == {holdout}


@pytest.mark.parametrize("window", [0, -1, 3])
def test_time_split_rejects_a_window_it_cannot_fill(window):
    with pytest.raises(ValueError, match="window must be"):
        evaluate.time_split(["2022-23", "2023-24", "2024-25"],
                            holdout="2024-25", window=window)


def test_baseline_defaults_to_window_3_and_validation():
    args = baseline.parse_args([])

    assert args.window == 3
    assert not args.final


@pytest.mark.parametrize(
    "seasons, holdout, message",
    [
        (["2023-24"], "2025-26", "no rows for holdout"),
        (["2025-26"], "2025-26", "no seasons before"),
        (["2024-25", "2026-27"], "2026-27", "live season"),
        (["2024-25", None, "2025-26"], "2025-26", "unknown season label"),
    ],
)
def test_time_split_rejects_bad_input(seasons, holdout, message):
    with pytest.raises(ValueError, match=message):
        evaluate.time_split(seasons, holdout)
