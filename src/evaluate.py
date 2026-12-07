"""Evaluation helpers for shot-make probability models."""

import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import GroupKFold

HOLDOUT_SEASON = "2025-26"
LIVE_SEASON = "2026-27"  # partial: never used for training or metrics


def score_predictions(y_true, y_pred, y_train) -> dict:
    """Log loss and Brier score for the model and a league-average baseline.

    The baseline predicts the make rate of y_train for every shot. Pass the
    training outcomes so the baseline never sees the data being scored.

    Cross-validation caveat: when scoring oof_predictions with y_train equal
    to y_true, the league rate includes the rows being scored, so the baseline
    is slightly optimistic compared with the out-of-fold model.
    """
    baseline = np.full(len(y_true), np.mean(y_train))
    return {
        # labels=[0, 1] keeps log_loss working if y_true is all makes or misses.
        "log_loss": log_loss(y_true, y_pred, labels=[0, 1]),
        "brier": brier_score_loss(y_true, y_pred),
        "baseline_log_loss": log_loss(y_true, baseline, labels=[0, 1]),
        "baseline_brier": brier_score_loss(y_true, baseline),
    }


def calibration_table(y_true, y_pred, n_bins: int = 10) -> pd.DataFrame:
    """Mean predicted probability vs observed make rate per quantile bin.

    The default is deciles. Tied predictions share a bin, so heavily tied
    input can give fewer than n_bins rows.
    """
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_pred)})
    if df["p"].nunique() == 1:
        df["bin"] = 0  # qcut cannot cut a single repeated value
    else:
        df["bin"] = pd.qcut(df["p"], n_bins, labels=False, duplicates="drop")
    return (
        df.groupby("bin")
        .agg(
            mean_predicted=("p", "mean"),
            observed_rate=("y", "mean"),
            count=("y", "size"),
        )
        .reset_index(drop=True)
    )


def plot_calibration(table: pd.DataFrame, ax=None, label: str = "model"):
    """Plot a calibration_table against the perfect-calibration diagonal.

    Pass the returned axes back in as ax to overlay a second model.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    if not ax.get_lines():
        ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect")
    ax.plot(table["mean_predicted"], table["observed_rate"], "o-", label=label)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed make rate")
    ax.set_title("Calibration")
    ax.legend()
    return ax


def _rows(data, idx):
    """Select rows by position from a pandas object or a numpy array."""
    return data.iloc[idx] if hasattr(data, "iloc") else data[idx]


def oof_predictions(model, X, y, groups, n_splits: int = 5) -> np.ndarray:
    """Out-of-fold make probabilities, with folds grouped by `groups`.

    Pass GAME_ID as groups. The model needs fit and predict_proba, and y must
    be 0/1. Pass training seasons only (see time_split).
    """
    preds = np.empty(len(y))
    for train_idx, test_idx in GroupKFold(n_splits).split(X, y, groups):
        fold_model = clone(model, safe=False)  # fresh, unfitted copy
        fold_model.fit(_rows(X, train_idx), _rows(y, train_idx))
        # Column 1 of predict_proba is the probability of class 1 (a make).
        preds[test_idx] = fold_model.predict_proba(_rows(X, test_idx))[:, 1]
    return preds


def _is_season(label) -> bool:
    """True for labels like "2025-26" whose two years are consecutive."""
    match = isinstance(label, str) and re.fullmatch(r"(\d{4})-(\d{2})", label)
    return bool(match) and (int(match[1]) + 1) % 100 == int(match[2])


def time_split(seasons, holdout: str = HOLDOUT_SEASON, window: int = None):
    """Return (train_idx, test_idx) row positions for a season holdout.

    Train is every season before the holdout, or only the `window` seasons
    just before it. Later seasons are left out.
    """
    seasons = pd.Series(seasons)
    # Only "YYYY-YY" labels are guaranteed to sort correctly as strings.
    bad = [s for s in [*seasons.unique(), holdout] if not _is_season(s)]
    if bad:
        raise ValueError(
            f'unknown season label(s) {bad[:5]}: expected the form "2025-26"'
        )
    if holdout >= LIVE_SEASON:
        raise ValueError(f"{holdout} is the live season or later")

    is_train = seasons < holdout
    if window is not None:
        earlier = sorted(seasons[is_train].unique())
        if not 1 <= window <= len(earlier):
            raise ValueError(f"window must be 1 to {len(earlier)}, got {window}")
        is_train = seasons.isin(earlier[-window:])
    train_idx = np.flatnonzero(is_train)
    test_idx = np.flatnonzero(seasons == holdout)
    if len(test_idx) == 0:
        raise ValueError(f"no rows for holdout season {holdout}")
    if len(train_idx) == 0:
        raise ValueError(f"no seasons before {holdout} to train on")
    return train_idx, test_idx
