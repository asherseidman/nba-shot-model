"""Empirical Bayes shrinkage for per-player shot-making ratings.

Model: a player's observed mean residual is their true skill plus noise with a
known sampling variance, and true skill is normal across players with mean mu
and variance tau2.
"""

import warnings

import numpy as np
import pandas as pd


def player_summary(shots, residual, value, p, player_id):
    """Per player: shot count, mean residual, sampling variance of that mean.

    `shots` has one row per shot; the other arguments are its column names.
    Each shot's variance is taken to be value^2 * p * (1 - p).
    """
    if shots[[residual, value, p, player_id]].isna().any().any():
        raise ValueError("shots has missing values in a required column")

    per_shot = pd.DataFrame(
        {
            "player": shots[player_id],
            "residual": shots[residual],
            "variance": shots[value] ** 2 * shots[p] * (1 - shots[p]),
        }
    )
    table = per_shot.groupby("player", observed=True).agg(
        n=("residual", "size"),
        mean=("residual", "mean"),
        variance_sum=("variance", "sum"),
    )
    table["sampling_var"] = table.pop("variance_sum") / table["n"] ** 2
    return table.rename_axis(player_id)


def estimate_tau2(mean, sampling_var):
    """DerSimonian-Laird estimate of the between-player variance, floored at 0."""
    mean = np.asarray(mean, dtype=float)
    sampling_var = np.asarray(sampling_var, dtype=float)
    if mean.size < 2:
        raise ValueError("need at least 2 players")
    if not np.isfinite(mean).all() or not (sampling_var > 0).all():
        raise ValueError("means must be finite and sampling variances positive")

    w = 1 / sampling_var
    weighted_mean = np.sum(w * mean) / w.sum()
    q = np.sum(w * (mean - weighted_mean) ** 2)
    # With no true spread, q is about (number of players - 1) from noise alone.
    excess = q - (mean.size - 1)
    return float(max(0.0, excess / (w.sum() - np.sum(w**2) / w.sum())))


def estimate_mu(mean, sampling_var, tau2, weights="random_effects"):
    """Population mean of skill: a weighted average of the players' means.

    weights: "random_effects" 1/(tau2 + sampling_var), "fixed" 1/sampling_var,
    or "unweighted" (every player counts equally).
    """
    mean = np.asarray(mean, dtype=float)
    sampling_var = np.asarray(sampling_var, dtype=float)
    if weights == "random_effects":
        w = 1 / (tau2 + sampling_var)
    elif weights == "fixed":
        w = 1 / sampling_var
    elif weights == "unweighted":
        w = np.ones_like(mean)
    else:
        raise ValueError(f"unknown weights: {weights!r}")
    return float(np.average(mean, weights=w))


def implied_reliability(sampling_var, tau2):
    """Per player: the share of rating variance that is skill, not noise.

    Its average over players equals split-half reliability only when sampling
    variances are equal; with unequal shot counts the average is higher.
    """
    return tau2 / (tau2 + np.asarray(sampling_var, dtype=float))


def shrink(mean, sampling_var, tau2, mu):
    """Posterior mean and sd of each player's skill, shrinking toward `mu`."""
    if tau2 == 0:
        warnings.warn(
            "tau2 is 0, so every posterior sd is 0. This means no detectable "
            "spread between players, not certainty about their skill.",
            UserWarning,
            stacklevel=2,
        )
    mean = np.asarray(mean, dtype=float)
    sampling_var = np.asarray(sampling_var, dtype=float)
    weight = implied_reliability(sampling_var, tau2)  # weight on the player's data
    return mu + weight * (mean - mu), np.sqrt(weight * sampling_var)


def split_half_reliability(mean_a, mean_b):
    """Correlation between two halves, and its Spearman-Brown correction.

    The two inputs must list the same players in the same order.
    """
    r = float(np.corrcoef(mean_a, mean_b)[0, 1])
    if not np.isfinite(r):
        raise ValueError("correlation is undefined (missing or constant values)")
    if r <= -1 + 1e-12:  # allow for floating-point rounding
        raise ValueError("Spearman-Brown correction is undefined at r <= -1")
    return r, 2 * r / (1 + r)
