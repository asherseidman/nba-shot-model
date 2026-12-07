"""Tests for src/shrinkage.py. All data is synthetic.

Stochastic tests repeat a simulation many times. Where a test compares an
average with a target, the tolerance is Z Monte Carlo standard errors.
"""

import sys
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import shrinkage

SEED = 0
Z = 4
REPS = 300


def simulate_shots(rng, skill, counts):
    """One row per shot. `skill` is in points per shot above expectation."""
    player = np.repeat(np.arange(len(skill)), counts)
    value = np.where(rng.random(player.size) < 0.4, 3, 2)
    u = rng.random(player.size)
    p = np.where(value == 3, 0.30 + 0.10 * u, 0.35 + 0.15 * u)
    # Raising the make probability by skill/value adds `skill` expected points.
    made = rng.random(player.size) < p + skill[player] / value
    return pd.DataFrame(
        {"who": player, "pts": value, "xp": p, "resid": value * (made - p)}
    )


def summarize(shots):
    return shrinkage.player_summary(
        shots, residual="resid", value="pts", p="xp", player_id="who"
    )


@lru_cache(maxsize=None)
def replications(tau, mu=0.0, players=150):
    """REPS simulated seasons: (true skill, player summary, tau2 estimate)."""
    out = []
    for rep in range(REPS):
        rng = np.random.default_rng([SEED, players, rep])
        skill = rng.normal(mu, tau, players)
        table = summarize(simulate_shots(rng, skill, rng.integers(150, 1501, players)))
        tau2 = shrinkage.estimate_tau2(table["mean"], table["sampling_var"])
        out.append((skill, table, tau2))
    return out


def quiet_shrink(table, tau2, mu):
    """shrink() without the tau2 == 0 warning, which has its own test."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return shrinkage.shrink(table["mean"], table["sampling_var"], tau2, mu)


def mc_se(x):
    return np.std(x, ddof=1) / np.sqrt(len(x))


# --- exact checks -----------------------------------------------------------


def test_player_summary_matches_hand_computation():
    shots = pd.DataFrame(
        {
            "name": pd.Categorical(["a", "a", "b"], categories=["a", "b", "unused"]),
            "r": [1.0, -0.5, 2.0],
            "v": [2, 3, 3],
            "prob": [0.5, 0.4, 0.2],
        }
    )

    table = shrinkage.player_summary(
        shots, residual="r", value="v", p="prob", player_id="name"
    )

    assert list(table.index) == ["a", "b"]
    assert list(table["n"]) == [2, 1]
    assert list(table["mean"]) == pytest.approx([0.25, 2.0])
    assert list(table["sampling_var"]) == pytest.approx(
        [(4 * 0.25 + 9 * 0.24) / 4, 9 * 0.16]
    )


@pytest.mark.parametrize("column", ["who", "pts", "xp", "resid"])
def test_player_summary_rejects_missing_values(column):
    shots = pd.DataFrame(
        {"who": [1.0, 1.0], "pts": [2.0, 3.0], "xp": [0.5, 0.4], "resid": [1.0, -1.2]}
    )
    shots.loc[0, column] = np.nan

    with pytest.raises(ValueError, match="missing"):
        summarize(shots)


def test_estimate_tau2_matches_hand_computation():
    # w = 2 each, Q = 4, k - 1 = 1, denominator = 4 - 8/4 = 2.
    assert shrinkage.estimate_tau2([-1, 1], [0.5, 0.5]) == pytest.approx(1.5)
    assert shrinkage.estimate_tau2([0.3, 0.3], [0.5, 0.5]) == 0


@pytest.mark.parametrize(
    "mean, var",
    [([0.1], [1.0]), ([0.1, np.nan], [1.0, 1.0]), ([0.1, 0.2], [1.0, 0.0])],
)
def test_estimate_tau2_rejects_bad_input(mean, var):
    with pytest.raises(ValueError):
        shrinkage.estimate_tau2(mean, var)


def test_shrink_matches_hand_computation():
    post_mean, post_sd = shrinkage.shrink([1.0], [1.0], tau2=3.0, mu=0.2)

    assert post_mean == pytest.approx([0.2 + 0.75 * 0.8])
    assert post_sd == pytest.approx([np.sqrt(0.75)])


def test_shrink_requires_mu():
    with pytest.raises(TypeError):
        shrinkage.shrink([1.0], [1.0], 3.0)


@pytest.mark.parametrize(
    "weights, expected",
    [
        ("random_effects", (0 / 2 + 6 / 4) / (1 / 2 + 1 / 4)),  # 1 / (1 + var)
        ("fixed", (0 / 1 + 6 / 3) / (1 / 1 + 1 / 3)),  # 1 / var
        ("unweighted", 3.0),
    ],
)
def test_estimate_mu_matches_hand_computation(weights, expected):
    result = shrinkage.estimate_mu([0.0, 6.0], [1.0, 3.0], 1.0, weights=weights)

    assert result == pytest.approx(expected)


def test_estimate_mu_defaults_to_random_effects_and_rejects_unknown_weights():
    assert shrinkage.estimate_mu([0.0, 6.0], [1.0, 3.0], 1.0) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="weights"):
        shrinkage.estimate_mu([0.0, 6.0], [1.0, 3.0], 1.0, weights="random")


def test_implied_reliability_matches_hand_computation():
    result = shrinkage.implied_reliability([1.0, 3.0], tau2=1.0)

    assert result == pytest.approx([0.5, 0.25])


def test_split_half_of_identical_halves_is_one():
    x = np.random.default_rng(SEED).normal(size=100)

    assert shrinkage.split_half_reliability(x, x) == pytest.approx((1, 1))


def test_split_half_rejects_perfect_negative_correlation():
    x = np.random.default_rng(SEED).normal(size=100)

    with pytest.raises(ValueError, match="Spearman-Brown"):
        shrinkage.split_half_reliability(x, -x)


# --- stochastic checks ------------------------------------------------------


def test_split_half_of_independent_halves_is_near_zero():
    rng = np.random.default_rng(SEED)
    r = [
        shrinkage.split_half_reliability(rng.normal(size=200), rng.normal(size=200))[0]
        for _ in range(REPS)
    ]

    assert abs(np.mean(r)) < Z * mc_se(r)


@pytest.mark.parametrize("tau", [0.02, 0.05])
def test_tau2_estimate_recovers_truth(tau):
    estimates = [tau2 for _, _, tau2 in replications(tau, players=300)]

    assert abs(np.mean(estimates) - tau**2) < Z * mc_se(estimates)


def test_tau2_estimate_without_true_skill():
    runs = replications(0.0)
    estimates = np.array([tau2 for _, _, tau2 in runs])
    median_var = np.median(np.concatenate([t["sampling_var"] for _, t, _ in runs]))

    assert np.mean(estimates > 0) < 0.6
    assert estimates.mean() < 0.15 * median_var


@pytest.mark.parametrize("tau", [0.0, 0.02, 0.05])
def test_shrunken_ratings_beat_raw_ratings(tau):
    gain = [
        np.mean((table["mean"] - skill) ** 2)
        - np.mean((quiet_shrink(table, tau2, 0.0)[0] - skill) ** 2)
        for skill, table, tau2 in replications(tau)
    ]

    assert np.mean(gain) > Z * mc_se(gain)


@pytest.mark.parametrize("tau", [0.02, 0.05])
def test_weighted_mean_target_beats_zero_when_population_mean_is_not_zero(tau):
    gain = []
    for skill, table, tau2 in replications(tau, mu=0.02):
        target = shrinkage.estimate_mu(table["mean"], table["sampling_var"], tau2)
        mse_zero = np.mean((quiet_shrink(table, tau2, 0.0)[0] - skill) ** 2)
        mse_target = np.mean((quiet_shrink(table, tau2, target)[0] - skill) ** 2)
        gain.append(mse_zero - mse_target)

    assert np.mean(gain) > Z * mc_se(gain)


def test_posterior_intervals_cover_true_skill():
    covered = []
    for skill, table, tau2 in replications(0.05):
        post_mean, post_sd = quiet_shrink(table, tau2, 0.0)
        covered.append(np.abs(skill - post_mean) <= 1.96 * post_sd)

    assert 0.93 <= np.mean(covered) <= 0.97


@pytest.mark.parametrize("tau", [0.0, 0.02])
def test_shrink_warns_exactly_when_tau2_is_zero(tau):
    truncated = 0
    for _, table, tau2 in replications(tau):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            shrinkage.shrink(table["mean"], table["sampling_var"], tau2, 0.0)
        messages = [str(w.message) for w in caught if w.category is UserWarning]
        assert bool(messages) == (tau2 == 0)
        if tau2 == 0:
            assert "no detectable spread" in messages[0]
            truncated += 1

    assert truncated > 0  # otherwise the warning was never exercised


def test_implied_reliability_matches_split_half():
    # Equal shot counts: only then do the two quantities estimate the same thing.
    players, shots_each, reps = 500, 600, 200
    first_half = np.tile(np.arange(shots_each) < shots_each // 2, players)
    gap = []
    for rep in range(reps):
        rng = np.random.default_rng([SEED, rep])
        skill = rng.normal(0, 0.05, players)
        shots = simulate_shots(rng, skill, np.full(players, shots_each))
        table = summarize(shots)
        tau2 = shrinkage.estimate_tau2(table["mean"], table["sampling_var"])
        implied = shrinkage.implied_reliability(table["sampling_var"], tau2)
        _, corrected = shrinkage.split_half_reliability(
            summarize(shots[first_half])["mean"], summarize(shots[~first_half])["mean"]
        )
        gap.append(implied.mean() - corrected)

    assert abs(np.mean(gap)) < Z * mc_se(gap)


MU_REPS = 4000


@lru_cache(maxsize=None)
def mu_estimates(tau, weights, mu=0.02, players=150):
    """estimate_mu over many seasons where shot volume is independent of skill.

    Draws player means directly (skill plus normal noise), which is much faster
    than simulating shots. 1.4 is a typical per-shot variance.
    """
    rng = np.random.default_rng([SEED, players])
    out = []
    for _ in range(MU_REPS):
        var = 1.4 / rng.integers(150, 1501, players)
        mean = rng.normal(mu, tau, players) + rng.normal(0, np.sqrt(var))
        tau2 = shrinkage.estimate_tau2(mean, var)
        out.append(shrinkage.estimate_mu(mean, var, tau2, weights=weights))
    return np.array(out)


@pytest.mark.parametrize("weights", ["random_effects", "fixed", "unweighted"])
@pytest.mark.parametrize("tau", [0.02, 0.05])
def test_estimate_mu_is_unbiased_when_volume_is_independent_of_skill(tau, weights):
    estimates = mu_estimates(tau, weights)

    assert abs(estimates.mean() - 0.02) < Z * mc_se(estimates)


@pytest.mark.parametrize("tau", [0.02, 0.05])
def test_random_effects_mu_has_lower_variance_than_unweighted(tau):
    # Both are unbiased, so squared error measures variance. Same draws for both.
    gain = (mu_estimates(tau, "unweighted") - 0.02) ** 2 - (
        mu_estimates(tau, "random_effects") - 0.02
    ) ** 2

    assert gain.mean() > Z * mc_se(gain)
