"""Shrunken shot-making ratings and their validation. Player IDs only, no names.

Design: "Ratings design" and Amendments 1-4 in CLAUDE.md.
Reads 2017-18 through 2024-25. --final (Amendment 8) rates 2025-26 and joins it
to the saved earlier ratings, which are read and never rewritten.
Printed rating units are points per 100 shots.
"""

import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from diagnose_drift import distance_band
from evaluate import HOLDOUT_SEASON
from features import PROJECT_ROOT, build_features
from final_run import is_final, refuse_existing, require_seasons
from ratings_expected import (BANDS, FINAL_PATH, MIN_SHOTS, SEASONS, SEED, candidates,
                              load_in_scope, oof_probabilities, recalibrate)
from shrinkage import (estimate_mu, estimate_tau2, implied_reliability,
                       player_summary, shrink, split_half_reliability)

PROCESSED = PROJECT_ROOT / "data" / "processed"
RATINGS_PATH = PROCESSED / "ratings.parquet"
FINAL_RATINGS_PATH = PROCESSED / f"ratings_{HOLDOUT_SEASON}.parquet"
ALL_SEASONS = SEASONS + [HOLDOUT_SEASON]
LOW_MIN_SHOTS = 150
N_BOOTSTRAP = 2000
N_SIMULATIONS = 1000
SCHEMES = ["random_effects", "fixed", "unweighted", "zero"]
SENSITIVITY_MODEL = "L(4, 500)"
CROSSING_PAIR = "2019-20"  # first season of the pair that spans the recording break


def load_shots() -> pd.DataFrame:
    """Expected values for every in-scope shot, plus the two sensitivity p columns."""
    shots = pd.read_parquet(PROCESSED / "shot_expectations.parquet")
    assert set(shots["season"]) == set(SEASONS), "unexpected seasons in file"
    shots["p_recal"] = recalibrate(shots, shots["p_oof_player"].to_numpy())

    full = load_in_scope()  # same scope and season guard; has the features
    full["p_lgbm"] = oof_probabilities(
        full, build_features(full), candidates()[SENSITIVITY_MODEL], "PLAYER_ID", SEED)
    keys = ["GAME_ID", "GAME_EVENT_ID"]
    merged = shots.merge(full[keys + ["p_lgbm", "HTM", "SHOT_DISTANCE", "SHOT_TYPE"]],
                         on=keys, validate="one_to_one")
    assert len(merged) == len(shots) == len(full), "shot keys do not match"
    return merged


def summarize(df: pd.DataFrame, p_col: str) -> pd.DataFrame:
    """player_summary for one season, residuals centred on the season mean."""
    resid = df["SHOT_MADE_FLAG"] * df["value"] - df["value"] * df[p_col]
    table = df.assign(residual=resid - resid.mean())
    return player_summary(table, "residual", "value", p_col, "PLAYER_ID")


def rate_season(df, p_col="p_oof_player", scheme="random_effects", tau2=None):
    """All players' ratings for one season; tau2 and mu come from qualifiers."""
    table = summarize(df, p_col)
    q = table[table["n"] >= MIN_SHOTS]
    if tau2 is None:
        tau2 = estimate_tau2(q["mean"], q["sampling_var"])
    mu = 0.0 if scheme == "zero" else estimate_mu(
        q["mean"], q["sampling_var"], tau2, weights=scheme)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the tau2 == 0 case is reported below
        table["shrunk"], table["post_sd"] = shrink(
            table["mean"], table["sampling_var"], tau2, mu)
    if tau2 == 0:
        table["post_sd"] = np.nan  # no posterior sds are displayed
    return table, tau2, mu


def build_ratings(shots, seasons=SEASONS, out_path=RATINGS_PATH):
    """out_path=None computes without saving."""
    frames = []
    for season in seasons:
        table, tau2, mu = rate_season(shots[shots["season"] == season])
        if tau2 == 0:
            print(f"{season}: no detectable spread in shot-making beyond sampling "
                  "noise; no rankings or posterior sds")
        frames.append(table.assign(season=season, tau2=tau2, mu=mu,
                                   qualifies=table["n"] >= MIN_SHOTS))
    ratings = pd.concat(frames).reset_index()
    ratings = ratings.rename(columns={"mean": "raw"})
    if out_path is None:
        return ratings
    tmp_path = out_path.with_suffix(".parquet.tmp")
    ratings.to_parquet(tmp_path, index=False)
    tmp_path.replace(out_path)
    print(f"saved {len(ratings):,} player-seasons to {out_path}")
    return ratings


def print_schemes(shots, seasons=SEASONS):
    mu_rows, rank_rows = [], []
    for season in seasons:
        df = shots[shots["season"] == season]
        shrunk, mus = {}, {"season": season}
        for scheme in SCHEMES:
            table, tau2, mu = rate_season(df, scheme=scheme)
            shrunk[scheme] = table.loc[table["n"] >= MIN_SHOTS, "shrunk"]
            mus[scheme] = mu * 100
        mu_rows.append(mus)
        if tau2 > 0:
            row = {"season": season}
            short = {"random_effects": "RE", "fixed": "FE", "unweighted": "UW", "zero": "0"}
            for i, a in enumerate(SCHEMES):
                for b in SCHEMES[i + 1:]:
                    row[f"{short[a]}~{short[b]}"] = spearmanr(shrunk[a], shrunk[b]).statistic
            rank_rows.append(row)
    print("\nmu_hat per 100 shots (random_effects is primary)")
    print(pd.DataFrame(mu_rows).to_string(index=False, float_format="%.3f"))
    print("\nSpearman between rankings (RE random effects, FE 1/var, UW unweighted, 0 zero)")
    print(pd.DataFrame(rank_rows).to_string(index=False, float_format="%.5f"))


def reliability_gap(a, b, n_a, n_b, v_a, v_b):
    """Mean implied half-sample reliability minus split-half Spearman-Brown."""
    n = n_a + n_b
    full = (n_a * a + n_b * b) / n
    full_var = (n_a**2 * v_a + n_b**2 * v_b) / n**2
    tau2 = estimate_tau2(full, full_var)
    implied = implied_reliability((v_a + v_b) / 2, tau2).mean()
    r, spearman_brown = split_half_reliability(a, b)
    return implied - spearman_brown, implied, r, spearman_brown


def print_reliability(shots, ratings, seasons=SEASONS):
    rng = np.random.default_rng(SEED)
    rows = []
    for season in seasons:
        df = shots[shots["season"] == season]
        resid = df["SHOT_MADE_FLAG"] * df["value"] - df["value"] * df["p_oof_player"]
        df = df.assign(residual=resid - resid.mean(),
                       half=df["GAME_ID"].astype(int) % 2)
        season_ratings = ratings[ratings["season"] == season]
        ids = season_ratings.loc[season_ratings["qualifies"], "PLAYER_ID"]
        halves = [player_summary(df[df["half"] == h], "residual", "value",
                                 "p_oof_player", "PLAYER_ID").loc[ids]
                  for h in (0, 1)]
        a, b = (h["mean"].to_numpy() for h in halves)
        n_a, n_b = (h["n"].to_numpy() for h in halves)
        v_a, v_b = (h["sampling_var"].to_numpy() for h in halves)
        gap, implied, r, sb = reliability_gap(a, b, n_a, n_b, v_a, v_b)

        # Null: the model is exactly right, with the fitted tau2, mu and variances.
        tau2, mu = season_ratings[["tau2", "mu"]].iloc[0]
        null = []
        for _ in range(N_SIMULATIONS):
            skill = rng.normal(mu, np.sqrt(tau2), len(ids))
            null.append(reliability_gap(rng.normal(skill, np.sqrt(v_a)),
                                        rng.normal(skill, np.sqrt(v_b)),
                                        n_a, n_b, v_a, v_b)[0])
        p95 = np.percentile(null, 95)
        rows.append({"season": season, "players": len(ids), "half r": r,
                     "spearman_brown": sb, "implied_half": implied, "gap": gap,
                     "null median": np.median(null), "null p95": p95,
                     "flag": "FLAG" if gap > p95 else "no"})
    print("\nSplit-half reliability and simulated null (gap = implied_half - spearman_brown)")
    print(pd.DataFrame(rows).to_string(index=False, float_format="%.3f"))


def yearly_pairs(ratings, min_shots, seasons=SEASONS) -> pd.DataFrame:
    """One row per player and consecutive-season pair meeting the minimum."""
    keep = ratings[ratings["n"] >= min_shots][["PLAYER_ID", "season", "raw", "shrunk"]]
    pairs = [keep[keep["season"] == first].merge(
                 keep[keep["season"] == second], on="PLAYER_ID", suffixes=("_1", "_2")
             ).assign(pair=first)
             for first, second in zip(seasons, seasons[1:])]
    return pd.concat(pairs, ignore_index=True)


def weighted_corr(x, y, w):
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    cov = np.average((x - mx) * (y - my), weights=w)
    return cov / np.sqrt(np.average((x - mx) ** 2, weights=w)
                         * np.average((y - my) ** 2, weights=w))


def pooled_tau2(means, variances) -> float:
    """DerSimonian-Laird with one tau2 for all seasons and a mean per season."""
    excess, scale = 0.0, 0.0
    for mean, var in zip(means, variances):
        w = 1 / var
        centre = np.sum(w * mean) / w.sum()
        excess += np.sum(w * (mean - centre) ** 2) - (len(mean) - 1)
        scale += w.sum() - np.sum(w**2) / w.sum()
    return max(0.0, excess / scale)


def stability_stats(counts, qualifiers, pair_sets, seasons=SEASONS) -> dict:
    """Every pooled estimate, with each player repeated counts[player] times."""
    out, tau2, means, variances = {}, {}, [], []
    for season, q in qualifiers.items():
        times = counts[q["code"]]
        mean, var = np.repeat(q["raw"], times), np.repeat(q["sampling_var"], times)
        tau2[season] = estimate_tau2(mean, var)
        out[f"tau {season}"] = np.sqrt(tau2[season]) * 100
        means.append(mean)
        variances.append(var)
    out["tau pooled"] = np.sqrt(pooled_tau2(means, variances)) * 100

    for min_shots, pairs in pair_sets.items():
        w = counts[pairs["code"]]
        crossing = pairs["pair"] == CROSSING_PAIR
        n_pairs = len(seasons) - 1
        # Whether 2025-26 shares a recording regime is not assumed in the label.
        other = "within-regime" if seasons == SEASONS else "excl. 2019-20 pair"
        groups = [(f"all {n_pairs} pairs", np.full(len(w), True)),
                  (f"{n_pairs - 1} {other}", ~crossing),
                  ("2019-20 to 2020-21", crossing)]
        if HOLDOUT_SEASON in seasons:
            groups.append(("2024-25 to 2025-26", pairs["pair"] == seasons[-2]))
        for group, mask in groups:
            use = mask & (w > 0)
            for kind in ["raw", "shrunk"]:
                out[f"r {kind} | {group} | >={min_shots}"] = weighted_corr(
                    pairs[f"{kind}_1"][use], pairs[f"{kind}_2"][use], w[use])

            # Covariance of consecutive raw ratings vs within-season tau^2.
            cov_sum, tau_sum, total = 0.0, 0.0, 0.0
            for first, second in zip(seasons, seasons[1:]):
                m = use & (pairs["pair"] == first)
                if not m.any():
                    continue
                x, y, wm = pairs["raw_1"][m], pairs["raw_2"][m], w[m]
                cov = np.average((x - np.average(x, weights=wm))
                                 * (y - np.average(y, weights=wm)), weights=wm)
                cov_sum += cov * wm.sum()
                tau_sum += (tau2[first] + tau2[second]) / 2 * wm.sum()
                total += wm.sum()
            out[f"cov x1e4 | {group} | >={min_shots}"] = cov_sum / total * 1e4
            out[f"tau^2 x1e4 | {group} | >={min_shots}"] = tau_sum / total * 1e4
            out[f"cov / tau^2 | {group} | >={min_shots}"] = cov_sum / tau_sum
    return out


def print_stability(ratings, seasons=SEASONS):
    players = pd.Index(ratings["PLAYER_ID"].unique())
    ratings = ratings.assign(code=players.get_indexer(ratings["PLAYER_ID"]))
    qualifiers = {s: {c: g[c].to_numpy() for c in ["code", "raw", "sampling_var"]}
                  for s, g in ratings[ratings["qualifies"]].groupby("season")}
    pair_sets = {}
    for min_shots in [MIN_SHOTS, LOW_MIN_SHOTS]:
        pairs = yearly_pairs(ratings, min_shots, seasons)
        pairs["code"] = players.get_indexer(pairs["PLAYER_ID"])
        pair_sets[min_shots] = {c: pairs[c].to_numpy() for c in
                                ["code", "pair", "raw_1", "raw_2", "shrunk_1", "shrunk_2"]}

    estimate = stability_stats(np.ones(len(players), dtype=int), qualifiers, pair_sets,
                               seasons)
    rng = np.random.default_rng(SEED)
    draws = pd.DataFrame([
        stability_stats(np.bincount(rng.integers(0, len(players), len(players)),
                                    minlength=len(players)), qualifiers, pair_sets, seasons)
        for _ in range(N_BOOTSTRAP)])
    table = pd.DataFrame({"estimate": pd.Series(estimate),
                          "ci_low": draws.quantile(0.025),
                          "ci_high": draws.quantile(0.975)}).loc[list(estimate)]

    print(f"\ntau (points per 100 shots), player bootstrap, {N_BOOTSTRAP:,} resamples")
    print(table[table.index.str.startswith("tau ") ].to_string(float_format="%.3f"))
    print("\nPlayer-pair counts")
    for min_shots, pairs in pair_sets.items():
        crossing = int((pairs["pair"] == CROSSING_PAIR).sum())
        print(f">={min_shots}: {len(pairs['pair'])} pairs, {len(np.unique(pairs['code']))} "
              f"players; {crossing} in 2019-20 to 2020-21")
        if HOLDOUT_SEASON in seasons:
            print(f"  {int((pairs['pair'] == seasons[-2]).sum())} in 2024-25 to 2025-26")
    print("\nYear-over-year correlations (player-clustered bootstrap)")
    print(table[table.index.str.startswith("r ")].to_string(float_format="%.3f"))
    print("\nCovariance of consecutive raw ratings vs within-season tau^2 "
          "(per-shot units x 1e4)")
    print(table[table.index.str.startswith(("cov", "tau^2"))].to_string(float_format="%.3f"))


def print_band_residuals(shots):
    resid = (shots["SHOT_MADE_FLAG"] - shots["p_oof_player"]) * shots["value"] * 100
    table = pd.DataFrame({"season": shots["season"], "band": distance_band(shots),
                          "resid": resid}).pivot_table(
        index="season", columns="band", values="resid", aggfunc="mean")[BANDS]
    print("\nMean residual per 100 shots by season and band")
    print(table.to_string(float_format="%.2f"))


def print_sensitivities(shots, ratings):
    qualified = ratings[ratings["qualifies"]]
    q_by_season = [g for _, g in qualified.groupby("season")]
    tau2_pooled = pooled_tau2([g["raw"].to_numpy() for g in q_by_season],
                              [g["sampling_var"].to_numpy() for g in q_by_season])
    variants = {
        "p_recal": {"p_col": "p_recal"},
        SENSITIVITY_MODEL: {"p_col": "p_lgbm"},
        "unweighted mu": {"scheme": "unweighted"},
        "mu = 0": {"scheme": "zero"},
        "fixed-weight mu": {"scheme": "fixed"},
        "game folds": {"p_col": "p_oof_game"},
        "pooled tau": {"tau2": tau2_pooled},
    }
    rows = []
    for season in SEASONS:
        df = shots[shots["season"] == season]
        base = qualified[qualified["season"] == season].set_index("PLAYER_ID")["shrunk"]
        for name, kwargs in variants.items():
            other = rate_season(df, **kwargs)[0].loc[base.index, "shrunk"]
            rows.append({"variant": name, "season": season,
                         "spearman": spearmanr(base, other).statistic,
                         "abs diff/100": (base - other).abs().mean() * 100})
    long = pd.DataFrame(rows)
    print("\nSensitivities: shrunken ratings vs primary, qualifying players")
    for column in ["spearman", "abs diff/100"]:
        wide = long.pivot(index="season", columns="variant", values=column)[list(variants)]
        wide.loc["mean"] = wide.mean()
        print(f"\n{column}")
        print(wide.to_string(float_format="%.4f"))


def run_final():
    """2025-26 ratings, reliability, stability, and the p_recal sensitivity."""
    refuse_existing(FINAL_RATINGS_PATH)
    season = [HOLDOUT_SEASON]
    shots = pd.read_parquet(FINAL_PATH)
    require_seasons(shots, season)
    earlier = pd.read_parquet(RATINGS_PATH)
    require_seasons(earlier, SEASONS)

    versions = [("primary", "p_oof_player", FINAL_RATINGS_PATH)]
    if not np.allclose(shots["p_oof_player"], shots["p_oof_raw"]):  # gate triggered
        versions.append(("unrecalibrated", "p_oof_raw", None))
    for label, column, out_path in versions:
        print(f"\n===== {label} version =====")
        df = shots.assign(p_oof_player=shots[column])
        new = build_ratings(df, season, out_path)
        q = new[new["qualifies"]]
        tau2, mu = new[["tau2", "mu"]].iloc[0]
        print(f"{HOLDOUT_SEASON}: {len(q)} qualifiers, tau {np.sqrt(tau2) * 100:.3f}, "
              f"mu_hat {mu * 100:.3f} (points per 100 shots)")
        print_schemes(df, season)  # Amendment 9(b)
        print_band_residuals(df)  # Amendment 9(a)
        print_reliability(df, new, season)
        print_stability(pd.concat([earlier, new], ignore_index=True), ALL_SEASONS)

    raw = shots["p_oof_raw"].to_numpy()
    shots = shots.assign(p_recal=recalibrate(shots, raw, season))
    base, other = (rate_season(shots, p_col=c)[0] for c in ["p_oof_raw", "p_recal"])
    ids = base.index[base["n"] >= MIN_SHOTS]
    a, b = base.loc[ids, "shrunk"], other.loc[ids, "shrunk"]
    print(f"\np_recal vs unrecalibrated, {len(ids)} qualifiers: spearman "
          f"{spearmanr(a, b).statistic:.4f}, abs diff/100 {(a - b).abs().mean() * 100:.4f}")


def main(argv=None):
    if is_final(argv):
        return run_final()
    shots = load_shots()
    ratings = build_ratings(shots)
    print_schemes(shots)
    print_reliability(shots, ratings)
    print_stability(ratings)
    print_band_residuals(shots)
    print_sensitivities(shots, ratings)


if __name__ == "__main__":
    main()
